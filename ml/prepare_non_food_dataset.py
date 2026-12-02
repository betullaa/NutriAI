#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.2.1: Yemek Dışı (Non-Food) Aday Görsel Toplama ve Karar Yönetimi Betiği
===============================================================================================
Onaylanan Seçenek A ve pilot inceleme geri bildirimleri doğrultusunda altı yemek dışı
kategorinin tamamında resmî Wikimedia Commons Action API (`https://commons.wikimedia.org/w/api.php`)
üzerinden canlı lisans/kaynak doğrulamalı, iki katmanlı (kesin ret + yumuşak sıralama) aday
seçimi ve atomik insan inceleme kararı yönetimi sağlar:

  1. animals             (pet_companion, hoofed_herbivore, wild_mammal, bird_and_reptile)
  2. people              (distant_hiking_trekking, silhouette_back_view, cycling_running_outdoor, winter_water_sport_distant)
  3. everyday_objects    (books_and_stationery, home_furniture_lighting, bags_footwear_accessories, electronics_tools_instruments)
  4. kitchen_objects     (empty_tableware, cutlery_utensil, cookware_prep, kitchen_sink_appliance)
  5. nature_landscape    (mountain_glacier_cliff, forest_woodland_path, coast_ocean_waterfall, desert_canyon_sky)
  6. deceptive_non_food  (plastic_or_wax_food, artificial_fruit_veg, printed_menu_or_packaging, food_illustration)

Temel Mimari ve Güvenlik İlkeleri:
  - Sıfır otomatik onay: Tüm yeni adaylar `review_status = 'pending_review'`, `review_reason = ''`,
    `reviewer_note = ''`, `reviewed_at_utc = ''` ve `calibration_split = ''` olarak başlatılır.
  - Güvenli, atomik karar aktarımı (`--decisions-csv`): Kullanıcının dışa aktardığı CSV/JSON
    dosyası salt okunur incelenir; `record_id`, `rgb_sha256`, `category`, `subcategory`,
    `review_status`, benzersizlik ve zaman damgası kontrolleri tüm satırlarda geçmeden hiçbir
    kayıt güncellenmez (kısmi aktarım engellenir). Eski karar dosyalarının daha yeni kararları
    veya mevcut onay/ret kararlarını sessizce ezmesi `DecisionConflictError` ile engellenir.
  - İki katmanlı aday seçimi:
      * Kesin ret kuralları: Lisans/hak ihlali, raster dışı MIME, ilk 5 kategoride çizim/litografi/
        kartpostal/broşür/infografik, kirli/yemek kalıntılı tabaklar, çocuk/yakın yüz mahremiyeti,
        alt kategori tutarsızlığı.
      * Yumuşak sıralama (`candidate_quality_score`): Kamera EXIF varlığı (EXIF yokluğu tek başına
        ret nedeni değildir), çok dilli konu sözcüğü uyumu, açıklayıcı dosya adı ve kategoriye
        özel temiz sahne ipuçları. Aynı puanda `seed=42` ile deterministik sıralama uygulanır.
      * Bu puan yalnızca aday kuyruğu sıralaması içindir; görsel yapay zekâ güven puanı DEĞİLDİR.
  - Uyarlanabilir kota hesabı: `approved` kayıtlar onaylı sayılır, `pending_review` kayıtlar
    bekleyen aday sayılır; `rejected` ve `uncertain_review` kayıtlar onaylı sayılmaz ancak
    kara listede tutularak aynı görsellerin yeniden indirilmesi engellenir.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import warnings

import httpx
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# ── Sabitler, Sınırlar ve Dosya Yolları ───────────────────────────────────────

SEED = 42
FINAL_APPROVED_TARGET_PER_CATEGORY = 40
FINAL_APPROVED_TARGET_PER_DECEPTIVE_SUB = 10

MAX_SINGLE_IMAGE_BYTES = 8 * 1024 * 1024          # Tekil görsel indirme üst sınırı: 8 MB
MAX_TOTAL_DISK_BYTES = 1_000_000_000              # 1 GB katı toplam disk bütçesi
MAX_IMAGE_PIXELS = 25_000_000                     # 25 MP piksel bombası tavanı
MIN_SHORT_EDGE = 256                              # Minimum kısa kenar çözünürlüğü
MIN_LONG_EDGE = 320                               # Minimum uzun kenar çözünürlüğü
MAX_LONG_EDGE_SAVE = 1024                         # PNG boyutunu korumak için maksimum kenar
MAX_ASPECT_RATIO = 3.0                            # Aşırı şerit/afiş görselleri eleme sınırı

PHASH_SUSPICIOUS_THRESHOLD = 10                   # pHash Hamming <= 10 -> şüpheli yakın-kopya
DHASH_SUSPICIOUS_THRESHOLD = 8                    # dHash Hamming <= 8  -> şüpheli yakın-kopya

HTTP_CONNECT_TIMEOUT = 10.0
HTTP_READ_TIMEOUT = 25.0
MAX_HTTP_RETRIES = 3
WIKIMEDIA_DELAY_SECONDS = 0.35

USER_AGENT = (
    "NutriAI-GraduationResearch/0.1 "
    "(Local Academic Calibration; Non-Commercial; python-httpx)"
)

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
OUTPUTS_DIR = ML_DIR / "outputs"

# Mevcut korunması gereken dosyalar (salt okunur)
CLEAN_TRAIN_25_CSV = DATA_DIR / "clean_train_25.csv"
CLEAN_EVAL_25_CSV = DATA_DIR / "clean_eval_25.csv"
OOD_EVAL_25_CSV = DATA_DIR / "ood_eval_25.csv"
OOD_IMAGES_25_DIR = DATA_DIR / "ood_images_25"
DEV_CAL_CSV = DATA_DIR / "hybrid_calibration" / "dev_cal.csv"
DEV_VAL_CSV = DATA_DIR / "hybrid_calibration" / "dev_val.csv"

# İzin verilen yeni klasör ve dosyalar (4A.2.1)
NON_FOOD_IMAGES_DIR = DATA_DIR / "non_food_images"
HYBRID_CAL_DIR = DATA_DIR / "hybrid_calibration"
NON_FOOD_SOURCES_DIR = HYBRID_CAL_DIR / "non_food_sources"
STAGING_CSV = HYBRID_CAL_DIR / "non_food_staging.csv"
CANDIDATE_LICENSE_MANIFEST_JSON = (
    HYBRID_CAL_DIR / "non_food_candidate_license_manifest.json"
)
NON_FOOD_AUDIT_DIR = OUTPUTS_DIR / "non_food_audit"
COLLECTION_REPORT_JSON = OUTPUTS_DIR / "non_food_collection_report.json"

# Bu aşamada kesinlikle oluşturulmaması gereken nihai dosyalar
FORBIDDEN_FINAL_FILES = [
    HYBRID_CAL_DIR / "non_food_all_240.csv",
    HYBRID_CAL_DIR / "non_food_dev_cal.csv",
    HYBRID_CAL_DIR / "non_food_dev_val.csv",
    HYBRID_CAL_DIR / "non_food_license_manifest.json",
]

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"

LEGACY_INACTIVE_OID_FILES = [
    "oidv7-class-descriptions.csv",
    "oidv7-val-annotations-human-imagelabels.csv",
    "validation-images-with-rotation.csv",
]

CATEGORIES_ORDER = [
    "animals",
    "people",
    "everyday_objects",
    "kitchen_objects",
    "nature_landscape",
    "deceptive_non_food",
]

DECEPTIVE_SUBCATEGORIES = [
    "plastic_or_wax_food",
    "artificial_fruit_veg",
    "printed_menu_or_packaging",
    "food_illustration",
]

VALID_REVIEW_STATUSES = {
    "pending_review",
    "approved",
    "rejected",
    "uncertain_review",
}

DECISION_CSV_REQUIRED_COLUMNS = [
    "record_id",
    "category",
    "subcategory",
    "review_status",
    "review_reason",
    "reviewer_note",
    "rgb_sha256",
    "updated_at",
]

# Geriye dönük uyumlu şemalar (30 ve 34 sütunlu önceki pilot dosyalarını sorunsuz okur)
LEGACY_30_COLUMNS = [
    "record_id",
    "category",
    "subcategory",
    "expected_status",
    "calibration_split",
    "source_dataset",
    "source_split",
    "original_id",
    "source_url",
    "download_url",
    "title",
    "license",
    "license_url",
    "attribution",
    "author_key",
    "width",
    "height",
    "image_path",
    "original_sha256",
    "rgb_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "source_verification_status",
    "food_absence_label_state",
    "applied_transforms",
    "scene_group_key",
    "near_dup_warning",
    "review_status",
    "review_reason",
]

LEGACY_34_COLUMNS = [
    "record_id",
    "category",
    "subcategory",
    "expected_status",
    "calibration_split",
    "source_dataset",
    "source_split",
    "original_id",
    "source_url",
    "download_url",
    "title",
    "license",
    "license_url",
    "author_name",
    "uploader_user",
    "attribution",
    "author_key",
    "source_mime",
    "reuse_restrictions",
    "width",
    "height",
    "image_path",
    "original_sha256",
    "rgb_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "source_verification_status",
    "food_absence_label_state",
    "applied_transforms",
    "scene_group_key",
    "near_dup_warning",
    "review_status",
    "review_reason",
]

# Güncel 36 Sütunlu Aday Metadata Şeması (reviewer_note ve reviewed_at_utc eklendi)
STAGING_CSV_COLUMNS = LEGACY_34_COLUMNS + [
    "reviewer_note",
    "reviewed_at_utc",
]

assert len(STAGING_CSV_COLUMNS) == 36, f"Beklenen 36 sütun, bulunan {len(STAGING_CSV_COLUMNS)}"

ALLOWED_RASTER_MIMES = {"image/jpeg", "image/png", "image/webp"}
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class DecisionValidationError(ValueError):
    """Karar dosyasında şema, hash, kategori veya benzersizlik hatası olduğunda fırlatılır."""


class DecisionConflictError(ValueError):
    """Eski veya çelişkili bir karar mevcut bir kararı ezmeye çalıştığında fırlatılır."""


# ── Altı Kategorinin Tamamı İçin Çeşitlendirilmiş Wikimedia Sorgu Planı ───────

WIKIMEDIA_CATEGORY_SPECS: dict[str, dict[str, dict[str, list[str]]]] = {
    "animals": {
        "pet_companion": {
            "categories": [
                "Category:Dogs sitting",
                "Category:Sleeping cats",
                "Category:Golden Retrievers",
                "Category:Tabby cats",
            ],
            "searches": [
                'filetype:bitmap "dog sitting" OR "golden retriever" outdoor -food -bowl -treat -person',
                'filetype:bitmap "tabby cat" OR "domestic cat" resting -food -milk -bowl -person',
            ],
        },
        "hoofed_herbivore": {
            "categories": [
                "Category:Plains zebras",
                "Category:Giraffes in the wild",
                "Category:Red deer stags",
                "Category:Horses in pastures",
            ],
            "searches": [
                'filetype:bitmap "zebra" OR "giraffe" wildlife savanna -zoo -feeding -person',
                'filetype:bitmap "red deer" OR "horse grazing" meadow -rider -person -carriage',
            ],
        },
        "wild_mammal": {
            "categories": [
                "Category:Vulpes vulpes in snow",
                "Category:African bush elephants",
                "Category:Lions resting",
                "Category:Koalas",
            ],
            "searches": [
                'filetype:bitmap "red fox" wildlife snow OR forest -prey -eating',
                'filetype:bitmap "african elephant" OR "lion resting" wildlife -person -feeding',
            ],
        },
        "bird_and_reptile": {
            "categories": [
                "Category:Barn owls",
                "Category:Mute swans swimming",
                "Category:Bald eagles perched",
                "Category:Green sea turtles",
            ],
            "searches": [
                'filetype:bitmap "owl perched" OR "bald eagle" branch wildlife -prey -mouse -fish',
                'filetype:bitmap "sea turtle" OR "mute swan" swimming -fish -bread -person',
            ],
        },
    },
    "people": {
        "distant_hiking_trekking": {
            "categories": [
                "Category:People photographed from behind",
                "Category:Hikers",
                "Category:Trekking",
            ],
            "searches": [
                'filetype:bitmap "hiker from behind" OR "backpacker walking" trail -portrait -child -face -crowd -food',
                'filetype:bitmap "hiker" backpack trail rear OR back -portrait -child -kids -face -group',
            ],
        },
        "silhouette_back_view": {
            "categories": [
                "Category:Silhouettes of people",
                "Category:Rear views of standing people",
                "Category:Rear views of walking people",
            ],
            "searches": [
                'filetype:bitmap "silhouette of a man" OR "silhouette of a woman" sunset -child -crowd',
                'filetype:bitmap "person from behind" OR "seen from behind" walking adult -child -kids -portrait -food',
            ],
        },
        "cycling_running_outdoor": {
            "categories": [
                "Category:Rear views of cyclists",
                "Category:Trail running",
                "Category:Solo cycling",
            ],
            "searches": [
                'filetype:bitmap "cyclist from behind" OR "solo cyclist" helmet road -portrait -child -peloton -crowd',
                'filetype:bitmap "runner from behind" OR "jogger" path -portrait -child -marathon -crowd -drink',
            ],
        },
        "winter_water_sport_distant": {
            "categories": [
                "Category:Sea kayaking",
                "Category:Surfing",
                "Category:Cross-country skiing",
            ],
            "searches": [
                'filetype:bitmap "kayaker" paddle kayak water -portrait -child -crowd -fishing',
                'filetype:bitmap "surfer" wave surfboard ocean -portrait -child -crowd -beach',
            ],
        },
    },
    "everyday_objects": {
        "books_and_stationery": {
            "categories": [
                "Category:Closed books",
                "Category:Fountain pens",
                "Category:Eyeglasses",
                "Category:Notebooks",
            ],
            "searches": [
                'filetype:bitmap "fountain pen" notebook OR desk -coffee -tea -cup -person',
                'filetype:bitmap "eyeglasses" closed book table -coffee -mug -person',
            ],
        },
        "home_furniture_lighting": {
            "categories": [
                "Category:Wooden chairs",
                "Category:Desk lamps",
                "Category:Alarm clocks",
                "Category:Armchairs",
            ],
            "searches": [
                'filetype:bitmap "wooden chair" OR "armchair" studio OR room -dining -food -person',
                'filetype:bitmap "desk lamp" OR "alarm clock" object -coffee -bed -person',
            ],
        },
        "bags_footwear_accessories": {
            "categories": [
                "Category:Backpacks",
                "Category:Wristwatches",
                "Category:Sneakers",
                "Category:Umbrellas",
            ],
            "searches": [
                'filetype:bitmap "wristwatch" dial strap studio OR macro -person -hand',
                'filetype:bitmap "backpack" OR "pair of sneakers" object -person -food',
            ],
        },
        "electronics_tools_instruments": {
            "categories": [
                "Category:Acoustic guitars",
                "Category:SLR cameras",
                "Category:Computer keyboards",
                "Category:Hand tools",
            ],
            "searches": [
                'filetype:bitmap "acoustic guitar" wooden studio -musician -person -concert',
                'filetype:bitmap "slr camera" OR "computer keyboard" desk OR studio -person -coffee',
            ],
        },
    },
    "kitchen_objects": {
        "empty_tableware": {
            "categories": [
                "Category:Porcelain plates",
                "Category:Ceramic bowls",
                "Category:Drinking glasses",
                "Category:Coffee mugs",
            ],
            "searches": [
                'filetype:bitmap "empty white plate" OR "porcelain plate" isolated OR clean -food -breakfast -dinner -dirty',
                'filetype:bitmap "empty ceramic bowl" OR "empty drinking glass" clean -soup -salad -fruit -wine -beer',
            ],
        },
        "cutlery_utensil": {
            "categories": [
                "Category:Forks",
                "Category:Spoons",
                "Category:Spatulas",
                "Category:Whisks",
            ],
            "searches": [
                'filetype:bitmap "stainless steel fork" OR "metal spoon" clean OR white background -food -dish -plate',
                'filetype:bitmap "wooden spoon" OR "kitchen whisk" OR "spatula" utensil clean -food -batter -sauce',
            ],
        },
        "cookware_prep": {
            "categories": [
                "Category:Frying pans",
                "Category:Cooking pots",
                "Category:Kettles",
                "Category:Cutting boards",
            ],
            "searches": [
                'filetype:bitmap "cast iron skillet" OR "stainless steel pot" empty clean -food -egg -meat -cooking',
                'filetype:bitmap "wooden cutting board" OR "tea kettle" empty clean -bread -cheese -fruit',
            ],
        },
        "kitchen_sink_appliance": {
            "categories": [
                "Category:Kitchen sinks",
                "Category:Colanders",
                "Category:Mortar and pestle",
                "Category:Rolling pins",
            ],
            "searches": [
                'filetype:bitmap "stainless steel colander" OR "kitchen sink" clean empty -pasta -fruit -dishes -food',
                'filetype:bitmap "mortar and pestle" OR "wooden rolling pin" empty clean -spices -herbs -dough -flour',
            ],
        },
    },
    "nature_landscape": {
        "mountain_glacier_cliff": {
            "categories": [
                "Category:Glaciers of Iceland",
                "Category:Mountain peaks",
                "Category:Cliffs",
                "Category:Dolomites",
            ],
            "searches": [
                'filetype:bitmap "mountain peak" snow landscape scenic -hiker -skier -person -cable',
                'filetype:bitmap "glacier" valley landscape nature -person -boat -tourist -climber',
            ],
        },
        "forest_woodland_path": {
            "categories": [
                "Category:Coniferous forests",
                "Category:Beech forests",
                "Category:Sunbeams in forests",
            ],
            "searches": [
                'filetype:bitmap "pine forest" OR "beech forest" sunlight trees -person -mushroom -berry',
                'filetype:bitmap "autumn forest" woodland trees nature -person -bench -picnic',
            ],
        },
        "coast_ocean_waterfall": {
            "categories": [
                "Category:Waterfalls of Iceland",
                "Category:Waterfalls",
                "Category:Rocky coasts",
                "Category:Sea stacks",
                "Category:Ocean waves",
            ],
            "searches": [
                'filetype:bitmap "waterfall" basalt rocks nature -person -tourist -swimmer',
                'filetype:bitmap "rocky coast" OR "sea stack" waves ocean -person -boat -beach',
            ],
        },
        "desert_canyon_sky": {
            "categories": [
                "Category:Sand dunes in Namibia",
                "Category:Slot canyons",
                "Category:Cumulus clouds",
            ],
            "searches": [
                'filetype:bitmap "sand dunes" desert landscape arid -person -camel -vehicle -footprints',
                'filetype:bitmap "slot canyon" OR "red rock canyon" sandstone -person -hiker',
            ],
        },
    },
    "deceptive_non_food": {
        "plastic_or_wax_food": {
            "categories": [
                "Category:Toy food",
                "Category:Plastic food",
                "Category:Food models in Japan",
                "Category:Food models",
            ],
            "searches": [
                'filetype:bitmap "toy food" OR "play food" plastic kitchen',
                'filetype:bitmap "plastic food" OR "wax food" display window price OR shelf',
                'filetype:bitmap "food sample" OR "sampuru" display window prices',
            ],
        },
        "artificial_fruit_veg": {
            "categories": [
                "Category:Artificial fruit",
                "Category:Plastic fruit",
                "Category:Artificial vegetables",
            ],
            "searches": [
                'filetype:bitmap "artificial fruit" OR "plastic fruit" OR "wax fruit"',
                'filetype:bitmap "artificial vegetables" OR "plastic vegetables" OR "fake fruit"',
                'filetype:bitmap "decorative fruit" plastic OR wax OR ceramic OR wooden',
            ],
        },
        "printed_menu_or_packaging": {
            "categories": [
                "Category:Restaurant menus",
                "Category:Cafe menus",
                "Category:Illustrated menus",
                "Category:Historical menus",
            ],
            "searches": [
                'filetype:bitmap "restaurant menu" page prices printed paper OR board',
                'filetype:bitmap "menu with photos" OR "illustrated menu" restaurant prices',
                'filetype:bitmap "printed menu" cafe OR diner card prices',
            ],
        },
        "food_illustration": {
            "categories": [
                "Category:Watercolor paintings of food",
                "Category:Botanical illustrations of fruit",
                "Category:Drawings of food",
                "Category:Food illustrations",
            ],
            "searches": [
                'filetype:bitmap "watercolor" fruit OR cake OR bread illustration',
                'filetype:bitmap "botanical illustration" apple OR pear OR citrus chromolithograph',
                'filetype:bitmap "drawing of food" OR "food illustration" ink OR colored pencil',
            ],
        },
    },
}

# Çok dilli (EN/DE/FR/ES/IT) yumuşak konu uygunluk sözcük kümeleri (aşırı elemeyi önlemek için sıralamada kullanılır)
SUBCATEGORY_TOPIC_TERMS: dict[str, tuple[str, ...]] = {
    "pet_companion": (
        "dog", "puppy", "hound", "retriever", "terrier", "shepherd", "hund", "chien", "perro", "cane",
        "cat", "kitten", "tabby", "feline", "katze", "chat", "gato", "gatto",
    ),
    "hoofed_herbivore": (
        "horse", "mare", "stallion", "foal", "pony", "pferd", "cheval", "caballo",
        "zebra", "giraffe", "deer", "stag", "hind", "buck", "antelope", "gazelle", "elk", "moose", "hirsch", "cerf",
    ),
    "wild_mammal": (
        "fox", "vulpes", "fuchs", "renard", "elephant", "elefant", "lion", "löwe",
        "koala", "bear", "wolf", "squirrel", "rabbit", "hare", "badger", "otter",
    ),
    "bird_and_reptile": (
        "owl", "eule", "hibou", "swan", "schwan", "cygne", "eagle", "adler", "aigle",
        "turtle", "tortoise", "schildkröte", "tortue", "bird", "falcon", "hawk", "heron", "parrot", "lizard", "iguana",
    ),
    "distant_hiking_trekking": (
        "hiker", "hiking", "trekking", "trekker", "backpacker", "walker", "wanderer", "randonneur", "mountaineer",
    ),
    "silhouette_back_view": (
        "silhouette", "behind", "rear view", "back view", "standing", "walking", "shadow", "rückenansicht", "de dos",
    ),
    "cycling_running_outdoor": (
        "cyclist", "cycling", "bicycle", "biker", "radfahrer", "cycliste", "runner", "running", "jogger", "jogging",
    ),
    "winter_water_sport_distant": (
        "kayak", "kayaker", "kayaking", "canoe", "paddle", "surfer", "surfing", "surfboard", "skier", "skiing", "ski",
    ),
    "books_and_stationery": (
        "book", "books", "buch", "bücher", "livre", "notebook", "pen", "fountain pen", "pencil", "eyeglasses", "glasses", "spectacles", "brille",
    ),
    "home_furniture_lighting": (
        "chair", "armchair", "stool", "stuhl", "chaise", "sedia", "lamp", "desk lamp", "lantern", "lampe", "clock", "alarm clock", "uhr", "horloge",
    ),
    "bags_footwear_accessories": (
        "backpack", "rucksack", "bag", "sac", "watch", "wristwatch", "uhr", "montre", "shoe", "shoes", "sneaker", "sneakers", "boot", "umbrella", "regenschirm", "parapluie",
    ),
    "electronics_tools_instruments": (
        "guitar", "gitarre", "guitare", "violin", "piano", "camera", "lens", "kamera", "keyboard", "laptop", "wrench", "hammer", "screwdriver", "pliers", "tool",
    ),
    "empty_tableware": (
        "plate", "saucer", "teller", "assiette", "plato", "bowl", "schale", "schüssel", "bol", "glass", "tumbler", "goblet", "glas", "verre", "mug", "cup", "tasse", "becher",
    ),
    "cutlery_utensil": (
        "fork", "gabel", "fourchette", "spoon", "teaspoon", "tablespoon", "löffel", "cuillère", "spatula", "whisk", "ladle", "tongs", "cutlery", "utensil", "besteck",
    ),
    "cookware_prep": (
        "pan", "frying pan", "skillet", "pfanne", "poêle", "pot", "saucepan", "stockpot", "topf", "kettle", "teapot", "cutting board", "chopping board", "wok",
    ),
    "kitchen_sink_appliance": (
        "sink", "faucet", "tap", "spüle", "évier", "colander", "strainer", "sieve", "sieb", "mortar", "pestle", "mörser", "rolling pin", "toaster", "grater",
    ),
    "mountain_glacier_cliff": (
        "mountain", "peak", "summit", "ridge", "alp", "dolomites", "berg", "montagne", "glacier", "gletscher", "cliff", "rock", "felsen",
    ),
    "forest_woodland_path": (
        "forest", "woodland", "woods", "trees", "pine", "beech", "birch", "oak", "sunbeams", "wald", "forêt", "bosque",
    ),
    "coast_ocean_waterfall": (
        "waterfall", "cascade", "cataract", "wasserfall", "coast", "coastline", "shore", "cliff", "sea stack", "ocean", "waves", "wave", "küste", "meer",
    ),
    "desert_canyon_sky": (
        "desert", "dune", "dunes", "sand", "wüste", "désert", "canyon", "gorge", "ravine", "slot canyon", "cloud", "clouds", "cumulus", "sky", "wolken",
    ),
    "plastic_or_wax_food": (
        "plastic", "wax", "toy", "play food", "dînette", "dinette", "sampuru", "food model", "food sample", "fake food", "imitation", "replica",
    ),
    "artificial_fruit_veg": (
        "artificial", "plastic", "wax", "fake", "decorative", "fruit", "vegetable", "apple", "banana", "grape", "lemon", "orange", "pear", "pumpkin",
    ),
    "printed_menu_or_packaging": (
        "menu", "menus", "speisekarte", "carte", "menú", "menü", "price", "prices", "tarif",
    ),
    "food_illustration": (
        "illustration", "drawing", "watercolor", "watercolour", "painting", "sketch", "botanical", "chromolithograph", "aquarelle", "zeichnung",
    ),
}

# ── Kesin Ret Sözlükleri (Politika, Medya Türü, Telif, Mahremiyet, Kirlilik) ──

_WM_POLICY_AND_RIGHTS_MARKERS = (
    "non-free",
    "fair use",
    "unfree",
    "all rights reserved",
    "freedom of panorama",
    "fop",
    "copyright violation",
    "copyvio",
    "disputed",
    "no permission",
    "missing permission",
    "permission pending",
    "unverified",
    "deletion",
    "speedy delete",
    "trademark",
    "logo of",
    "brand logo",
    "coat of arms",
    "currency",
    "banknote",
    "postage stamp",
    "book cover",
    "album cover",
    "movie poster",
    "comic strip",
    "derivative work",
    "personality rights",
    "watermark",
    "watermarked",
    "screenshot",
    "screen capture",
    "collage",
    "montage",
    "ai-generated",
    "midjourney",
    "stable diffusion",
    "dall-e",
)

# İlk 5 kategoride (gerçek fotoğraf beklenen kategoriler) kesin elenecek baskı/çizim/broşür/kartpostal terimleri
_NON_PHOTO_PRINT_AND_BROCHURE_MARKERS = (
    "lithograph",
    "chromolithograph",
    "engraving",
    "etching",
    "woodcut",
    "linocut",
    "aquatint",
    "print made by",
    "printed by",
    "published by",
    "caricature",
    "cartoon",
    "comic",
    "watercolor painting",
    "watercolour painting",
    "oil on canvas",
    "oil painting",
    "acrylic painting",
    "gouache",
    "pencil drawing",
    "ink drawing",
    "charcoal drawing",
    "botanical illustration",
    "book illustration",
    "manuscript",
    "miniature painting",
    "fresco",
    "mosaic",
    "postcard",
    "postcards",
    "ansichtskarte",
    "kunstverlag",
    "brochure",
    "leaflet",
    "flyer",
    "pamphlet",
    "product catalog",
    "product catalogue",
    "advertising poster",
    "advertisement",
    "infographic",
    "diagram of",
    "schematic",
    "flowchart",
    "map of",
    "floor plan",
)

_KITCHEN_DIRTY_OR_MEAL_SCENE_MARKERS = (
    "dirty plate",
    "dirty dishes",
    "unwashed",
    "used plate",
    "used dishes",
    "after eating",
    "after breakfast",
    "after lunch",
    "after dinner",
    "empty breakfast",
    "empty dinner",
    "empty lunch",
    "finished meal",
    "half-eaten",
    "eaten",
    "leftover",
    "leftovers",
    "crumbs",
    "food scraps",
    "food residue",
    "greasy",
    "sauce stain",
    "ketchup",
    "gravy",
)

_VAGUE_AUTHOR_VALUES = {
    "",
    "?",
    "-",
    "unknown",
    "unknown author",
    "unknown photographer",
    "anonymous",
    "anon",
    "n/a",
    "na",
    "none",
    "not specified",
    "not provided",
    "unidentified",
    "internet",
    "google",
    "web",
    "various",
}

_VERIFIABLE_PD_MARKERS = (
    "pd-self",
    "pd-user",
    "pd-author",
    "pd-old",
    "pd-art",
    "pd-usgov",
    "pd-gov",
    "cc-pd-mark",
    "public domain photographs",
    "self-published work",
    "united states government",
    "expired copyright",
    "out of copyright",
)

_NON_DECEPTIVE_FOOD_CONTAMINATION_WORDS = (
    "food",
    "meal",
    "dish",
    "cuisine",
    "breakfast",
    "lunch",
    "dinner",
    "supper",
    "banquet",
    "feast",
    "picnic",
    "buffet",
    "snack",
    "dessert",
    "beverage",
    "drink",
    "drinking",
    "eating",
    "feeding",
    "feeder",
    "prey",
    "carcass",
    "meat",
    "steak",
    "sausage",
    "chicken",
    "poultry",
    "seafood",
    "sushi",
    "pizza",
    "pasta",
    "noodle",
    "bread",
    "bakery",
    "pastry",
    "cake",
    "cookie",
    "biscuit",
    "chocolate",
    "candy",
    "ice cream",
    "soup",
    "salad",
    "sandwich",
    "burger",
    "cheese",
    "butter",
    "egg",
    "omelette",
    "rice",
    "fruit",
    "vegetable",
    "apple",
    "banana",
    "orange",
    "lemon",
    "citrus",
    "berry",
    "strawberry",
    "grape",
    "watermelon",
    "mango",
    "peach",
    "pear",
    "cherry",
    "tomato",
    "potato",
    "carrot",
    "broccoli",
    "mushroom",
    "nut",
    "acorn",
    "seed",
    "coffee",
    "espresso",
    "latte",
    "tea",
    "wine",
    "beer",
    "cocktail",
    "juice",
    "smoothie",
    "milk",
    "orchard",
    "vineyard",
    "harvest",
    "grocery",
    "supermarket",
    "market stall",
)

_SAFE_KITCHEN_COMPOUND_PHRASES = (
    "empty plate",
    "empty white plate",
    "empty bowl",
    "empty ceramic bowl",
    "empty glass",
    "empty drinking glass",
    "empty cup",
    "empty mug",
    "coffee mug",
    "coffee cup",
    "coffee pot",
    "coffee grinder",
    "tea kettle",
    "teapot",
    "tea cup",
    "teacup",
    "teaspoon",
    "soup spoon",
    "dessert spoon",
    "dinner fork",
    "salad fork",
    "cake fork",
    "butter knife",
    "bread knife",
    "cheese knife",
    "steak knife",
    "salad bowl",
    "mixing bowl",
    "sugar bowl",
    "wine glass",
    "beer glass",
    "champagne glass",
    "water glass",
    "milk glass",
)

_PEOPLE_PRIVACY_AND_CHILD_WORDS = (
    "child",
    "children",
    "kid",
    "kids",
    "boy",
    "boys",
    "girl",
    "girls",
    "baby",
    "babies",
    "infant",
    "toddler",
    "minor",
    "teenager",
    "youth",
    "schoolboy",
    "schoolgirl",
    "student",
    "pupil",
    "kindergarten",
    "family",
    "mother and",
    "father and",
    "son",
    "daughter",
    "portrait",
    "portraits",
    "selfie",
    "headshot",
    "close-up",
    "closeup",
    "face of",
    "faces of",
    "facial",
    "mugshot",
    "identifiable",
    "politician",
    "president",
    "minister",
    "celebrity",
    "actor",
    "actress",
    "singer",
    "patient",
    "hospital",
    "nude",
    "naked",
    "bikini",
    "swimsuit",
    "underwear",
    "lingerie",
    "glamour",
    "restaurant",
    "cafe",
    "café",
    "bistro",
)

_ARTIFICIAL_MATERIAL_TERMS = (
    "artificial",
    "plastic",
    "wax",
    "fake",
    "faux",
    "imitation",
    "replica",
    "decorative",
    "wooden",
    "ceramic",
    "glass",
    "porcelain",
    "papier-mache",
    "papier-mâché",
    "resin",
    "foam",
)

_FRUIT_VEG_SUBJECT_TERMS = (
    "fruit",
    "fruits",
    "vegetable",
    "vegetables",
    "apple",
    "apples",
    "banana",
    "bananas",
    "grape",
    "grapes",
    "orange",
    "oranges",
    "lemon",
    "lemons",
    "lime",
    "citrus",
    "pear",
    "pears",
    "peach",
    "peaches",
    "berry",
    "berries",
    "strawberry",
    "strawberries",
    "cherry",
    "cherries",
    "watermelon",
    "melon",
    "pineapple",
    "mango",
    "pomegranate",
    "fig",
    "plum",
    "pumpkin",
    "gourd",
    "squash",
    "carrot",
    "carrots",
    "tomato",
    "tomatoes",
    "pepper",
    "peppers",
    "chili",
    "cucumber",
    "corn",
    "maize",
    "cabbage",
    "broccoli",
    "garlic",
    "onion",
    "eggplant",
    "mushroom",
)

_FOOD_WORD_PATTERNS = [
    (kw.strip(), re.compile(rf"\b{re.escape(kw.strip())}s?\b"))
    for kw in _NON_DECEPTIVE_FOOD_CONTAMINATION_WORDS
]

_PEOPLE_WORD_PATTERNS = [
    (kw.strip(), re.compile(rf"\b{re.escape(kw.strip())}\b"))
    for kw in _PEOPLE_PRIVACY_AND_CHILD_WORDS
]

# Başlık veya Kategori adında insan/sporcu/kalabalık geçtiğinde (insan dışı 4 kategori için kesin ret)
_NON_PEOPLE_TITLE_CAT_HUMAN_RE = re.compile(
    r"\b(?:portrait|selfie|person|people|human|man|men|woman|women|boy|boys|girl|girls|"
    r"child|children|tourist|tourists|hiker|hikers|climber|climbers|mountaineer|mountaineers|"
    r"skier|skiers|skiing|snowboarder|cyclist|cyclists|runner|runners|swimmer|swimmers|"
    r"crowd|crowded|spectators|passengers|rider|riders)\b"
)

# Yalnızca uzun açıklamada (ImageDescription) geçen dolaylı patika/turizm kelimeleri -> kesin ret DEĞİL, yumuşak ceza (-2)
_NATURE_DESC_SOFT_PENALTY_RE = re.compile(
    r"\b(?:hiking|trail|ski|skiing|tourist|tourists|camp|camping|cable car|chairlift|gondola|resort|park entrance)\b"
)

# Kamera sayacı / ham zaman damgası dosya adlarını tespit eden örüntü (yumuşak sıralama cezası -2)
_OPAQUE_CAMERA_TITLE_RE = re.compile(
    r"^(?:img|dsc|dscn|dscf|p\d+|pic|photo|sam|mvi|vid|wp|pxl|dji|gopr)?[\s_\-()0-9@a-f]{5,}\.(?:jpe?g|png|webp)$",
    re.IGNORECASE,
)
_NUMBERED_EVENT_SERIES_RE = re.compile(
    r"\b(?:19|20)\d{2}\s+\d{3,4}\.(?:jpe?g|png|webp)$",
    re.IGNORECASE,
)

_EXIF_CAMERA_METADATA_KEYS = {
    "make",
    "model",
    "exposuretime",
    "fnumber",
    "isospeedratings",
    "focallength",
    "lensmodel",
}


# ── Algısal Hash (64-bit pHash & dHash — Saf Pillow + NumPy) ──────────────────


def _build_dct32_matrix() -> np.ndarray:
    n = 32
    mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        scale = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = scale * math.cos((math.pi * (2 * i + 1) * k) / (2.0 * n))
    return mat


_DCT32_MATRIX = _build_dct32_matrix()
_DCT32_MATRIX_T = _DCT32_MATRIX.T


def compute_phash_64(rgb_img: Image.Image) -> str:
    gray = rgb_img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct = _DCT32_MATRIX @ pixels @ _DCT32_MATRIX_T
    low_freq = dct[:8, :8].reshape(-1)
    median_ac = float(np.median(low_freq[1:]))
    bits = low_freq > median_ac
    val = 0
    for b in bits:
        val = (val << 1) | (1 if bool(b) else 0)
    return f"{val:016x}"


def compute_dhash_64(rgb_img: Image.Image) -> str:
    gray = rgb_img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    diff = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    val = 0
    for b in diff:
        val = (val << 1) | (1 if bool(b) else 0)
    return f"{val:016x}"


def hamming_distance_hex64(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


# ── Dosya, Disk, Zaman Damgası ve SHA-256 Yardımcıları ────────────────────────


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def legacy_compat_image_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def current_non_food_disk_usage() -> int:
    total = 0
    for folder in (NON_FOOD_IMAGES_DIR, NON_FOOD_SOURCES_DIR, NON_FOOD_AUDIT_DIR):
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file():
                    total += p.stat().st_size
    for single in (STAGING_CSV, CANDIDATE_LICENSE_MANIFEST_JSON, COLLECTION_REPORT_JSON):
        if single.is_file():
            total += single.stat().st_size
    return total


def check_disk_budget_or_raise(extra_bytes: int = 0, current_used_override: int | None = None) -> None:
    used = current_non_food_disk_usage() if current_used_override is None else current_used_override
    if used + extra_bytes > MAX_TOTAL_DISK_BYTES:
        raise RuntimeError(
            f"1 GB disk bütçesi sınırı aşıldı: mevcut={used:,} bayt, ek={extra_bytes:,} bayt."
        )


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.is_file():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def strip_html_tags(raw: str) -> str:
    if not raw:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", raw)
    unescaped = html.unescape(no_tags)
    return " ".join(unescaped.split()).strip()


def normalize_creator_key(author_name: str, uploader_user: str) -> str:
    clean_author = re.sub(r"\s+", " ", (author_name or "").strip().lower())
    clean_author = clean_author.removeprefix("user:").strip()
    clean_up = re.sub(r"\s+", " ", (uploader_user or "").strip().lower())
    if clean_author and clean_author not in {"own work", "self-photographed"} and clean_author != clean_up:
        return f"wikimedia_creator:{clean_author[:80]}"
    if clean_up:
        return f"wikimedia_user:{clean_up[:80]}"
    return f"wikimedia_creator:{clean_author[:80]}"


def parse_iso8601_utc(ts_str: str) -> datetime | None:
    cleaned = (ts_str or "").strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise DecisionValidationError(f"invalid_iso8601_timestamp:{ts_str!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# ── İnceleme Kararları Doğrulama, Çelişki Denetimi ve Atomik Aktarım ──────────


def parse_and_validate_decisions_file(decisions_path: Path) -> list[dict[str, str]]:
    """
    Kullanıcının dışa aktardığı CSV veya JSON karar dosyasını SALT OKUNUR olarak ayrıştırır
    ve şema/alan/benzersizlik kurallarını doğrular. Tek bir satır bile hatalıysa istisna fırlatır.
    """
    if not decisions_path.is_file():
        raise FileNotFoundError(f"Karar dosyası bulunamadı: {decisions_path}")

    raw_text = decisions_path.read_text(encoding="utf-8")
    suffix = decisions_path.suffix.lower()

    raw_items: list[dict[str, Any]] = []
    if suffix == ".json":
        try:
            parsed_json = json.loads(raw_text)
        except Exception as exc:
            raise DecisionValidationError(f"invalid_json_format:{exc}") from exc
        if isinstance(parsed_json, dict):
            if "decisions" not in parsed_json or not isinstance(parsed_json["decisions"], list):
                raise DecisionValidationError("json_missing_decisions_list")
            raw_items = parsed_json["decisions"]
        elif isinstance(parsed_json, list):
            raw_items = parsed_json
        else:
            raise DecisionValidationError("json_root_must_be_object_or_list")

        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                raise DecisionValidationError(f"row_{idx}_not_an_object")
            missing_keys = [k for k in DECISION_CSV_REQUIRED_COLUMNS if k not in item]
            if missing_keys:
                raise DecisionValidationError(f"row_{idx}_missing_columns:{missing_keys}")
    elif suffix == ".csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        if reader.fieldnames is None:
            raise DecisionValidationError("empty_csv_header")
        missing_cols = [c for c in DECISION_CSV_REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise DecisionValidationError(f"missing_csv_columns:{missing_cols}")
        for idx, row in enumerate(reader, start=1):
            if None in row or any(v is None for k, v in row.items() if k in DECISION_CSV_REQUIRED_COLUMNS):
                raise DecisionValidationError(f"row_{idx}_malformed_column_count")
            raw_items.append(row)
    else:
        raise DecisionValidationError(f"unsupported_decision_file_extension:{suffix}")

    if not raw_items:
        raise DecisionValidationError("empty_decisions_file")

    validated: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()

    for idx, item in enumerate(raw_items, start=1):
        rec_id = str(item.get("record_id") or "").strip()
        cat = str(item.get("category") or "").strip()
        sub = str(item.get("subcategory") or "").strip()
        status = str(item.get("review_status") or "").strip()
        reason = str(item.get("review_reason") or "").strip()
        note = str(item.get("reviewer_note") or "").strip()
        sha = str(item.get("rgb_sha256") or "").strip().lower()
        updated_at = str(item.get("updated_at") or "").strip()

        if not rec_id:
            raise DecisionValidationError(f"row_{idx}_missing_record_id")
        if rec_id in seen_ids:
            raise DecisionValidationError(f"duplicate_record_id:{rec_id}")
        seen_ids.add(rec_id)

        if not SHA256_HEX_RE.match(sha):
            raise DecisionValidationError(f"row_{idx}_invalid_sha256_format:{rec_id}")
        if sha in seen_shas:
            raise DecisionValidationError(f"duplicate_rgb_sha256:{sha}")
        seen_shas.add(sha)

        if not cat or cat not in CATEGORIES_ORDER:
            raise DecisionValidationError(f"row_{idx}_invalid_category:{rec_id}:{cat!r}")
        if not sub:
            raise DecisionValidationError(f"row_{idx}_missing_subcategory:{rec_id}")
        if status not in VALID_REVIEW_STATUSES:
            raise DecisionValidationError(f"row_{idx}_invalid_review_status:{rec_id}:{status!r}")

        # Zaman damgası varsa geçerli ISO-8601 olmalıdır
        parse_iso8601_utc(updated_at)

        validated.append(
            {
                "record_id": rec_id,
                "category": cat,
                "subcategory": sub,
                "review_status": status,
                "review_reason": reason,
                "reviewer_note": note,
                "rgb_sha256": sha,
                "updated_at": updated_at,
            }
        )

    return validated


def apply_decisions_to_staging_rows(
    staging_rows: list[dict[str, str]],
    decisions: list[dict[str, str]],
    *,
    allow_override: bool = False,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """
    Doğrulanmış karar listesini staging satırlarıyla eşleştirir.
    ATOMİK KURAL: Tek bir satırda bile bilinmeyen record_id, SHA-256 uyuşmazlığı,
    kategori/alt kategori uyuşmazlığı veya eski/çelişkili karar ezme girişimi varsa
    HİÇBİR satırı değiştirmeden istisna fırlatır (kısmi aktarım imkânsızdır).
    Kullanıcının boş bıraktığı `review_reason` ve `reviewer_note` alanları asla doldurulmaz.
    """
    by_id: dict[str, dict[str, str]] = {r["record_id"]: r for r in staging_rows}
    planned_updates: dict[str, dict[str, str]] = {}

    unchanged_idempotent = 0
    newly_applied = 0
    overridden_count = 0

    for dec in decisions:
        rec_id = dec["record_id"]
        if rec_id not in by_id:
            raise DecisionValidationError(f"unknown_record_id:{rec_id}")

        st_row = by_id[rec_id]
        if st_row["rgb_sha256"].strip().lower() != dec["rgb_sha256"]:
            raise DecisionValidationError(
                f"rgb_sha256_mismatch:{rec_id}:expected={st_row['rgb_sha256']},got={dec['rgb_sha256']}"
            )
        if st_row["category"] != dec["category"]:
            raise DecisionValidationError(
                f"category_mismatch:{rec_id}:expected={st_row['category']},got={dec['category']}"
            )
        if st_row["subcategory"] != dec["subcategory"]:
            raise DecisionValidationError(
                f"subcategory_mismatch:{rec_id}:expected={st_row['subcategory']},got={dec['subcategory']}"
            )

        curr_status = st_row.get("review_status", "pending_review").strip()
        curr_reason = st_row.get("review_reason", "").strip()
        curr_note = st_row.get("reviewer_note", "").strip()
        curr_ts_raw = st_row.get("reviewed_at_utc", "").strip()

        new_status = dec["review_status"]
        new_reason = dec["review_reason"]
        new_note = dec["reviewer_note"]
        new_ts_raw = dec["updated_at"]

        curr_ts = parse_iso8601_utc(curr_ts_raw)
        new_ts = parse_iso8601_utc(new_ts_raw)

        # 1. Birebir aynı kararın tekrar içe aktarımı -> deterministik ve idempotent
        if (
            curr_status == new_status
            and curr_reason == new_reason
            and curr_note == new_note
        ):
            if curr_ts is not None and new_ts is not None and new_ts < curr_ts and not allow_override:
                raise DecisionConflictError(
                    f"stale_timestamp_on_existing_decision:{rec_id}:existing={curr_ts_raw},incoming={new_ts_raw}"
                )
            effective_ts = new_ts_raw if (not curr_ts_raw and new_ts_raw) else curr_ts_raw
            planned_updates[rec_id] = {
                "review_status": curr_status,
                "review_reason": curr_reason,
                "reviewer_note": curr_note,
                "reviewed_at_utc": effective_ts,
            }
            unchanged_idempotent += 1
            continue

        # 2. Daha önce pending_review olan bir kayda ilk kez karar uygulanması
        if curr_status == "pending_review" and not curr_ts_raw:
            planned_updates[rec_id] = {
                "review_status": new_status,
                "review_reason": new_reason,
                "reviewer_note": new_note,
                "reviewed_at_utc": new_ts_raw,
            }
            newly_applied += 1
            continue

        # 3. Mevcut onay/ret/belirsiz kararın değiştirilmesi veya eski karar dosyasının ezme girişimi
        if not allow_override:
            if curr_ts is not None and (new_ts is None or new_ts <= curr_ts):
                raise DecisionConflictError(
                    f"stale_decision_overwrite_blocked:{rec_id}:"
                    f"existing=({curr_status} @ {curr_ts_raw}),incoming=({new_status} @ {new_ts_raw})"
                )
            raise DecisionConflictError(
                f"conflicting_decision_requires_override:{rec_id}:"
                f"existing={curr_status},incoming={new_status}"
            )

        planned_updates[rec_id] = {
            "review_status": new_status,
            "review_reason": new_reason,
            "reviewer_note": new_note,
            "reviewed_at_utc": new_ts_raw,
        }
        overridden_count += 1

    # Tüm doğrulamalar hatasız geçtiyse yeni kopya listesi üretilir (orijinal girdi listesi korunur)
    updated_rows: list[dict[str, str]] = []
    for r in staging_rows:
        copy_r = dict(r)
        upd = planned_updates.get(copy_r["record_id"])
        if upd is not None:
            copy_r.update(upd)
        updated_rows.append(copy_r)

    status_counts = Counter(r["review_status"] for r in updated_rows)
    summary = {
        "decisions_in_file": len(decisions),
        "newly_applied": newly_applied,
        "unchanged_idempotent": unchanged_idempotent,
        "overridden_with_explicit_flag": overridden_count,
        "resulting_status_counts": dict(sorted(status_counts.items())),
    }
    return updated_rows, summary


# ── Mevcut 10.252 Hash ve 600 Fiziksel OOD Görselinin Yüklenmesi ──────────────


def load_existing_project_hashes_and_ood_phashes() -> tuple[
    dict[str, set[str]],
    set[str],
    list[dict[str, str]],
]:
    by_split: dict[str, set[str]] = {}
    for split_key, csv_path in (
        ("train_25", CLEAN_TRAIN_25_CSV),
        ("eval_25", CLEAN_EVAL_25_CSV),
        ("ood_25", OOD_EVAL_25_CSV),
    ):
        if not csv_path.is_file():
            raise FileNotFoundError(f"Gerekli referans CSV bulunamadı: {csv_path}")
        shas: set[str] = set()
        with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                s = (row.get("sha256") or "").strip().lower()
                if s:
                    shas.add(s)
        by_split[split_key] = shas

    all_known = by_split["train_25"] | by_split["eval_25"] | by_split["ood_25"]

    ood_perceptual: list[dict[str, str]] = []
    with open(OOD_EVAL_25_CSV, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rel_path = (row.get("image_path") or "").strip()
            full_path = DATA_DIR / rel_path
            if full_path.is_file():
                with Image.open(full_path) as img:
                    rgb = img.convert("RGB")
                    ood_perceptual.append(
                        {
                            "ref_id": f"ood:{row['label']}_{row['original_index']}",
                            "sha256": row["sha256"].strip().lower(),
                            "phash_64": compute_phash_64(rgb),
                            "dhash_64": compute_dhash_64(rgb),
                        }
                    )

    return by_split, all_known, ood_perceptual


# ── HTTP Yardımcıları ─────────────────────────────────────────────────────────


def http_get_bytes_bounded(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    max_bytes: int = MAX_SINGLE_IMAGE_BYTES,
    polite_delay: float = WIKIMEDIA_DELAY_SECONDS,
) -> tuple[int, bytes, dict[str, str]]:
    if "flickr.com" in url.lower():
        raise RuntimeError(f"Yasaklı Flickr bağlantısına istek engellendi: {url}")

    last_status = 0
    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        if polite_delay > 0:
            time.sleep(polite_delay)
        try:
            with client.stream("GET", url, params=params, follow_redirects=True) as resp:
                last_status = resp.status_code
                headers = {k.lower(): v for k, v in resp.headers.items()}

                if resp.status_code in (429, 503):
                    retry_after_raw = headers.get("retry-after", "")
                    wait_sec = (
                        min(25.0, float(retry_after_raw))
                        if retry_after_raw.isdigit()
                        else (2.0 * attempt)
                    )
                    if attempt < MAX_HTTP_RETRIES:
                        time.sleep(wait_sec)
                        continue
                    return resp.status_code, b"", headers

                if resp.status_code != 200:
                    return resp.status_code, b"", headers

                content_len = headers.get("content-length")
                if content_len and content_len.isdigit() and int(content_len) > max_bytes:
                    raise ValueError(f"İçerik boyutu sınırı aşıyor: {content_len} > {max_bytes}")

                chunks: list[bytes] = []
                total_read = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total_read += len(chunk)
                    if total_read > max_bytes:
                        raise ValueError(f"Akış boyutu sınırı aşıyor: > {max_bytes}")
                    chunks.append(chunk)
                return 200, b"".join(chunks), headers

        except (httpx.TimeoutException, httpx.TransportError):
            if attempt < MAX_HTTP_RETRIES:
                time.sleep(1.5 * attempt)
                continue
            return 0, b"", {}

    return last_status, b"", {}


# ── Görsel Güvenlik Doğrulama, Dönüşüm ve Kayıpsız PNG İşleme ─────────────────


def validate_and_transform_candidate_image(raw_bytes: bytes) -> dict[str, Any]:
    if not raw_bytes or len(raw_bytes) > MAX_SINGLE_IMAGE_BYTES:
        raise ValueError("size_out_of_bounds: Görsel bayt boyutu boş veya 8 MB sınırını aşıyor.")

    original_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    transforms_applied: list[str] = []

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                fmt = (probe.format or "").upper()
                if fmt not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError(f"unsupported_format:{fmt}")
                if getattr(probe, "is_animated", False) or getattr(probe, "n_frames", 1) > 1:
                    raise ValueError("animated_image_rejected")
                w0, h0 = probe.size
                if w0 * h0 > MAX_IMAGE_PIXELS:
                    raise ValueError(f"pixel_bomb_rejected:{w0}x{h0}")
                probe.verify()
        except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValueError(f"corrupt_or_bomb:{exc}") from exc

        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            orig_mode = opened.mode
            exif_orientation = opened.getexif().get(274, 1)
            compat_rgb_sha256 = legacy_compat_image_hash(opened)

            if exif_orientation not in (1, None):
                work_img = ImageOps.exif_transpose(opened)
                transforms_applied.append(f"exif_transpose({exif_orientation})")
            else:
                work_img = opened.copy()
                transforms_applied.append("orientation_unchanged")

            w1, h1 = work_img.size
            short_edge = min(w1, h1)
            long_edge = max(w1, h1)
            if short_edge < MIN_SHORT_EDGE or long_edge < MIN_LONG_EDGE:
                work_img.close()
                raise ValueError(f"resolution_too_low:{w1}x{h1}")

            aspect = long_edge / max(1, short_edge)
            if aspect > MAX_ASPECT_RATIO:
                work_img.close()
                raise ValueError(f"aspect_ratio_exceeded:{aspect:.2f}")

            if long_edge > MAX_LONG_EDGE_SAVE:
                work_img.thumbnail((MAX_LONG_EDGE_SAVE, MAX_LONG_EDGE_SAVE), Image.Resampling.LANCZOS)
                w2, h2 = work_img.size
                transforms_applied.append(f"resize_lanczos_max1024({w1}x{h1}->{w2}x{h2})")

            if work_img.mode in ("RGBA", "LA") or (
                work_img.mode == "P" and "transparency" in work_img.info
            ):
                rgba = work_img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb_img = bg
                rgba.close()
                work_img.close()
                transforms_applied.append(f"alpha_composited_white_bg_from_{orig_mode}")
            elif work_img.mode != "RGB":
                rgb_img = work_img.convert("RGB")
                work_img.close()
                transforms_applied.append(f"convert_{orig_mode}_to_rgb")
            else:
                rgb_img = work_img
                transforms_applied.append("already_rgb")

    try:
        final_w, final_h = rgb_img.size
        png_buf = io.BytesIO()
        rgb_img.save(png_buf, format="PNG")
        png_bytes = png_buf.getvalue()
        rgb_sha256 = hashlib.sha256(png_bytes).hexdigest()
        phash_64 = compute_phash_64(rgb_img)
        dhash_64 = compute_dhash_64(rgb_img)
        transforms_applied.append("save_lossless_png")
    finally:
        rgb_img.close()

    return {
        "original_sha256": original_sha256,
        "compat_rgb_sha256": compat_rgb_sha256,
        "rgb_sha256": rgb_sha256,
        "phash_64": phash_64,
        "dhash_64": dhash_64,
        "width": final_w,
        "height": final_h,
        "png_bytes": png_bytes,
        "applied_transforms": ";".join(transforms_applied),
    }


# ── Wikimedia Commons Lisans, Haklar, Kesin Ret ve Yumuşak Kalite Puanlama ───


def verify_wikimedia_license_and_rights(
    extmeta: dict[str, Any],
) -> tuple[dict[str, str] | None, str]:
    short_raw = strip_html_tags((extmeta.get("LicenseShortName") or {}).get("value", "")).strip()
    lic_code_raw = strip_html_tags((extmeta.get("License") or {}).get("value", "")).strip().lower()
    lic_url_raw = strip_html_tags((extmeta.get("LicenseUrl") or {}).get("value", "")).strip()
    copyrighted_raw = strip_html_tags((extmeta.get("Copyrighted") or {}).get("value", "")).strip().lower()
    restrictions_raw = strip_html_tags((extmeta.get("Restrictions") or {}).get("value", "")).strip().lower()
    usage_raw = strip_html_tags((extmeta.get("UsageTerms") or {}).get("value", "")).strip().lower()
    perm_raw = strip_html_tags((extmeta.get("Permission") or {}).get("value", "")).strip().lower()
    cats_raw = strip_html_tags((extmeta.get("Categories") or {}).get("value", "")).strip().lower()
    desc_raw = strip_html_tags((extmeta.get("ImageDescription") or {}).get("value", "")).strip().lower()

    if restrictions_raw:
        return None, f"wm_restrictions_present:{restrictions_raw[:32]}"

    rights_text = f"{usage_raw} {perm_raw} {cats_raw} {desc_raw}"
    for marker in _WM_POLICY_AND_RIGHTS_MARKERS:
        if marker in rights_text:
            return None, f"wm_policy_or_rights_marker:{marker.replace(' ', '_')}"

    low_url = lic_url_raw.lower().rstrip("/")
    low_short = short_raw.lower()

    # 1. CC0 1.0
    if (
        low_url.startswith(
            (
                "https://creativecommons.org/publicdomain/zero/1.0",
                "http://creativecommons.org/publicdomain/zero/1.0",
            )
        )
        and (low_short in {"cc0", "cc0 1.0"} or "cc0" in lic_code_raw or "cc0" in usage_raw)
        and copyrighted_raw == "false"
    ):
        return (
            {
                "license": "CC0 1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "reuse_restrictions": "none (CC0 1.0 public domain dedication)",
                "verification_tag": "wikimedia_extmetadata_cc0_verified",
            },
            "ok",
        )

    # 2. CC BY 4.0
    if (
        (
            low_url in {
                "https://creativecommons.org/licenses/by/4.0",
                "http://creativecommons.org/licenses/by/4.0",
            }
            or low_url.startswith(
                (
                    "https://creativecommons.org/licenses/by/4.0/",
                    "http://creativecommons.org/licenses/by/4.0/",
                )
            )
        )
        and low_short == "cc by 4.0"
        and copyrighted_raw != "false"
    ):
        return (
            {
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "reuse_restrictions": "attribution_required (CC BY 4.0)",
                "verification_tag": "wikimedia_extmetadata_cc_by_4_verified",
            },
            "ok",
        )

    # 3. CC BY-SA 4.0
    if (
        (
            low_url in {
                "https://creativecommons.org/licenses/by-sa/4.0",
                "http://creativecommons.org/licenses/by-sa/4.0",
            }
            or low_url.startswith(
                (
                    "https://creativecommons.org/licenses/by-sa/4.0/",
                    "http://creativecommons.org/licenses/by-sa/4.0/",
                )
            )
        )
        and low_short == "cc by-sa 4.0"
        and copyrighted_raw != "false"
    ):
        return (
            {
                "license": "CC BY-SA 4.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "reuse_restrictions": "attribution_and_share_alike_required (CC BY-SA 4.0)",
                "verification_tag": "wikimedia_extmetadata_cc_by_sa_4_verified",
            },
            "ok",
        )

    # 4. Çok Alanlı Doğrulanabilir Public Domain
    if low_short == "public domain" or low_short.startswith("pd-"):
        if "pd-ineligible" in low_short or "pd-ineligible" in lic_code_raw:
            return None, "wm_pd_ineligible_ambiguous"
        pd_evidence_pool = f"{low_short} {lic_code_raw} {cats_raw} {perm_raw}"
        has_explicit_pd_ground = any(m in pd_evidence_pool for m in _VERIFIABLE_PD_MARKERS)
        if (
            copyrighted_raw == "false"
            and "public domain" in usage_raw
            and has_explicit_pd_ground
        ):
            return (
                {
                    "license": "Public Domain",
                    "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
                    "reuse_restrictions": f"none_public_domain_multi_field_verified({low_short})",
                    "verification_tag": "wikimedia_extmetadata_pd_multifield_verified",
                },
                "ok",
            )
        return None, "wm_pd_insufficient_multifield_evidence"

    return None, f"wm_unapproved_license:{low_short or 'empty'}"


def extract_author_and_uploader(
    info: dict[str, Any],
    extmeta: dict[str, Any],
) -> tuple[str, str, str] | None:
    uploader = (info.get("user") or "").strip()
    artist_raw = strip_html_tags((extmeta.get("Artist") or {}).get("value", "")).strip()
    credit_raw = strip_html_tags((extmeta.get("Credit") or {}).get("value", "")).strip()

    if not uploader:
        return None

    low_artist = artist_raw.lower().strip()
    if low_artist in _VAGUE_AUTHOR_VALUES:
        return None

    if low_artist in {"own work", "self-photographed"}:
        author_name = uploader
    else:
        author_name = artist_raw[:180]

    if any(
        bad_kw in author_name.lower()
        for bad_kw in ("unknown author", "unknown photographer", "unidentified photographer", "no machine-readable author")
    ):
        return None

    if "own work" in credit_raw.lower() and author_name.lower() == uploader.lower():
        author_key = f"wikimedia_user:{uploader.lower()}"
    else:
        author_key = normalize_creator_key(author_name, uploader)

    return author_name, uploader, author_key


def has_camera_exif_metadata(raw_metadata: Any) -> bool:
    """
    Wikimedia imageinfo.metadata listesinden gerçek kamera EXIF etiketlerinin varlığını kontrol eder.
    Not: EXIF yokluğu tek başına ASLA ret nedeni yapılmaz; yalnızca yumuşak sıralamada (+2) kullanılır.
    """
    if not isinstance(raw_metadata, list):
        return False
    for entry in raw_metadata:
        if not isinstance(entry, dict):
            continue
        k = str(entry.get("name") or "").strip().lower()
        v = str(entry.get("value") or "").strip()
        if k in _EXIF_CAMERA_METADATA_KEYS and v and v.lower() not in {"unknown", "0", "none"}:
            return True
    return False


def passes_category_content_heuristics(
    *,
    category: str,
    subcategory: str,
    title: str,
    cats_str: str,
    desc_str: str,
    author_str: str = "",
) -> tuple[bool, str]:
    """
    KESİN RET KURALLARI (Hard Rejects):
    Bağlamdan bağımsız aşırı elemeyi önlemek için yalnızca gerçek politika, medya türü,
    yemek kalıntısı, mahremiyet veya alt kategori çelişkilerini reddeder.
    Dolaylı açıklama ifadeleri (ör. manzara açıklamasında 'hiking trail' geçmesi) burada
    reddedilmez, `compute_candidate_quality_score` içinde yumuşak sıralama kriteri olarak işlenir.
    """
    clean_title_low = title.removeprefix("File:").strip().lower()
    cats_low = cats_str.lower()
    desc_low = desc_str.lower()
    author_low = author_str.lower()

    title_and_cats = f" {clean_title_low} {cats_low} "
    combined_all = f" {clean_title_low} {cats_low} {desc_low} "
    media_provenance_text = f" {clean_title_low} {cats_low} {author_low} "

    # A. İlk 5 kategoride gerçek fotoğraf dışı baskı, litografi, çizim, kartpostal ve broşür reddi
    if category != "deceptive_non_food":
        for marker in _NON_PHOTO_PRINT_AND_BROCHURE_MARKERS:
            if marker in media_provenance_text or marker in desc_low:
                return False, f"wm_non_photo_or_brochure_excluded:{marker.replace(' ', '_')}"

    # B. Mutfak eşyalarında yemek sonrası kirli tabak / sos / kırıntı sahnelerinin kesin reddi
    if category == "kitchen_objects":
        for dirty_m in _KITCHEN_DIRTY_OR_MEAL_SCENE_MARKERS:
            if dirty_m in combined_all:
                return False, f"wm_dirty_or_post_meal_kitchen_excluded:{dirty_m.replace(' ', '_')}"

    # C. İlk 5 kategoride doğrudan yiyecek/içecek kirliliği kontrolü (bileşik mutfak eşyası adları korunarak)
    if category != "deceptive_non_food":
        scrubbed = combined_all
        if category in {"kitchen_objects", "everyday_objects"}:
            for safe_phrase in _SAFE_KITCHEN_COMPOUND_PHRASES:
                scrubbed = scrubbed.replace(safe_phrase, " ")

        for kw_clean, pat in _FOOD_WORD_PATTERNS:
            if pat.search(scrubbed):
                return False, f"wm_food_keyword_excluded:{kw_clean}"

    # D. İnsan / Mahremiyet ve Doğa-İnsan Çakışması Kontrolleri
    if category == "people":
        for p_clean, pat in _PEOPLE_WORD_PATTERNS:
            if pat.search(combined_all):
                return False, f"wm_people_privacy_or_child_excluded:{p_clean}"
    elif category in {"animals", "everyday_objects", "kitchen_objects", "nature_landscape"}:
        # Yalnızca başlık veya kategori adında açık insan/sporcu/kalabalık geçiyorsa kesin reddet!
        # (Açıklamada 'hiking trail' gibi dolaylı ifadeler kesin ret DEĞİL, yumuşak sıralama kriteridir.)
        if _NON_PEOPLE_TITLE_CAT_HUMAN_RE.search(title_and_cats):
            return False, "wm_human_subject_in_non_people_title_or_category"

    # E. Yanıltıcı görsellerde (deceptive_non_food) alt kategori tutarlılığı
    if category == "deceptive_non_food":
        if subcategory == "printed_menu_or_packaging":
            if any(
                w in combined_all
                for w in (
                    "packaging",
                    "packet",
                    "wrapper",
                    "plastic bottle",
                    "glass bottle",
                    "tin can",
                    "beverage can",
                    "carton",
                    "box of",
                    "sealed",
                )
            ):
                return False, "wm_closed_packaging_excluded"
            if not any(m in combined_all for m in ("menu", "menus", "speisekarte", "menú", "menü", "carte")):
                return False, "wm_menu_keyword_missing"

        elif subcategory == "artificial_fruit_veg":
            has_mat = any(m in combined_all for m in _ARTIFICIAL_MATERIAL_TERMS)
            has_fv = any(
                re.search(rf"\b{re.escape(fv)}\b", combined_all)
                for fv in _FRUIT_VEG_SUBJECT_TERMS
            )
            if not (has_mat and has_fv):
                return False, "wm_artificial_fruit_veg_requires_material_and_produce_term"

        elif subcategory == "plastic_or_wax_food":
            if not any(
                m in combined_all
                for m in (
                    "plastic",
                    "wax",
                    "artificial",
                    "fake",
                    "model",
                    "sample",
                    "sampuru",
                    "toy",
                    "play food",
                    "dînette",
                    "dinette",
                    "imitation",
                    "replica",
                    "decorative",
                    "miniature",
                )
            ):
                return False, "wm_deceptive_marker_missing"

    return True, "ok"


def compute_candidate_quality_score(
    *,
    category: str,
    subcategory: str,
    title: str,
    cats_str: str,
    desc_str: str,
    has_camera_exif: bool,
) -> tuple[int, list[str]]:
    """
    YUMUŞAK SIRALAMA KRİTERİ (`candidate_quality_score`):
    Kesin ret kurallarından geçen adayları konu uygunluğu, açıklayıcı başlık ve kamera EXIF
    ipuçlarına göre deterministik olarak sıralar.
    ÖNEMLİ: Bu puan yalnızca aday toplama kuyruğu sıralaması içindir; görsel yapay zekâ
    güven puanı (confidence) DEĞİLDİR ve EXIF yokluğu tek başına adayı elemez.
    """
    score = 0
    reasons: list[str] = []

    clean_title = title.removeprefix("File:").strip()
    title_low = clean_title.lower()
    cats_low = cats_str.lower()
    desc_low = desc_str.lower()

    # 1. Kamera EXIF varlığı (ilk 5 fotoğraf kategorisinde +2, yoksa 0 — asla elemez)
    if category != "deceptive_non_food" and has_camera_exif:
        score += 2
        reasons.append("camera_exif(+2)")

    # 2. Çok dilli konu sözcüğü (topic_terms) eşleşmesi
    topic_words = SUBCATEGORY_TOPIC_TERMS.get(subcategory, ())
    in_title = any(w in title_low for w in topic_words)
    in_desc = any(w in desc_low for w in topic_words)
    in_cats = any(w in cats_low for w in topic_words)

    if in_title:
        score += 3
        reasons.append("topic_in_title(+3)")
    elif in_desc:
        score += 2
        reasons.append("topic_in_desc(+2)")
    elif in_cats:
        score += 1
        reasons.append("topic_in_cats(+1)")
    else:
        score -= 2
        reasons.append("no_explicit_topic_term(-2)")

    # 3. Açıklayıcı dosya adı vs ham kamera sayacı / numaralı gezi serisi
    if _OPAQUE_CAMERA_TITLE_RE.match(clean_title) or (
        _NUMBERED_EVENT_SERIES_RE.search(clean_title) and not in_title
    ):
        score -= 2
        reasons.append("opaque_or_series_filename(-2)")
    else:
        score += 1
        reasons.append("descriptive_filename(+1)")

    # 4. Kategoriye özel yumuşak sahne tercihleri
    combined = f" {title_low} {cats_low} {desc_low} "

    if category == "kitchen_objects":
        if any(
            cue in combined
            for cue in ("empty", "clean", "white background", "isolated", "studio", "stainless", "porcelain", "ceramic")
        ):
            score += 2
            reasons.append("clean_isolated_kitchen_cue(+2)")

    elif category == "people":
        if any(
            cue in combined
            for cue in ("from behind", "rear view", "back view", "silhouette", "walking away", "solo")
        ):
            score += 2
            reasons.append("non_identifiable_adult_framing(+2)")
        if any(
            far_cue in combined
            for far_cue in ("crowded", "crowd", "peloton", "marathon", "peaks", "aerial view", "distant view", "panorama")
        ):
            score -= 2
            reasons.append("crowd_or_tiny_distant_scale(-2)")

    elif category == "nature_landscape":
        if _NATURE_DESC_SOFT_PENALTY_RE.search(desc_low):
            score -= 2
            reasons.append("recreation_mention_in_desc(-2)")

    elif category == "deceptive_non_food":
        if subcategory == "plastic_or_wax_food":
            if any(
                cue in combined
                for cue in ("toy food", "play food", "dînette", "dinette", "price", "prices", "window", "shelf", "plastic")
            ):
                score += 2
                reasons.append("clear_physical_model_context(+2)")
        elif subcategory == "printed_menu_or_packaging":
            if any(
                cue in combined
                for cue in ("printed", "paper", "page", "board", "card", "prices", "illustrated", "photo")
            ):
                score += 2
                reasons.append("physical_printed_menu_cue(+2)")

    return score, reasons


def deterministic_tiebreak_hash(seed: int, category: str, subcategory: str, pageid: int) -> str:
    payload = f"{seed}:{category}:{subcategory}:{pageid}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def rank_verified_candidates_deterministically(
    candidates: list[dict[str, Any]],
    *,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """
    Adayları önce `candidate_quality_score` (büyükten küçüğe), eşit puanda ise `seed=42`
    tabanlı deterministik SHA-256 anahtarıyla tekrarlanabilir biçimde sıralar.
    """
    return sorted(
        candidates,
        key=lambda c: (
            -int(c.get("candidate_quality_score", 0)),
            deterministic_tiebreak_hash(seed, c["category"], c["subcategory"], int(c["pageid"])),
        ),
    )


def fetch_wikimedia_candidates_for_spec(
    client: httpx.Client,
    *,
    category: str,
    subcategory: str,
    query_spec: dict[str, list[str]],
    rejections: Counter[str],
    seed: int = SEED,
) -> list[dict[str, Any]]:
    seen_pageids: set[int] = set()
    raw_pages: list[dict[str, Any]] = []

    def _run_api_query(params: dict[str, Any]) -> None:
        status, body, _ = http_get_bytes_bounded(
            client,
            WIKIMEDIA_API_URL,
            params=params,
            max_bytes=4 * 1024 * 1024,
            polite_delay=WIKIMEDIA_DELAY_SECONDS,
        )
        if status != 200 or not body:
            rejections[f"wm_api_http_{status}"] += 1
            return
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception:
            rejections["wm_api_invalid_json"] += 1
            return
        pages = (data.get("query") or {}).get("pages") or {}
        if isinstance(pages, dict):
            for p in pages.values():
                pid = p.get("pageid")
                if isinstance(pid, int) and pid not in seen_pageids:
                    seen_pageids.add(pid)
                    raw_pages.append(p)

    # metadata alanı kamera EXIF yumuşak sıralaması için eklendi
    common_iiprop = "url|size|mime|user|sha1|metadata|extmetadata"

    for cm_title in query_spec.get("categories", []):
        _run_api_query(
            {
                "action": "query",
                "format": "json",
                "generator": "categorymembers",
                "gcmtitle": cm_title,
                "gcmtype": "file",
                "gcmlimit": "50",
                "prop": "imageinfo",
                "iiprop": common_iiprop,
                "iiurlwidth": "1024",
            }
        )

    for sr_text in query_spec.get("searches", []):
        _run_api_query(
            {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": "6",
                "gsrsearch": sr_text,
                "gsrlimit": "45",
                "prop": "imageinfo",
                "iiprop": common_iiprop,
                "iiurlwidth": "1024",
            }
        )

    verified: list[dict[str, Any]] = []
    for page in sorted(raw_pages, key=lambda x: int(x.get("pageid", 0))):
        pageid = int(page.get("pageid", 0))
        title = (page.get("title") or "").strip()
        iinfo_list = page.get("imageinfo") or []
        if not title or not iinfo_list:
            continue
        info = iinfo_list[0]
        mime = (info.get("mime") or "").lower().strip()

        if mime not in ALLOWED_RASTER_MIMES:
            rejections[f"wm_disallowed_mime:{mime or 'empty'}"] += 1
            continue

        extmeta = info.get("extmetadata") or {}
        lic_info, lic_reason = verify_wikimedia_license_and_rights(extmeta)
        if lic_info is None:
            rejections[lic_reason] += 1
            continue

        author_tuple = extract_author_and_uploader(info, extmeta)
        if author_tuple is None:
            rejections["wm_missing_or_vague_author"] += 1
            continue
        author_name, uploader_user, author_key = author_tuple

        cats_str = strip_html_tags((extmeta.get("Categories") or {}).get("value", ""))
        desc_str = strip_html_tags((extmeta.get("ImageDescription") or {}).get("value", ""))
        ok_heur, heur_reason = passes_category_content_heuristics(
            category=category,
            subcategory=subcategory,
            title=title,
            cats_str=cats_str,
            desc_str=desc_str,
            author_str=author_name,
        )
        if not ok_heur:
            rejections[heur_reason] += 1
            continue

        desc_url = (info.get("descriptionurl") or "").strip()
        orig_w = int(info.get("width") or 0)
        orig_h = int(info.get("height") or 0)
        orig_size = int(info.get("size") or 0)

        if min(orig_w, orig_h) < MIN_SHORT_EDGE or max(orig_w, orig_h) < MIN_LONG_EDGE:
            rejections["wm_metadata_resolution_too_low"] += 1
            continue

        thumb_url = (info.get("thumburl") or "").strip()
        orig_url = (info.get("url") or "").strip()
        if orig_size > 4 * 1024 * 1024 or max(orig_w, orig_h) > 1600:
            dl_url = thumb_url or orig_url
        else:
            dl_url = orig_url or thumb_url

        if not desc_url.startswith("https://") or not dl_url.startswith("https://"):
            rejections["wm_non_https_url"] += 1
            continue

        has_exif = has_camera_exif_metadata(info.get("metadata"))
        q_score, q_reasons = compute_candidate_quality_score(
            category=category,
            subcategory=subcategory,
            title=title,
            cats_str=cats_str,
            desc_str=desc_str,
            has_camera_exif=has_exif,
        )

        clean_title = title.removeprefix("File:").strip()
        lic_short = lic_info["license"]
        uploader_note = (
            f" [uploader: {uploader_user}]"
            if author_name.lower() != uploader_user.lower()
            else ""
        )
        sa_note = (
            " (ShareAlike: türev kullanımlarda aynı lisans korunmalıdır)"
            if "SA" in lic_short
            else ""
        )
        attribution = (
            f"{clean_title} — Author: {author_name}{uploader_note} "
            f"({lic_short}{sa_note}), Wikimedia Commons"
        )

        verified.append(
            {
                "pageid": pageid,
                "category": category,
                "subcategory": subcategory,
                "original_id": f"{pageid}:{title}",
                "source_url": desc_url,
                "download_url": dl_url,
                "title": clean_title,
                "license": lic_short,
                "license_url": lic_info["license_url"],
                "author_name": author_name,
                "uploader_user": uploader_user,
                "attribution": attribution,
                "author_key": author_key,
                "source_mime": mime,
                "reuse_restrictions": lic_info["reuse_restrictions"],
                "verification_status": lic_info["verification_tag"],
                "scene_group_key": f"{author_key}:{clean_title[:24].lower()}",
                "candidate_quality_score": q_score,
                "quality_score_reasons": q_reasons,
            }
        )

    return rank_verified_candidates_deterministically(verified, seed=seed)


# ── Staging Okuma, Doğrulama ve Uyarlanabilir Kota Planlama ──────────────────


def load_and_verify_existing_staging(
    known_10252_hashes: set[str],
    staging_csv: Path = STAGING_CSV,
    data_dir: Path = DATA_DIR,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    audit_info: dict[str, Any] = {
        "existing_rows_found": 0,
        "preserved_valid_rows": 0,
        "re_downloaded_count": 0,
        "all_png_sha256_verified": True,
        "all_phash_dhash_verified": True,
        "zero_collision_with_10252_hashes": True,
        "status_counts_on_load": {},
        "schema_upgraded_to_36col": False,
        "preserved_record_ids": [],
        "notes": [],
    }
    if not staging_csv.is_file():
        return [], audit_info

    valid_rows: list[dict[str, str]] = []
    with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if header in (LEGACY_30_COLUMNS, LEGACY_34_COLUMNS):
            audit_info["schema_upgraded_to_36col"] = True
        elif header != STAGING_CSV_COLUMNS:
            raise ValueError(f"Mevcut staging CSV sütun şeması tanınmıyor: {header}")
        raw_rows = list(reader)

    audit_info["existing_rows_found"] = len(raw_rows)
    seen_ids: set[str] = set()

    for row in raw_rows:
        rec_id = (row.get("record_id") or "").strip()
        if not rec_id or rec_id in seen_ids:
            raise ValueError(f"Geçersiz veya mükerrer staging record_id: {rec_id!r}")
        seen_ids.add(rec_id)

        img_rel = (row.get("image_path") or "").strip()
        full_png = data_dir / img_rel
        if not img_rel or not full_png.is_file():
            raise FileNotFoundError(f"Korunan aday görseli diskte bulunamadı: {rec_id} -> {full_png}")

        disk_sha = file_sha256(full_png)
        if disk_sha != (row.get("rgb_sha256") or "").strip():
            audit_info["all_png_sha256_verified"] = False
            raise ValueError(f"Korunan aday PNG SHA-256 uyuşmazlığı: {rec_id}")

        with Image.open(full_png) as probe:
            if (probe.format or "").upper() != "PNG":
                raise ValueError(f"Korunan aday PNG formatında değil: {rec_id}")
            if getattr(probe, "is_animated", False) or getattr(probe, "n_frames", 1) > 1:
                raise ValueError(f"Korunan aday animasyonlu: {rec_id}")
            probe.verify()

        with Image.open(full_png) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w != int(row["width"]) or h != int(row["height"]):
                raise ValueError(f"Korunan aday boyut uyuşmazlığı: {rec_id}")
            if compute_phash_64(rgb) != row["phash_64"] or compute_dhash_64(rgb) != row["dhash_64"]:
                audit_info["all_phash_dhash_verified"] = False
                raise ValueError(f"Korunan aday pHash/dHash uyuşmazlığı: {rec_id}")

        row_hashes = {
            row["original_sha256"].strip().lower(),
            row["compat_rgb_sha256"].strip().lower(),
            row["rgb_sha256"].strip().lower(),
        }
        if row_hashes & known_10252_hashes:
            audit_info["zero_collision_with_10252_hashes"] = False
            raise ValueError(f"Korunan aday mevcut 10.252 hash ile çakışıyor: {rec_id}")

        rev_st = (row.get("review_status") or "").strip()
        if rev_st not in VALID_REVIEW_STATUSES:
            raise ValueError(f"Geçersiz staging review_status ({rec_id}): {rev_st!r}")
        if (row.get("calibration_split") or "").strip() != "":
            raise ValueError(f"Alt Aşama 4A.2.1'de calibration_split boş olmalıdır: {rec_id}")

        upgraded = {col: (row.get(col) or "").strip() for col in STAGING_CSV_COLUMNS}
        if not upgraded["uploader_user"] and upgraded["author_key"].startswith("wikimedia_user:"):
            upgraded["uploader_user"] = upgraded["author_key"].removeprefix("wikimedia_user:")
        if not upgraded["author_name"]:
            attr = upgraded["attribution"]
            if " — " in attr and " (" in attr:
                mid_part = attr.split(" — ", 1)[1].split(" (", 1)[0].strip()
                upgraded["author_name"] = mid_part.removeprefix("Author:").strip()
            else:
                upgraded["author_name"] = upgraded["uploader_user"]

        valid_rows.append(upgraded)
        audit_info["preserved_record_ids"].append(rec_id)

    audit_info["preserved_valid_rows"] = len(valid_rows)
    audit_info["status_counts_on_load"] = dict(
        sorted(Counter(r["review_status"] for r in valid_rows).items())
    )
    return valid_rows, audit_info


def save_staging_atomic(rows: list[dict[str, Any]], staging_csv: Path = STAGING_CSV) -> None:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=STAGING_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({col: r.get(col, "") for col in STAGING_CSV_COLUMNS})
    atomic_write_bytes(staging_csv, buf.getvalue().encode("utf-8"))


def parse_key_int_map(raw_spec: str | None, valid_keys: set[str], flag_name: str) -> dict[str, int]:
    """`animals=10,kitchen_objects=15` biçimindeki CLI kota haritalarını ayrıştırır."""
    if not raw_spec or not raw_spec.strip():
        return {}
    result: dict[str, int] = {}
    for part in raw_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"{flag_name} içinde geçersiz öğe (anahtar=sayı bekleniyor): {part!r}")
        k, v_str = [x.strip() for x in part.split("=", 1)]
        if k not in valid_keys:
            raise ValueError(f"{flag_name} içinde tanınmayan anahtar: {k!r}")
        val = int(v_str)
        if val < 0 or val > 100:
            raise ValueError(f"{flag_name} değeri 0..100 aralığında olmalıdır: {k}={val}")
        result[k] = val
    return result


def compute_adaptive_collection_plan(
    staged_rows: list[dict[str, str]],
    *,
    mode: str,
    per_category: int | None = None,
    new_per_category: int | None = None,
    category_new_quotas: dict[str, int] | None = None,
    subcategory_new_quotas: dict[str, int] | None = None,
    final_approved_cap_per_category: int = FINAL_APPROVED_TARGET_PER_CATEGORY,
) -> dict[str, dict[str, Any]]:
    """
    Uyarlanabilir Kota Motoru:
      - `approved` kayıtları onaylı sayar.
      - `pending_review` kayıtları bekleyen aktif aday sayar (kesintide devam ederken
        mevcut `pending_review` adayları dikkate alarak mükerrer fazla indirme yapmaz).
      - `rejected` ve `uncertain_review` kayıtları onaylı veya aktif kota içinde SAYMAZ (0 sayılır).
      - Bir kategorinin `approved` sayısı `final_approved_cap_per_category` (varsayılan 40)
        hedefine ulaşmışsa gereksiz yeni aday toplamaz (`planned_new_additions = 0`).
    """
    category_new_quotas = category_new_quotas or {}
    subcategory_new_quotas = subcategory_new_quotas or {}

    plan: dict[str, dict[str, Any]] = {}

    for cat in CATEGORIES_ORDER:
        sub_names = list(WIKIMEDIA_CATEGORY_SPECS[cat].keys())
        cat_rows = [r for r in staged_rows if r["category"] == cat]

        approved_by_sub = {
            s: sum(1 for r in cat_rows if r["subcategory"] == s and r["review_status"] == "approved")
            for s in sub_names
        }
        pending_by_sub = {
            s: sum(1 for r in cat_rows if r["subcategory"] == s and r["review_status"] == "pending_review")
            for s in sub_names
        }
        rejected_by_sub = {
            s: sum(1 for r in cat_rows if r["subcategory"] == s and r["review_status"] == "rejected")
            for s in sub_names
        }
        uncertain_by_sub = {
            s: sum(1 for r in cat_rows if r["subcategory"] == s and r["review_status"] == "uncertain_review")
            for s in sub_names
        }

        total_approved = sum(approved_by_sub.values())
        total_pending = sum(pending_by_sub.values())
        total_active = total_approved + total_pending

        # Nihai onay hedefi dolmuşsa bu kategoride yeni aday toplama!
        remaining_until_final_cap = max(0, final_approved_cap_per_category - total_approved)

        # Alt kategori bazında açık kota verilmiş mi kontrol et
        explicit_sub_reqs = {
            s: subcategory_new_quotas[f"{cat}/{s}"]
            for s in sub_names
            if f"{cat}/{s}" in subcategory_new_quotas
        }

        add_by_sub = {s: 0 for s in sub_names}

        if remaining_until_final_cap == 0:
            target_new_pending = 0
        elif explicit_sub_reqs:
            for s in sub_names:
                req_pending = explicit_sub_reqs.get(s, 0)
                add_by_sub[s] = max(0, req_pending - pending_by_sub[s])
            target_new_pending = sum(add_by_sub.values())
        else:
            if mode == "batch" or cat in category_new_quotas or new_per_category is not None:
                desired_pending_batch = category_new_quotas.get(
                    cat,
                    new_per_category if new_per_category is not None else 10,
                )
                # Devam (resume) güvenliği: zaten bekleyen pending_review varsa düşülür
                needed_new = max(0, desired_pending_batch - total_pending)
            else:
                # pilot / collect kipi: aktif (approved + pending_review) toplamını hedefe tamamla
                desired_active_total = per_category if per_category is not None else (4 if mode == "pilot" else 50)
                needed_new = max(0, desired_active_total - total_active)

            # deceptive_non_food içinde onaylı sayısı 10'a ulaşmış alt kategorileri aşma
            sub_approved_caps = {
                s: (
                    FINAL_APPROVED_TARGET_PER_DECEPTIVE_SUB
                    if cat == "deceptive_non_food"
                    else final_approved_cap_per_category
                )
                for s in sub_names
            }

            eligible_subs = [s for s in sub_names if approved_by_sub[s] < sub_approved_caps[s]]
            rem = needed_new
            while rem > 0 and eligible_subs:
                # Aktif (approved + pending + planlanan) sayısı en düşük alt kategoriyi dengeli doldur
                chosen = min(
                    eligible_subs,
                    key=lambda s: (
                        approved_by_sub[s] + pending_by_sub[s] + add_by_sub[s],
                        sub_names.index(s),
                    ),
                )
                add_by_sub[chosen] += 1
                rem -= 1

            target_new_pending = sum(add_by_sub.values())

        plan[cat] = {
            "approved": total_approved,
            "pending_review": total_pending,
            "rejected_ignored_in_quota": sum(rejected_by_sub.values()),
            "uncertain_ignored_in_quota": sum(uncertain_by_sub.values()),
            "approved_by_sub": approved_by_sub,
            "pending_by_sub": pending_by_sub,
            "planned_new_by_sub": add_by_sub,
            "planned_new_total": target_new_pending,
            "final_approved_cap_reached": remaining_until_final_cap == 0,
        }

    return plan


def build_exclusion_sets_from_staging(
    staged_rows: list[dict[str, str]],
    known_10252_hashes: set[str],
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """
    Staging tablosundaki kayıtlardan tekillik ve kara liste kümelerini oluşturur:
      - `existing_record_ids`: tüm mevcut record_id değerleri
      - `excluded_orig_keys`: approved, pending_review, rejected ve uncertain_review dahil
        TÜM mevcut Wikimedia `original_id` anahtarları (reddedilen/belirsiz görseller ASLA tekrar indirilmez!)
      - `excluded_hashes`: 10.252 proje hash'i + tüm staging satırlarının 3 SHA-256 alanı
      - `active_author_keys` ve `active_uploaders`: approved, pending_review ve uncertain_review
        kayıtlarının fotoğrafçı ve yükleyici anahtarları.
    """
    existing_record_ids = {r["record_id"] for r in staged_rows}
    excluded_orig_keys = {f"{r['source_dataset']}:{r['original_id']}" for r in staged_rows}
    excluded_hashes = set(known_10252_hashes)
    active_author_keys: set[str] = set()
    active_uploaders: set[str] = set()

    for r in staged_rows:
        excluded_hashes.update(
            {
                r["original_sha256"].strip().lower(),
                r["rgb_sha256"].strip().lower(),
                r["compat_rgb_sha256"].strip().lower(),
            }
        )
        # Reddedilen bir görsel nihai veri kümesine girmeyeceğinden yalnızca aktif/belirsiz
        # adayların fotoğrafçısı tekillik kilidi oluşturur (görselin kendisi ise orig_key + SHA ile kalıcı yasaklıdır).
        if r["review_status"] != "rejected":
            if r.get("author_key"):
                active_author_keys.add(r["author_key"])
            if r.get("uploader_user"):
                active_uploaders.add(r["uploader_user"].strip().lower())

    return (
        existing_record_ids,
        excluded_orig_keys,
        excluded_hashes,
        active_author_keys,
        active_uploaders,
    )


# ── Yakın-Kopya İşaretleme ve Rapor Üretimi ───────────────────────────────────


def annotate_suspicious_near_duplicates(
    rows: list[dict[str, Any]],
    ood_perceptual: list[dict[str, str]],
) -> list[dict[str, Any]]:
    warnings_by_id: dict[str, list[str]] = defaultdict(list)
    suspicious_pairs: list[dict[str, Any]] = []

    for i in range(len(rows)):
        ri = rows[i]
        if ri.get("review_status") == "rejected":
            continue
        for j in range(i + 1, len(rows)):
            rj = rows[j]
            if rj.get("review_status") == "rejected":
                continue
            p_dist = hamming_distance_hex64(ri["phash_64"], rj["phash_64"])
            d_dist = hamming_distance_hex64(ri["dhash_64"], rj["dhash_64"])
            if p_dist <= PHASH_SUSPICIOUS_THRESHOLD or d_dist <= DHASH_SUSPICIOUS_THRESHOLD:
                warnings_by_id[ri["record_id"]].append(
                    f"aday:{rj['record_id']}(pHash={p_dist},dHash={d_dist})"
                )
                warnings_by_id[rj["record_id"]].append(
                    f"aday:{ri['record_id']}(pHash={p_dist},dHash={d_dist})"
                )
                suspicious_pairs.append(
                    {
                        "pair_type": "candidate_vs_candidate",
                        "left_id": ri["record_id"],
                        "left_category": ri["category"],
                        "right_id": rj["record_id"],
                        "right_category": rj["category"],
                        "phash_distance": p_dist,
                        "dhash_distance": d_dist,
                    }
                )

    for ri in rows:
        if ri.get("review_status") == "rejected":
            continue
        for ood_ref in ood_perceptual:
            p_dist = hamming_distance_hex64(ri["phash_64"], ood_ref["phash_64"])
            d_dist = hamming_distance_hex64(ri["dhash_64"], ood_ref["dhash_64"])
            if p_dist <= PHASH_SUSPICIOUS_THRESHOLD or d_dist <= DHASH_SUSPICIOUS_THRESHOLD:
                warnings_by_id[ri["record_id"]].append(
                    f"{ood_ref['ref_id']}(pHash={p_dist},dHash={d_dist})"
                )
                suspicious_pairs.append(
                    {
                        "pair_type": "candidate_vs_ood600",
                        "left_id": ri["record_id"],
                        "left_category": ri["category"],
                        "right_id": ood_ref["ref_id"],
                        "right_category": "ood_eval_25",
                        "phash_distance": p_dist,
                        "dhash_distance": d_dist,
                    }
                )

    for r in rows:
        r["near_dup_warning"] = "; ".join(warnings_by_id.get(r["record_id"], []))

    return suspicious_pairs


def inspect_inactive_oid_files() -> dict[str, Any]:
    files_info: list[dict[str, Any]] = []
    total_oid_bytes = 0
    for fname in LEGACY_INACTIVE_OID_FILES:
        fpath = NON_FOOD_SOURCES_DIR / fname
        if fpath.is_file():
            sz = fpath.stat().st_size
            total_oid_bytes += sz
            files_info.append(
                {
                    "filename": fname,
                    "size_bytes": sz,
                    "size_mb": round(sz / (1024 * 1024), 2),
                    "preserved_untouched": True,
                }
            )
    return {
        "active_in_pipeline": False,
        "status_note": (
            "Seçenek A onayı doğrultusunda Open Images V7 dosyaları aktif veri toplama "
            "sürecinde KULLANILMAMAKTADIR; ilk pilottan kalan dosyalar silinmeden korunmuştur."
        ),
        "preserved_files": files_info,
        "total_preserved_bytes": total_oid_bytes,
        "total_preserved_mb": round(total_oid_bytes / (1024 * 1024), 2),
    }


def write_manifest_and_report(
    *,
    rows: list[dict[str, Any]],
    suspicious_pairs: list[dict[str, Any]],
    rejection_counters: dict[str, int],
    preserved_audit: dict[str, Any],
    decision_import_summary: dict[str, Any] | None,
    collection_plan: dict[str, Any],
    newly_downloaded_count: int,
    protected_hashes_before: dict[str, str],
    protected_hashes_after: dict[str, str],
    mode: str,
    manifest_json: Path = CANDIDATE_LICENSE_MANIFEST_JSON,
    report_json: Path = COLLECTION_REPORT_JSON,
) -> None:
    manifest_entries = [
        {
            "record_id": r["record_id"],
            "category": r["category"],
            "subcategory": r["subcategory"],
            "source_dataset": r["source_dataset"],
            "source_split": r["source_split"],
            "original_id": r["original_id"],
            "title": r["title"],
            "source_url": r["source_url"],
            "download_url": r["download_url"],
            "license": r["license"],
            "license_url": r["license_url"],
            "author_name": r["author_name"],
            "uploader_user": r["uploader_user"],
            "attribution": r["attribution"],
            "author_key": r["author_key"],
            "source_mime": r["source_mime"],
            "reuse_restrictions": r["reuse_restrictions"],
            "source_verification_status": r["source_verification_status"],
            "original_sha256": r["original_sha256"],
            "rgb_sha256": r["rgb_sha256"],
            "compat_rgb_sha256": r["compat_rgb_sha256"],
            "review_status": r["review_status"],
            "review_reason": r.get("review_reason", ""),
            "reviewer_note": r.get("reviewer_note", ""),
            "reviewed_at_utc": r.get("reviewed_at_utc", ""),
        }
        for r in rows
    ]
    manifest_payload = {
        "stage": "4A.2.1_candidate_pool",
        "approved_source_option": "Option_A_Wikimedia_Commons_All_6_Categories",
        "notice": (
            "Bu manifesto aday havuzundaki tüm kayıtları (pending_review, approved, rejected, "
            "uncertain_review) içerir; nihai 240 görsellik veri kümesi henüz oluşturulmamıştır."
        ),
        "total_candidates": len(manifest_entries),
        "status_counts": dict(sorted(Counter(r["review_status"] for r in rows).items())),
        "candidates": manifest_entries,
    }
    atomic_write_bytes(
        manifest_json,
        (json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )

    cat_counts = Counter(r["category"] for r in rows)
    status_counts = Counter(r["review_status"] for r in rows)
    cat_status_breakdown = {
        cat: dict(
            sorted(Counter(r["review_status"] for r in rows if r["category"] == cat).items())
        )
        for cat in CATEGORIES_ORDER
    }
    sub_counts = Counter(f"{r['category']}/{r['subcategory']}" for r in rows)
    lic_counts = Counter(r["license"] for r in rows)
    mime_counts = Counter(r["source_mime"] for r in rows)

    non_rejected = [r for r in rows if r["review_status"] != "rejected"]
    disk_bytes = current_non_food_disk_usage()
    oid_inactive_info = inspect_inactive_oid_files()
    active_non_food_bytes = max(0, disk_bytes - oid_inactive_info["total_preserved_bytes"])

    report_payload = {
        "stage": "4A.2.1",
        "approved_option": "Option A — Wikimedia Commons Action API (Two-Tier Selection + Decision Sync)",
        "mode": mode,
        "seed": SEED,
        "total_staged_records": len(rows),
        "newly_downloaded_this_run": newly_downloaded_count,
        "status_counts": dict(sorted(status_counts.items())),
        "counts_by_category_total": {c: cat_counts[c] for c in CATEGORIES_ORDER},
        "counts_by_category_and_status": cat_status_breakdown,
        "counts_by_subcategory": dict(sorted(sub_counts.items())),
        "collection_plan_snapshot": collection_plan,
        "decision_import_summary": decision_import_summary,
        "preserved_pilot_audit": preserved_audit,
        "all_calibration_split_empty": all(r["calibration_split"] == "" for r in rows),
        "staging_csv_column_count": len(STAGING_CSV_COLUMNS),
        "staging_csv_columns": STAGING_CSV_COLUMNS,
        "counts_by_source_mime": dict(sorted(mime_counts.items())),
        "counts_by_license": dict(sorted(lic_counts.items())),
        "photographer_and_uploader_diversity_non_rejected": {
            "non_rejected_candidates": len(non_rejected),
            "unique_author_keys": len({r["author_key"] for r in non_rejected}),
            "unique_uploader_users": len(
                {r["uploader_user"].lower() for r in non_rejected if r["uploader_user"]}
            ),
            "max_candidates_per_author_key": max(
                Counter(r["author_key"] for r in non_rejected).values(), default=0
            ),
            "max_candidates_per_uploader": max(
                Counter(r["uploader_user"].lower() for r in non_rejected if r["uploader_user"]).values(),
                default=0,
            ),
        },
        "rejection_summary_this_run": dict(sorted(rejection_counters.items())),
        "hash_and_near_duplicate_scope": {
            "exact_hash_checked_against_10252_records": True,
            "exact_hash_fields_checked": ["original_sha256", "compat_rgb_sha256", "rgb_sha256"],
            "perceptual_hash_checked_within_candidate_pool": True,
            "perceptual_hash_checked_against_600_ood_pngs": True,
            "perceptual_hash_checked_against_train_eval_arrow": False,
            "perceptual_hash_checked_against_test_arrow": False,
            "suspicious_near_duplicate_pair_count": len(suspicious_pairs),
            "suspicious_near_duplicate_pairs": suspicious_pairs,
        },
        "inactive_legacy_open_images_files": oid_inactive_info,
        "disk_usage": {
            "non_food_total_bytes": disk_bytes,
            "non_food_total_mb": round(disk_bytes / (1024 * 1024), 2),
            "active_wikimedia_and_outputs_mb": round(active_non_food_bytes / (1024 * 1024), 2),
            "inactive_preserved_oid_csv_mb": oid_inactive_info["total_preserved_mb"],
            "budget_limit_bytes": MAX_TOTAL_DISK_BYTES,
            "within_1gb_budget": disk_bytes <= MAX_TOTAL_DISK_BYTES,
        },
        "protected_files_sha256": {
            "before": protected_hashes_before,
            "after": protected_hashes_after,
            "unchanged": protected_hashes_before == protected_hashes_after,
        },
    }
    atomic_write_bytes(
        report_json,
        (json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


# ── Ana Çalıştırma Akışı ──────────────────────────────────────────────────────


def next_record_id(category: str, existing_ids: set[str]) -> str:
    seq = 1
    while True:
        cid = f"nf_cand_{category}_{seq:03d}"
        if cid not in existing_ids:
            return cid
        seq += 1


def run_pipeline(
    *,
    mode: str,
    per_category: int | None = None,
    new_per_category: int | None = None,
    category_new_quotas: dict[str, int] | None = None,
    subcategory_new_quotas: dict[str, int] | None = None,
    final_approved_cap: int = FINAL_APPROVED_TARGET_PER_CATEGORY,
    decisions_csv: Path | None = None,
    allow_decision_override: bool = False,
    staging_csv: Path = STAGING_CSV,
    manifest_json: Path = CANDIDATE_LICENSE_MANIFEST_JSON,
    report_json: Path = COLLECTION_REPORT_JSON,
) -> int:
    for forbidden in FORBIDDEN_FINAL_FILES:
        if forbidden.exists():
            raise RuntimeError(f"Yasaklı nihai dosya tespit edildi: {forbidden}")

    protected_before = {
        "dev_cal_csv": file_sha256(DEV_CAL_CSV),
        "dev_val_csv": file_sha256(DEV_VAL_CSV),
        "clean_eval_25_csv": file_sha256(CLEAN_EVAL_25_CSV),
        "ood_eval_25_csv": file_sha256(OOD_EVAL_25_CSV),
    }

    _, known_10252_hashes, ood_perceptual = load_existing_project_hashes_and_ood_phashes()
    staged_rows, preserved_audit = load_and_verify_existing_staging(
        known_10252_hashes, staging_csv=staging_csv
    )

    decision_summary: dict[str, Any] | None = None
    if decisions_csv is not None:
        parsed_decisions = parse_and_validate_decisions_file(decisions_csv)
        staged_rows, decision_summary = apply_decisions_to_staging_rows(
            staged_rows,
            parsed_decisions,
            allow_override=allow_decision_override,
        )
        save_staging_atomic(staged_rows, staging_csv=staging_csv)
        print(
            f"Karar aktarımı doğrulandı ve uygulandı: "
            f"yeni={decision_summary['newly_applied']}, "
            f"değişmeyen={decision_summary['unchanged_idempotent']}, "
            f"durumlar={decision_summary['resulting_status_counts']}"
        )

    plan = compute_adaptive_collection_plan(
        staged_rows,
        mode=mode,
        per_category=per_category,
        new_per_category=new_per_category,
        category_new_quotas=category_new_quotas,
        subcategory_new_quotas=subcategory_new_quotas,
        final_approved_cap_per_category=final_approved_cap,
    )

    if mode in ("verify-only", "apply-decisions"):
        suspicious_pairs = annotate_suspicious_near_duplicates(staged_rows, ood_perceptual)
        save_staging_atomic(staged_rows, staging_csv=staging_csv)
        protected_after = {
            "dev_cal_csv": file_sha256(DEV_CAL_CSV),
            "dev_val_csv": file_sha256(DEV_VAL_CSV),
            "clean_eval_25_csv": file_sha256(CLEAN_EVAL_25_CSV),
            "ood_eval_25_csv": file_sha256(OOD_EVAL_25_CSV),
        }
        if protected_before != protected_after:
            raise AssertionError("Korunan CSV dosyalarının SHA-256 değerleri değişti!")
        write_manifest_and_report(
            rows=staged_rows,
            suspicious_pairs=suspicious_pairs,
            rejection_counters={},
            preserved_audit=preserved_audit,
            decision_import_summary=decision_summary,
            collection_plan=plan,
            newly_downloaded_count=0,
            protected_hashes_before=protected_before,
            protected_hashes_after=protected_after,
            mode=mode,
            manifest_json=manifest_json,
            report_json=report_json,
        )
        print(
            f"ÇEVRİMDIŞI İŞLEM TAMAMLANDI (kip={mode}): "
            f"{len(staged_rows)} kayıt, {len(suspicious_pairs)} şüpheli yakın-kopya çifti."
        )
        return 0

    total_planned_new = sum(p["planned_new_total"] for p in plan.values())
    if total_planned_new == 0:
        print("Planlanan yeni aday sayısı 0; ağ isteği gönderilmeden tamamlandı.")
        return 0

    NON_FOOD_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    rejections: Counter[str] = Counter()
    newly_downloaded = 0

    (
        existing_record_ids,
        excluded_orig_keys,
        excluded_hashes,
        active_author_keys,
        active_uploaders,
    ) = build_exclusion_sets_from_staging(staged_rows, known_10252_hashes)

    timeout = httpx.Timeout(connect=HTTP_CONNECT_TIMEOUT, read=HTTP_READ_TIMEOUT, write=10.0, pool=10.0)
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(timeout=timeout, headers=headers) as client:
        ping_status, _, _ = http_get_bytes_bounded(
            client,
            WIKIMEDIA_API_URL,
            params={"action": "query", "meta": "siteinfo", "format": "json"},
            max_bytes=256 * 1024,
            polite_delay=0.05,
        )
        if ping_status != 200:
            raise RuntimeError(
                f"Wikimedia Commons API erişilemedi (HTTP {ping_status}). Ağ erişimini kontrol edin."
            )

        for cat in CATEGORIES_ORDER:
            cat_plan = plan[cat]
            planned_by_sub: dict[str, int] = cat_plan["planned_new_by_sub"]
            cat_new_needed = cat_plan["planned_new_total"]
            print(
                f"\n[{cat}] Onaylı={cat_plan['approved']} | Bekleyen={cat_plan['pending_review']} | "
                f"Planlanan Yeni={cat_new_needed} | Alt Hedefler={planned_by_sub}"
            )
            if cat_new_needed <= 0:
                continue

            sub_specs = WIKIMEDIA_CATEGORY_SPECS[cat]
            for sub_name, sub_add_target in planned_by_sub.items():
                if sub_add_target <= 0:
                    continue

                wm_pool = fetch_wikimedia_candidates_for_spec(
                    client,
                    category=cat,
                    subcategory=sub_name,
                    query_spec=sub_specs[sub_name],
                    rejections=rejections,
                    seed=SEED,
                )

                added_in_sub = 0
                dl_attempts = 0
                max_dl_attempts = max(20, sub_add_target * 6)

                for wc in wm_pool:
                    if added_in_sub >= sub_add_target or dl_attempts >= max_dl_attempts:
                        break

                    orig_key = f"wikimedia_commons:{wc['original_id']}"
                    if orig_key in excluded_orig_keys:
                        rejections["already_staged_or_rejected_orig_id"] += 1
                        continue

                    up_low = wc["uploader_user"].strip().lower()
                    if wc["author_key"] in active_author_keys or up_low in active_uploaders:
                        rejections["duplicate_author_or_uploader_rejected"] += 1
                        continue

                    dl_attempts += 1
                    check_disk_budget_or_raise(MAX_SINGLE_IMAGE_BYTES)
                    dl_status, raw_bytes, _ = http_get_bytes_bounded(
                        client,
                        wc["download_url"],
                        max_bytes=MAX_SINGLE_IMAGE_BYTES,
                        polite_delay=WIKIMEDIA_DELAY_SECONDS,
                    )
                    if dl_status != 200 or not raw_bytes:
                        rejections[f"image_download_http_{dl_status}"] += 1
                        continue

                    try:
                        transformed = validate_and_transform_candidate_image(raw_bytes)
                    except ValueError as exc:
                        err_tag = str(exc).split(":", 1)[0][:40]
                        rejections[f"image_validation:{err_tag}"] += 1
                        continue

                    cand_hashes = {
                        transformed["original_sha256"].lower(),
                        transformed["compat_rgb_sha256"].lower(),
                        transformed["rgb_sha256"].lower(),
                    }
                    if cand_hashes & excluded_hashes:
                        rejections["exact_sha256_collision"] += 1
                        continue

                    rec_id = next_record_id(cat, existing_record_ids)
                    png_filename = f"{rec_id}_{transformed['rgb_sha256'][:12]}.png"
                    png_rel_path = f"non_food_images/{png_filename}"
                    png_full_path = DATA_DIR / png_rel_path

                    check_disk_budget_or_raise(len(transformed["png_bytes"]) + 4096)
                    with open(png_full_path, mode="xb") as pf:
                        pf.write(transformed["png_bytes"])

                    if file_sha256(png_full_path) != transformed["rgb_sha256"]:
                        png_full_path.unlink(missing_ok=True)
                        rejections["png_roundtrip_sha_mismatch"] += 1
                        continue

                    # YENİ ADAYLAR HER ZAMAN pending_review OLARAK BAŞLATILIR
                    new_row = {
                        "record_id": rec_id,
                        "category": cat,
                        "subcategory": sub_name,
                        "expected_status": "not_food",
                        "calibration_split": "",
                        "source_dataset": "wikimedia_commons",
                        "source_split": "commons_file",
                        "original_id": wc["original_id"],
                        "source_url": wc["source_url"],
                        "download_url": wc["download_url"],
                        "title": wc["title"],
                        "license": wc["license"],
                        "license_url": wc["license_url"],
                        "author_name": wc["author_name"],
                        "uploader_user": wc["uploader_user"],
                        "attribution": wc["attribution"],
                        "author_key": wc["author_key"],
                        "source_mime": wc["source_mime"],
                        "reuse_restrictions": wc["reuse_restrictions"],
                        "width": str(transformed["width"]),
                        "height": str(transformed["height"]),
                        "image_path": png_rel_path,
                        "original_sha256": transformed["original_sha256"],
                        "rgb_sha256": transformed["rgb_sha256"],
                        "compat_rgb_sha256": transformed["compat_rgb_sha256"],
                        "phash_64": transformed["phash_64"],
                        "dhash_64": transformed["dhash_64"],
                        "source_verification_status": wc["verification_status"],
                        "food_absence_label_state": "wikimedia_two_tier_filtered_unverified",
                        "applied_transforms": transformed["applied_transforms"],
                        "scene_group_key": wc["scene_group_key"],
                        "near_dup_warning": "",
                        "review_status": "pending_review",
                        "review_reason": "",
                        "reviewer_note": "",
                        "reviewed_at_utc": "",
                    }

                    staged_rows.append(new_row)
                    existing_record_ids.add(rec_id)
                    excluded_orig_keys.add(orig_key)
                    active_author_keys.add(wc["author_key"])
                    active_uploaders.add(up_low)
                    excluded_hashes.update(cand_hashes)
                    added_in_sub += 1
                    newly_downloaded += 1

                    save_staging_atomic(staged_rows, staging_csv=staging_csv)
                    print(
                        f"  ✓ [{cat}/{sub_name}] +{added_in_sub}/{sub_add_target} -> {rec_id} "
                        f"(q_score={wc['candidate_quality_score']}, {wc['license']}, {wc['title'][:40]})"
                    )

    staged_rows.sort(key=lambda r: (CATEGORIES_ORDER.index(r["category"]), r["record_id"]))
    suspicious_pairs = annotate_suspicious_near_duplicates(staged_rows, ood_perceptual)
    save_staging_atomic(staged_rows, staging_csv=staging_csv)

    final_plan_snapshot = compute_adaptive_collection_plan(
        staged_rows,
        mode="verify-only",
        final_approved_cap_per_category=final_approved_cap,
    )

    protected_after = {
        "dev_cal_csv": file_sha256(DEV_CAL_CSV),
        "dev_val_csv": file_sha256(DEV_VAL_CSV),
        "clean_eval_25_csv": file_sha256(CLEAN_EVAL_25_CSV),
        "ood_eval_25_csv": file_sha256(OOD_EVAL_25_CSV),
    }
    if protected_before != protected_after:
        raise AssertionError("Korunan CSV dosyalarının SHA-256 değerleri değişti!")

    write_manifest_and_report(
        rows=staged_rows,
        suspicious_pairs=suspicious_pairs,
        rejection_counters=dict(rejections),
        preserved_audit=preserved_audit,
        decision_import_summary=decision_summary,
        collection_plan=final_plan_snapshot,
        newly_downloaded_count=newly_downloaded,
        protected_hashes_before=protected_before,
        protected_hashes_after=protected_after,
        mode=mode,
        manifest_json=manifest_json,
        report_json=report_json,
    )

    print("\n" + "=" * 74)
    print(
        f"TOPLAMA TAMAMLANDI (kip={mode}) — Toplam Staging: {len(staged_rows)} "
        f"(Yeni İndirilen: {newly_downloaded})"
    )
    print(f"  • Durum dağılımı            : {dict(sorted(Counter(r['review_status'] for r in staged_rows).items()))}")
    print(f"  • Şüpheli yakın-kopya çifti : {len(suspicious_pairs)}")
    print(f"  • Toplam disk kullanımı     : {current_non_food_disk_usage() / (1024 * 1024):.2f} MB")
    print("=" * 74)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NutriAI Alt Aşama 4A.2.1 — Wikimedia Commons Yemek Dışı Aday Toplama ve Karar Yönetimi Betiği"
    )
    parser.add_argument(
        "--mode",
        choices=("pilot", "batch", "collect", "apply-decisions", "verify-only"),
        default="verify-only",
        help=(
            "'verify-only' (çevrimdışı doğrulama), 'apply-decisions' (çevrimdışı karar aktarımı), "
            "'batch' (kontrollü yeni aday turu), 'pilot' veya 'collect'."
        ),
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=None,
        help="pilot/collect kipinde kategori başına toplam aktif hedef (varsayılan: pilot=4, collect=50).",
    )
    parser.add_argument(
        "--new-per-category",
        type=int,
        default=None,
        help="batch kipinde mevcut onaylılara ek olarak her kategoriden toplanacak yeni pending_review aday sayısı (örn. 10).",
    )
    parser.add_argument(
        "--category-new-quotas",
        type=str,
        default=None,
        help="Kategori bazlı özel yeni aday kotaları (örn. 'animals=10,kitchen_objects=15').",
    )
    parser.add_argument(
        "--subcategory-new-quotas",
        type=str,
        default=None,
        help="Alt kategori bazlı özel yeni aday kotaları (örn. 'kitchen_objects/cutlery_utensil=5').",
    )
    parser.add_argument(
        "--target-approved-per-category",
        type=int,
        default=FINAL_APPROVED_TARGET_PER_CATEGORY,
        help="Kategori başına nihai onaylı üst sınırı (varsayılan: 40; dolduğunda yeni aday toplanmaz).",
    )
    parser.add_argument(
        "--decisions-csv",
        type=Path,
        default=None,
        help="Kullanıcının dışa aktardığı karar dosyası (CSV veya JSON; salt okunur incelenir).",
    )
    parser.add_argument(
        "--allow-decision-override",
        action="store_true",
        help="Mevcut onay/ret/belirsiz bir kararın değiştirilmesine açık kullanıcı onayıyla izin verir.",
    )
    parser.add_argument(
        "--staging-csv",
        type=Path,
        default=STAGING_CSV,
        help="Staging CSV dosya yolu.",
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=CANDIDATE_LICENSE_MANIFEST_JSON,
        help="Aday lisans manifestosu JSON yolu.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=COLLECTION_REPORT_JSON,
        help="Koleksiyon raporu JSON yolu.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.per_category is not None and (args.per_category < 1 or args.per_category > 80):
        raise ValueError("--per-category 1..80 aralığında olmalıdır.")
    if args.new_per_category is not None and (args.new_per_category < 0 or args.new_per_category > 80):
        raise ValueError("--new-per-category 0..80 aralığında olmalıdır.")
    if args.mode == "apply-decisions" and args.decisions_csv is None:
        raise ValueError("--mode apply-decisions için --decisions-csv zorunludur.")

    valid_cats = set(CATEGORIES_ORDER)
    valid_subs = {
        f"{cat}/{sub}"
        for cat, sub_map in WIKIMEDIA_CATEGORY_SPECS.items()
        for sub in sub_map
    }
    cat_quotas = parse_key_int_map(args.category_new_quotas, valid_cats, "--category-new-quotas")
    sub_quotas = parse_key_int_map(args.subcategory_new_quotas, valid_subs, "--subcategory-new-quotas")

    return run_pipeline(
        mode=args.mode,
        per_category=args.per_category,
        new_per_category=args.new_per_category,
        category_new_quotas=cat_quotas,
        subcategory_new_quotas=sub_quotas,
        final_approved_cap=args.target_approved_per_category,
        decisions_csv=args.decisions_csv,
        allow_decision_override=args.allow_decision_override,
        staging_csv=args.staging_csv,
        manifest_json=args.manifest_json,
        report_json=args.report_json,
    )


if __name__ == "__main__":
    sys.exit(main())
