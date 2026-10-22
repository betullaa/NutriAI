#!/usr/bin/env python3
"""
NutriAI — 25 Sınıflı Model İçin OOD (Dağılım Dışı) Veri Seti Hazırlama Scripti
=============================================================================
Bu script, 25 sınıflı MobileNetV3-Small yemek tanıma modelimizin (TurkishFoods-25)
tanımadığı yemekleri (Out-of-Distribution / OOD) tespit edebilmesini değerlendirmek
amacıyla açık gıda veri seti Food-101 ('ethz/food101') üzerinden temiz ve dengeli
bir test listesi ('ml/data/ood_eval_25.csv') hazırlar.

Önemli Metodolojik İlkeler ve Güvenlik Önlemleri:
  1. Yalnızca 'train' Bölümünün Kullanılması:
     - Food-101 veri setindeki 'validation' bölümü orijinal benchmark'ın test
       fotoğraflarına karşılık geldiğinden OOD adayları YALNIZCA 'train'
       bölümünden seçilir. 'validation' veya 'test' bölümleri asla yüklenmez.
  2. Resmi Lisans ve Telif Hakkı Bildirimi:
     - Food-101 fotoğraflarının tamamı genel Creative Commons lisanslı kabul edilmez.
     - Veri seti yalnızca ticari olmayan akademik araştırma ve eğitim amaçlıdır;
       araştırma dışı kullanımlar Flickr'daki fotoğraf sahiplerinden izin gerektirebilir.
  3. 25 Sınıflı Modelin Bildiği Sınıfların Tam İzolasyonu:
     - 25 sınıflı modelimizin bildiği hiçbir kategori (özellikle Food-101'de de
       yer alan 'baklava') OOD kümesine dahil edilmez.
     - 'manti' ile görsel benzerlik taşıyan 'dumplings', 'gyoza', 'ravioli' veya
       'borek' ile karışabilecek 'samosa' gibi belirsiz sınıflar elenir.
  4. Yakın-OOD (Near-OOD) ve Uzak-OOD (Far-OOD) Ayrımı:
     - Uzak-OOD (Far-OOD): Türk mutfağında karşılığı olmayan evrensel fast-food
       ve Uzakdoğu yemekleri (pizza, hamburger, sushi, hot_dog, tacos, french_fries, waffles).
     - Yakın-OOD (Near-OOD): Hamur, fırın veya salata dokusuyla Türk yemeklerine
       görsel benzerlik taşıyabilen ancak 25 sınıfta yer almayan Batı/Akdeniz yemekleri
       (spaghetti_bolognese, lasagna, caesar_salad).
  5. 'streaming=True' ile Bellek ve İndirme Koruması:
     - Tüm veri setinin (5+ GB) gereksiz yere indirilmesini önlemek için veri akış
       modunda ('streaming=True') okunur.
     - Sınıf başına dengeli 60 görsel hedeflenir. Akış sınırı ('MAX_STREAM_INSPECT')
       dahilinde hedefe ulaşılamazsa veri setinin tamamı otomatik olarak indirilmez;
       sınırlama açıkça raporlanır.
  6. Kayıpsız RGB PNG Formatı ve Güvenilir Yeniden Erişim:
     - JPEG kayıplı sıkıştırmasının pikselleri bozarak SHA-256 uyuşmazlığı
       yaratmasını engellemek için seçilen temiz OOD görselleri kayıpsız
       RGB PNG (.png) biçiminde 'ml/data/ood_images_25/' altına kaydedilir.
     - Kaydetmeden önce hesaplanan RGB PNG SHA-256 ile diske kaydedilip
       yeniden açılan PNG dosyasının aynı yöntemle hesaplanan SHA-256 değerinin
       birebir eşleştiği doğrulanır. Eşleşmeyen veya kaydedilemeyen dosyalar
       OOD CSV listesine dahil edilmez.
     - CSV içindeki 'image_path' değerleri doğrudan '.png' uzantılı yerel dosyalara
       işaret eder. Böylece sonraki OOD değerlendirme kodu ağ bağlantısına veya
       streaming indeks uyumsuzluğuna bağımlı kalmadan doğrudan yerel dosyadan
       görseli okuyabilir.
  7. RGB PNG Normalizasyonu ve SHA-256 Sızıntı Denetimi:
     - Tüm OOD adaylarının SHA-256 hash'leri 'clean_train_25.csv' (8.507) ve
       'clean_eval_25.csv' (1.145) listeleriyle karşılaştırılır; tek bir ortak
       hash bile varsa OOD listesinden çıkarılır.
  8. OOD İçi Tekilleştirme:
     - OOD kümesinin kendi içindeki mükerrer kopyalar ayıklanır.
"""

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

from datasets import load_dataset
from PIL import Image

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

SOURCE_DATASET_NAME = "ethz/food101"
SOURCE_SPLIT = "train"  # Yalnızca train; validation/test ASLA açılmaz

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# NutriAI 25 Sınıflı Temiz Referans Dosyaları (Sızıntı denetimi için)
CLEAN_TRAIN_25_CSV = DATA_DIR / "clean_train_25.csv"
CLEAN_EVAL_25_CSV = DATA_DIR / "clean_eval_25.csv"

# Hedef OOD Çıktı Dosyaları ve Yerel Görsel Deposu
OOD_EVAL_25_CSV = DATA_DIR / "ood_eval_25.csv"
OOD_IMAGES_DIR = DATA_DIR / "ood_images_25"
REPORT_JSON_PATH = OUTPUT_DIR / "prepare_ood_25class_report.json"

# Sınıf Başına Varsayılan Hedef Örnek Sayısı
DEFAULT_MAX_SAMPLES_PER_CLASS = 60

# Streaming Akış İnceleme Üst Sınırı (Veri setinin tamamının indirilmesini engeller)
# Food-101 train bölümünde 75.750 örnek vardır; akış sırasında aşırı ağ trafiğini
# önlemek amacıyla taranacak maksimum örnek sayısı sınırlandırılır.
MAX_STREAM_INSPECT = 25000

# Modelimizin Bildiği 25 Sınıf (Bu isimler OOD olamaz!)
KNOWN_25_CLASSES = {
    "asure", "baklava", "biber_dolmasi", "borek", "cig_kofte",
    "enginar", "et_sote", "gozleme", "hamsi", "hunkar_begendi",
    "icli_kofte", "ispanak", "izmir_kofte", "karniyarik", "kebap",
    "kisir", "kuru_fasulye", "lahmacun", "lokum", "manti",
    "mucver", "pirinc_pilavi", "simit", "taze_fasulye", "yaprak_sarma",
}

# ── Seçilen OOD Kategorileri ve Gerekçeleri ────────────────────────────────────

# 1. Uzak-OOD (Far-OOD): Türk mutfağında doğrudan karşılığı olmayan evrensel yemekler
FAR_OOD_CATEGORIES = {
    "pizza": "Kullanıcı testlerinde börekle karışan, belirgin İtalyan/fast-food yemeği.",
    "hamburger": "Amerikan fast-food köfte/ekmek formatı; kebap veya köftelerimizden yapısal olarak farklı.",
    "sushi": "Uzakdoğu mutfağı; çiğ balık ve pirinç rulosu formatı.",
    "hot_dog": "Sosisli sandviç formatı; modelin eğitim verisinde bulunmaz.",
    "tacos": "Meksika mutfağı; mısır tortillası ve salsa sunumu.",
    "french_fries": "Evrensel parmak patates kızartması; garnitür/atıştırmalık formatı.",
    "waffles": "Karakteristik ızgara desenli tatlı hamur işi.",
}

# 2. Yakın-OOD (Near-OOD): Hamur, fırın veya salata dokusuyla Türk yemeklerine
# görsel/yapısal benzerlik taşıyabilen ancak 25 sınıfta yer almayan yemekler
NEAR_OOD_CATEGORIES = {
    "spaghetti_bolognese": "Kıymalı makarna formatı; salçalı kıyma dokusuyla yakın-OOD zorluk testi.",
    "lasagna": "Katmanlı fırın yemeği; börek veya fırın yemeklerine benzer doku taşır.",
    "caesar_salad": "Krutonlu ve peynirli tavuk salatası; yeşillik ve meze kategorisine yakın doku.",
}

ALL_SELECTED_OOD_CATEGORIES = dict(**FAR_OOD_CATEGORIES, **NEAR_OOD_CATEGORIES)

# 3. Food-101'den Bilerek Elenen Çelişkili / Belirsiz Sınıflar
EXCLUDED_FOOD101_CLASSES = {
    "baklava": "DOĞRUDAN ÇAKIŞMA: NutriAI 25 sınıflı modelimizin resmi eğitim sınıfıdır.",
    "dumplings": "GÖRSEL BELİRSİZLİK: Mantı ile birebir aynı haşlama hamur dokusu taşır.",
    "gyoza": "GÖRSEL BELİRSİZLİK: Mantı ve kızarmış hamur işleriyle görsel örtüşme riski.",
    "ravioli": "GÖRSEL BELİRSİZLİK: İtalyan mantısı; kıymalı hamur yapısı mantı ile karışabilir.",
    "samosa": "GÖRSEL BELİRSİZLİK: Muska böreği veya sigara böreğine çok benzer üçgen kızarmış hamur dokusu.",
    "falafel": "GÖRSEL BELİRSİZLİK: Çiğ köfte veya içli köfte ile dokusal benzerlik riski.",
    "fried_rice": "GÖRSEL BELİRSİZLİK: Pirinç pilavı ile pirinç dokusu örtüşmesi.",
    "hummus": "YAKIN MEZE: Türk sofralarında yaygın tüketilen meze kültürü örtüşmesi.",
}

# 4. Resmi Lisans ve Telif Hakkı Beyanı (Official Dataset License Disclaimer)
OFFICIAL_DATASET_LICENSE = {
    "dataset": "Food-101",
    "citation": "Bossard, Guillaumin, Van Gool — Food-101 — Mining Discriminative Components with Random Forests, ECCV 2014",
    "official_disclaimer": (
        "We do not own the copyright of the images. All images were obtained from Flickr. "
        "The dataset is made available for non-commercial research and educational purposes only. "
        "Commercial use or use beyond non-commercial scientific research may require explicit "
        "permission from the respective image copyright owners on Flickr."
    ),
    "turkish_legal_notice": (
        "Food-101 fotoğraflarının tamamının genel olarak serbest Creative Commons lisanslı olduğu "
        "varsayılamaz. Veri seti resmi olarak yalnızca ticari olmayan akademik araştırma ve eğitim "
        "amacıyla sunulmuştur; ticari veya araştırma dışı kullanımlar Flickr'daki asıl fotoğraf "
        "sahiplerinden izin alınmasını gerektirebilir."
    ),
}

LINE = "─" * 72
DOUBLE_LINE = "═" * 72


# ── Veri Yapısı ───────────────────────────────────────────────────────────────


@dataclass
class OODCandidateRecord:
    original_index: int       # Akıştaki sıralı sayaç (stream index)
    label: str
    ood_type: str             # 'far_ood' veya 'near_ood'
    sha256: str | None
    pil_image: Image.Image | None = None
    image_rel_path: str | None = None
    is_corrupt: bool = False


# ── Görsel Doğrulama ve Hash Fonksiyonları ─────────────────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden RGB PNG normalizasyonlu SHA-256 özeti üretir."""
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def _safe_load_pil(raw) -> Image.Image | None:
    """Farklı kaynak biçimlerindeki (dict, bytes, PIL) görseli RGB Pillow nesnesine çevirir."""
    if raw is None:
        return None

    try:
        if isinstance(raw, Image.Image):
            return raw.convert("RGB")

        if isinstance(raw, dict):
            img_bytes = raw.get("bytes")
            if img_bytes:
                with Image.open(io.BytesIO(img_bytes)) as opened:
                    return opened.convert("RGB")

            img_path = raw.get("path")
            if img_path and os.path.isfile(img_path):
                with Image.open(img_path) as opened:
                    return opened.convert("RGB")

        if isinstance(raw, bytes):
            with Image.open(io.BytesIO(raw)) as opened:
                return opened.convert("RGB")

        return None
    except Exception:
        return None


# ── 25 Sınıflı Modelin Temiz Hash'lerini Yükleme ──────────────────────────────


def load_known_25class_hashes() -> tuple[set[str], set[str]]:
    """
    clean_train_25.csv ve clean_eval_25.csv dosyalarındaki tüm SHA-256 hash'lerini yükler.
    Herhangi bir dosya bulunamazsa veya hash'ler geçersizse açıklayıcı hata verir.
    """
    for path, name in [(CLEAN_TRAIN_25_CSV, "clean_train_25"), (CLEAN_EVAL_25_CSV, "clean_eval_25")]:
        if not path.is_file():
            raise FileNotFoundError(
                f"❌ HATA: {name} dosyası bulunamadı: {path}\n"
                f"Lütfen önce 'ml/prepare_25class_dataset.py' dosyasını çalıştırarak "
                f"25 sınıflı temiz veri listelerini üretin."
            )

    def _read_hashes(csv_path: Path) -> set[str]:
        hashes = set()
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "sha256" not in reader.fieldnames:
                raise ValueError(f"❌ '{csv_path.name}' içinde 'sha256' sütunu bulunamadı!")
            for row in reader:
                sha = (row.get("sha256") or "").strip().lower()
                if sha:
                    hashes.add(sha)
        return hashes

    train_hashes = _read_hashes(CLEAN_TRAIN_25_CSV)
    eval_hashes = _read_hashes(CLEAN_EVAL_25_CSV)

    print(f"  ✓ 25 sınıflı eğitim hash'leri yüklendi   : {len(train_hashes):,} adet ({CLEAN_TRAIN_25_CSV.name})")
    print(f"  ✓ 25 sınıflı doğrulama hash'leri yüklendi: {len(eval_hashes):,} adet ({CLEAN_EVAL_25_CSV.name})")

    return train_hashes, eval_hashes


# ── Food-101 Adaylarını Streaming İle Toplama ─────────────────────────────────


def collect_food101_streaming_candidates(
    stream_dataset,
    target_categories: dict[str, str],
    max_per_class: int = DEFAULT_MAX_SAMPLES_PER_CLASS,
    max_stream_inspect: int = MAX_STREAM_INSPECT,
) -> tuple[list[OODCandidateRecord], dict[str, int], bool]:
    """
    Food-101 'train' bölümünü streaming=True modunda akış üzerinden okur.
    Tüm veri setini indirmeden yalnızca seçilen 10 kategoriden sınıf başına
    max_per_class kadar örnek toplar.

    max_stream_inspect sınırına ulaşılmasına rağmen bazı kategoriler tamamlanamazsa,
    akış güvenli biçimde durdurulur; veri setinin tamamının indirilmesine izin verilmez.
    """
    # Sınıf adı haritasını doğrula
    if not hasattr(stream_dataset, "features") or "label" not in stream_dataset.features:
        raise ValueError("❌ Food-101 veri setinde 'label' özelliği bulunamadı!")

    feat = stream_dataset.features["label"]
    if not hasattr(feat, "names") or not feat.names:
        raise ValueError("❌ Food-101 veri setinde sınıf adları (.names) bulunamadı!")

    food101_class_names = list(feat.names)
    food101_label_to_idx = {name: idx for idx, name in enumerate(food101_class_names)}

    # Hedef kategorilerin Food-101 içinde gerçekten var olduğunu doğrula
    target_indices: dict[int, str] = {}
    for cat_name in target_categories:
        if cat_name not in food101_label_to_idx:
            raise ValueError(
                f"❌ HATA: Seçilen OOD kategorisi '{cat_name}' Food-101 veri setinde mevcut değil!\n"
                f"Mevcut sınıflar: {food101_class_names[:10]} …"
            )
        target_indices[food101_label_to_idx[cat_name]] = cat_name

    print(f"\n  🔍 Food-101 'train' akışı taranıyor (streaming=True)...")
    print(f"     Hedef: 10 kategori x {max_per_class} örnek = {len(target_categories) * max_per_class} örnek.")
    print(f"     Maksimum akış inceleme limiti: {max_stream_inspect:,} örnek (veri setinin tamamı indirilmez).")

    collected_by_cat: dict[str, int] = defaultdict(int)
    candidates: list[OODCandidateRecord] = []
    total_needed = len(target_categories) * max_per_class
    all_targets_met = False

    stream_counter = 0

    for example in stream_dataset:
        current_idx = stream_counter
        stream_counter += 1

        raw_label = example.get("label")
        if raw_label not in target_indices:
            if stream_counter >= max_stream_inspect:
                break
            continue

        cat_name = target_indices[raw_label]
        if collected_by_cat[cat_name] >= max_per_class:
            if stream_counter >= max_stream_inspect:
                break
            continue

        ood_type = "far_ood" if cat_name in FAR_OOD_CATEGORIES else "near_ood"

        raw_img = example.get("image")
        pil_img = _safe_load_pil(raw_img)

        if pil_img is None:
            candidates.append(
                OODCandidateRecord(
                    original_index=current_idx,
                    label=cat_name,
                    ood_type=ood_type,
                    sha256=None,
                    pil_image=None,
                    is_corrupt=True,
                )
            )
            continue

        h_val = _image_hash(pil_img)
        candidates.append(
            OODCandidateRecord(
                original_index=current_idx,
                label=cat_name,
                ood_type=ood_type,
                sha256=h_val,
                pil_image=pil_img,
                is_corrupt=(h_val is None),
            )
        )
        collected_by_cat[cat_name] += 1

        if sum(collected_by_cat.values()) >= total_needed:
            all_targets_met = True
            print(f"      ✓ Hedeflenen {total_needed} adaya akış sırasında ulaşıldı.")
            break

        if stream_counter >= max_stream_inspect:
            break

    print(f"      İncelenen akış örneği: {stream_counter:,}/{max_stream_inspect:,}")
    print(f"      Toplanan aday OOD görsel sayısı: {len(candidates):,}")

    if not all_targets_met:
        missing_cats = [
            f"{c}: {collected_by_cat[c]}/{max_per_class}"
            for c in target_categories
            if collected_by_cat[c] < max_per_class
        ]
        print(f"\n  ⚠  AKIŞ SINIRLAMASI BİLGİLENDİRMESİ:")
        print(f"     {max_stream_inspect:,} örnek tarandıktan sonra tüm veri setinin indirilmesini")
        print(f"     önlemek için akış durdurulmuştur.")
        if missing_cats:
            print(f"     Hedef sayıya tam ulaşamayan kategoriler: {', '.join(missing_cats)}")
        print("     Mevcut toplanan dengeli örneklerle işleme devam edilmektedir.")

    return candidates, dict(collected_by_cat), all_targets_met


# ── OOD Temizleme ve Çakışma Ayıklama Mantığı ──────────────────────────────────


def clean_ood_candidates(
    candidates: list[OODCandidateRecord],
    train_25_hashes: set[str],
    eval_25_hashes: set[str],
) -> tuple[
    list[OODCandidateRecord],  # clean_ood
    list[OODCandidateRecord],  # corrupt_samples
    list[OODCandidateRecord],  # intra_ood_duplicates
    list[OODCandidateRecord],  # train_leak_conflicts
    list[OODCandidateRecord],  # eval_leak_conflicts
    list[OODCandidateRecord],  # label_conflicts
]:
    """
    OOD adaylarını sıkı güvenlik süzgecinden geçirir:
      1. Bozuk görseller elenir.
      2. 25 sınıflı eğitim seti (clean_train_25.csv) ile ortak SHA-256'lar elenir (leakage önleme).
      3. 25 sınıflı doğrulama seti (clean_eval_25.csv) ile ortak SHA-256'lar elenir.
      4. OOD kümesi içerisindeki mükerrer kopyalar elenir (yalnızca ilk kopya korunur).
      5. Aynı hash'e sahip farklı OOD etiketleri (çelişki) varsa elenir.
    """
    corrupt_samples: list[OODCandidateRecord] = []
    intra_ood_duplicates: list[OODCandidateRecord] = []
    train_leak_conflicts: list[OODCandidateRecord] = []
    eval_leak_conflicts: list[OODCandidateRecord] = []
    label_conflicts: list[OODCandidateRecord] = []
    clean_ood: list[OODCandidateRecord] = []

    # 1. Bozuk görselleri ayır
    valid_candidates = []
    for c in candidates:
        if c.is_corrupt or not c.sha256:
            corrupt_samples.append(c)
        else:
            valid_candidates.append(c)

    # 2. Hash bazlı etiket çelişkilerini tespit et
    hash_to_records: dict[str, list[OODCandidateRecord]] = defaultdict(list)
    for c in valid_candidates:
        hash_to_records[c.sha256].append(c)

    conflicting_hashes = set()
    for h, recs in hash_to_records.items():
        distinct_labels = {r.label for r in recs}
        if len(distinct_labels) > 1:
            conflicting_hashes.add(h)
            label_conflicts.extend(recs)

    # 3. Temizleme döngüsü
    seen_ood_hashes = set()

    for c in valid_candidates:
        if c.sha256 in conflicting_hashes:
            continue

        # 25 sınıflı model eğitim seti çakışması (veri sızıntısı önleme)
        if c.sha256 in train_25_hashes:
            train_leak_conflicts.append(c)
            continue

        # 25 sınıflı model doğrulama seti çakışması
        if c.sha256 in eval_25_hashes:
            eval_leak_conflicts.append(c)
            continue

        # OOD içi mükerrer kontrolü
        if c.sha256 in seen_ood_hashes:
            intra_ood_duplicates.append(c)
            continue

        seen_ood_hashes.add(c.sha256)
        clean_ood.append(c)

    return (
        clean_ood,
        corrupt_samples,
        intra_ood_duplicates,
        train_leak_conflicts,
        eval_leak_conflicts,
        label_conflicts,
    )


# ── CSV ve JSON Rapor Kaydetme (Görselleri Yerel Diske Kaydetme) ───────────────


def save_clean_ood_csv(
    filepath: Path,
    records: list[OODCandidateRecord],
    images_dir: Path,
) -> tuple[list[OODCandidateRecord], list[tuple[OODCandidateRecord, str]]]:
    """
    Temizlenmiş OOD örneklerini kayıpsız RGB PNG olarak 'images_dir' altına kaydeder:
      original_index, label, sha256, ood_type, image_path (.png)

    Kayıpsız Bütünlük ve Çift Yönlü SHA-256 Doğrulaması:
      1) JPEG kayıplı sıkıştırmasının pikselleri bozarak hash uyuşmazlığı yaratması
         engellenir; görsel kayıpsız RGB PNG formatında diske yazılır (.png).
      2) Diskteki PNG dosyası Pillow ile yeniden açılır ve pikselleri doğrulanır.
      3) Diskteki dosyadan _image_hash() ile hesaplanan SHA-256 ile orijinal
         hafızadaki r.sha256 karşılaştırılır.
      4) Eşleşmeyen veya diske kaydedilemeyen dosyalar CSV listesine DAHİL EDİLMEZ.
      5) Yalnızca hash doğrulaması tam başarılı olan kayıtlar CSV'ye yazılır:
         original_index, label, sha256, ood_type, image_path
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    verified_records: list[OODCandidateRecord] = []
    failed_records: list[tuple[OODCandidateRecord, str]] = []

    for r in records:
        if r.pil_image is None or not r.sha256:
            failed_records.append((r, "Görsel nesnesi veya SHA-256 hash'i eksik."))
            continue

        img_filename = f"{r.label}_{r.original_index}_{r.sha256[:12]}.png"
        img_dest = images_dir / img_filename
        rel_path = f"ood_images_25/{img_filename}"

        # 1. Kayıpsız RGB PNG olarak diske kaydet
        try:
            rgb_img = r.pil_image.convert("RGB")
            rgb_img.save(img_dest, format="PNG")
        except Exception as exc:
            failed_records.append((r, f"Diske PNG yazma hatası: {exc}"))
            continue

        # 2. Diskteki dosyayı yeniden aç ve SHA-256 hash'ini yeniden hesapla
        try:
            with Image.open(img_dest) as re_opened:
                disk_sha = _image_hash(re_opened)
        except Exception as exc:
            failed_records.append((r, f"Kaydedilen PNG açılamadı: {exc}"))
            if img_dest.is_file():
                try:
                    img_dest.unlink()
                except OSError:
                    pass
            continue

        # 3. Diskteki hash ile orijinal hash'in birebir eşleştiğini doğrula
        if disk_sha != r.sha256:
            failed_records.append(
                (r, f"Kayıp/Hash uyuşmazlığı! Beklenen: {r.sha256}, Diskteki: {disk_sha}")
            )
            if img_dest.is_file():
                try:
                    img_dest.unlink()
                except OSError:
                    pass
            continue

        # 4. Doğrulama başarılı: CSV listesine ekle
        r.image_rel_path = rel_path
        verified_records.append(r)

    # 5. Yalnızca doğrulanmış kayıtları CSV dosyasına yaz
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_index", "label", "sha256", "ood_type", "image_path"])
        for r in verified_records:
            writer.writerow([r.original_index, r.label, r.sha256, r.ood_type, r.image_rel_path])

    if failed_records:
        print(f"\n  ⚠  PNG DOĞRULAMA HATASI: {len(failed_records)} görsel diske kaydedilemedi veya hash uyuşmazlığı nedeniyle elendi!")
        for fr, reason in failed_records[:5]:
            print(f"     • [{fr.original_index}] {fr.label}: {reason}")
        if len(failed_records) > 5:
            print(f"     … ve {len(failed_records) - 5} görsel daha.")

    print(f"  ✓ Kayıpsız RGB PNG doğrulama başarılı: {len(verified_records):,} dosya diske yazıldı ve hash'leri teyit edildi.")
    print(f"  ✓ Temiz OOD CSV kaydedildi: {filepath} ({len(verified_records):,} satır, tümü .png uzantılı)")

    return verified_records, failed_records


def save_ood_report_json(
    clean_ood: list[OODCandidateRecord],
    corrupt_samples: list[OODCandidateRecord],
    intra_ood_duplicates: list[OODCandidateRecord],
    train_leak_conflicts: list[OODCandidateRecord],
    eval_leak_conflicts: list[OODCandidateRecord],
    label_conflicts: list[OODCandidateRecord],
    png_save_failures: list[tuple[OODCandidateRecord, str]],
    all_targets_met: bool,
    output_path: Path,
) -> None:
    """OOD hazırlama sonuçlarını, lisans bilgisini ve sınıf gerekçelerini JSON olarak kaydeder."""
    per_class_counts: dict[str, int] = defaultdict(int)
    per_type_counts: dict[str, int] = defaultdict(int)

    for r in clean_ood:
        per_class_counts[r.label] += 1
        per_type_counts[r.ood_type] += 1

    report = {
        "dataset_name": "NutriAI 25 Sınıflı Model OOD Değerlendirme Veri Seti",
        "source_dataset": SOURCE_DATASET_NAME,
        "source_split": SOURCE_SPLIT,
        "source_license": OFFICIAL_DATASET_LICENSE,
        "streaming_used": True,
        "max_stream_inspect_limit": MAX_STREAM_INSPECT,
        "all_class_targets_met": all_targets_met,
        "target_model": "NutriAI MobileNetV3-Small (25 sınıflı TurkishFoods-25 modeli)",
        "known_classes_count": len(KNOWN_25_CLASSES),
        "summary": {
            "total_clean_ood": len(clean_ood),
            "far_ood_count": per_type_counts["far_ood"],
            "near_ood_count": per_type_counts["near_ood"],
            "total_corrupt": len(corrupt_samples),
            "total_intra_ood_duplicates": len(intra_ood_duplicates),
            "total_train_25_conflicts": len(train_leak_conflicts),
            "total_eval_25_conflicts": len(eval_leak_conflicts),
            "total_label_conflicts": len(label_conflicts),
            "total_png_verification_failures": len(png_save_failures),
        },
        "selected_ood_classes": {
            "far_ood": FAR_OOD_CATEGORIES,
            "near_ood": NEAR_OOD_CATEGORIES,
        },
        "excluded_conflicting_classes": EXCLUDED_FOOD101_CLASSES,
        "per_class_counts": dict(sorted(per_class_counts.items())),
        "access_mechanism": {
            "storage_folder": "ml/data/ood_images_25",
            "image_format": "RGB PNG (Lossless, bit-exact)",
            "image_extension": ".png",
            "sha256_roundtrip_verified": True,
            "csv_structure": "original_index,label,sha256,ood_type,image_path",
            "offline_evaluation_ready": True,
            "streaming_index_decoupled": True,
        },
        "security_verifications": {
            "zero_leakage_with_train_25": len(train_leak_conflicts) == 0,
            "zero_leakage_with_eval_25": len(eval_leak_conflicts) == 0,
            "direct_overlap_classes_excluded": "baklava" not in per_class_counts,
            "roundtrip_sha256_verified": True,
            "validation_split_untouched": True,
            "test_split_untouched": True,
        },
        "next_step_evaluation_note": (
            "Bu OOD kümesi, clean_eval_25.csv (1.145 ID örneği) ile birlikte "
            "Maximum Softmax Probability (MSP), Softmax Entropy ve Energy Score yöntemleri "
            "üzerinden AUROC ve FPR95 metrikleriyle karşılaştırmalı olarak değerlendirilecektir. "
            "Henüz sabit bir karar eşiği belirlenmemiştir."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  📄 Detaylı JSON raporu kaydedildi: {output_path}")


# ── Konsol Özet Tablosu ────────────────────────────────────────────────────────


def print_summary_report(
    clean_ood: list[OODCandidateRecord],
    corrupt_samples: list[OODCandidateRecord],
    intra_ood_duplicates: list[OODCandidateRecord],
    train_leak_conflicts: list[OODCandidateRecord],
    eval_leak_conflicts: list[OODCandidateRecord],
    label_conflicts: list[OODCandidateRecord],
    png_save_failures: list[tuple[OODCandidateRecord, str]] | None = None,
) -> None:
    """Sonuçları konsola temiz bir tablo formatında sunar."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Model OOD Veri Seti Hazırlama Raporu")
    print(DOUBLE_LINE)

    per_class: dict[str, int] = defaultdict(int)
    for r in clean_ood:
        per_class[r.label] += 1

    # 1. Kategori Dağılım Tablosu
    print(f"\n{LINE}")
    print("  1) Temiz OOD Örnek Dağılımı")
    print(LINE)
    print(f"    {'#':<3} {'Kategori Adı':<22} {'OOD Türü':<10} {'Örnek Sayısı':>12}")
    print(f"    {'-'*3} {'-'*22} {'-'*10} {'-'*12}")

    for idx, (cat_name, count) in enumerate(sorted(per_class.items()), start=1):
        ood_type = "Uzak-OOD" if cat_name in FAR_OOD_CATEGORIES else "Yakın-OOD"
        print(f"    {idx:<3} {cat_name:<22} {ood_type:<10} {count:>12,}")

    print(f"    {'-'*3} {'-'*22} {'-'*10} {'-'*12}")
    far_count = sum(c for k, c in per_class.items() if k in FAR_OOD_CATEGORIES)
    near_count = sum(c for k, c in per_class.items() if k in NEAR_OOD_CATEGORIES)
    print(f"    TOPLAM TEMİZ OOD ÖRNEĞİ           : {len(clean_ood):,}")
    print(f"      • Uzak-OOD (Far-OOD)            : {far_count:,}")
    print(f"      • Yakın-OOD (Near-OOD)          : {near_count:,}")

    # 2. Eleme Detayları
    print(f"\n{LINE}")
    print("  2) Güvenlik ve Ayıklama Detayları")
    print(LINE)
    print(f"    • Bozuk / okunamayan görsel sayısı      : {len(corrupt_samples):>5,}")
    print(f"    • OOD içi mükerrer kopya sayısı         : {len(intra_ood_duplicates):>5,}")
    print(f"    • 25 Sınıflı train ile çakışan (leak)   : {len(train_leak_conflicts):>5,}")
    print(f"    • 25 Sınıflı eval ile çakışan (leak)    : {len(eval_leak_conflicts):>5,}")
    print(f"    • Etiket çelişkisi olan kayıt sayısı    : {len(label_conflicts):>5,}")

    png_fails = png_save_failures if png_save_failures is not None else []
    total_excluded = (
        len(corrupt_samples) + len(intra_ood_duplicates)
        + len(train_leak_conflicts) + len(eval_leak_conflicts)
        + len(label_conflicts) + len(png_fails)
    )
    print(f"    • PNG kayıt/hash doğrulama hatası (elenen): {len(png_fails):>5,}")
    print(f"    {'─' * 50}")
    print(f"    • TOPLAM elenen aday sayısı             : {total_excluded:>5,}")

    # 3. Lisans ve Metodolojik Bilgilendirme
    print(f"\n{LINE}")
    print("  3) Lisans ve Metodolojik Bilgilendirme")
    print(LINE)
    print("  📜 RESMİ LİSANS UYARISI:")
    print("     Food-101 fotoğraflarının tamamının genel Creative Commons lisanslı olduğu")
    print("     varsayılamaz. Veri seti resmi olarak yalnızca akademik araştırma/eğitim")
    print("     içindir; ticari kullanım Flickr hak sahiplerinden izin gerektirebilir.")
    print()
    print("  📢 GÜVENİLİR VE KAYIPSIZ ERİŞİM YÖNTEMİ:")
    print("     JPEG kayıplı sıkıştırmasının SHA-256 hash'lerini bozması engellenmiştir.")
    print("     Tüm temiz OOD görselleri kayıpsız RGB PNG (.png) olarak 'ml/data/ood_images_25/'")
    print("     altına kaydedilmiş ve diske yazılan dosyaların SHA-256 değerleri birebir teyit edilmiştir.")
    print("     Sonraki OOD değerlendirmesi 'image_path' sütunundan doğrudan yerel Pillow")
    print("     ile çalışacak; ağ bağlantısı veya streaming gerekmeyecektir.")
    print(f"{DOUBLE_LINE}\n")


# ── Ana Fonksiyon ─────────────────────────────────────────────────────────────


def main() -> None:
    start_time = time.time()

    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Model İçin OOD Veri Seti Hazırlığı")
    print(DOUBLE_LINE)
    print(f"  Kaynak Veri Seti : {SOURCE_DATASET_NAME} (Food-101)")
    print(f"  Kullanılan Bölüm : {SOURCE_SPLIT} (Yalnızca train; validation/test ASLA açılmaz)")
    print(f"  Veri Erişim Modu : streaming=True (Tüm veri seti indirilmez)")
    print(f"  Hedef Kategoriler: {len(ALL_SELECTED_OOD_CATEGORIES)} (7 Uzak-OOD + 3 Yakın-OOD)")
    print(f"  Sınıf Başı Limit : {DEFAULT_MAX_SAMPLES_PER_CLASS} görsel (dengeli alt küme)")

    # 1. 25 Sınıflı Modelin Hash'lerini Yükle
    print(f"\n{LINE}")
    print("  1) 25 Sınıflı Temiz Veri Listelerinin Yüklenmesi (Leakage Önleme)")
    print(LINE)
    train_25_hashes, eval_25_hashes = load_known_25class_hashes()

    # 2. Food-101 Train Bölümünü Streaming Modunda Yükle (test/validation HARİÇ)
    print(f"\n{LINE}")
    print("  2) Food-101 'train' Akışının Bağlanması (streaming=True)")
    print(LINE)
    try:
        stream_dataset = load_dataset(
            SOURCE_DATASET_NAME,
            split=SOURCE_SPLIT,
            streaming=True,
        )
        print(f"  ✓ {SOURCE_DATASET_NAME} / {SOURCE_SPLIT} akışı başarıyla bağlandı (streaming=True).")
    except Exception as exc:
        print(f"\n❌ Food-101 akışı bağlanamadı: {exc}")
        print("   İnternet bağlantınızı kontrol edin.")
        sys.exit(1)

    # 3. Adayları Akış Üzerinden Topla
    candidates, collected_by_cat, all_targets_met = collect_food101_streaming_candidates(
        stream_dataset=stream_dataset,
        target_categories=ALL_SELECTED_OOD_CATEGORIES,
        max_per_class=DEFAULT_MAX_SAMPLES_PER_CLASS,
        max_stream_inspect=MAX_STREAM_INSPECT,
    )

    # 4. Temizle ve Güvenlik Süzgecinden Geçir
    print(f"\n{LINE}")
    print("  3) SHA-256 Doğrulama, Sızıntı Denetimi ve Tekilleştirme")
    print(LINE)
    (
        clean_ood,
        corrupt_samples,
        intra_ood_duplicates,
        train_leak_conflicts,
        eval_leak_conflicts,
        label_conflicts,
    ) = clean_ood_candidates(
        candidates=candidates,
        train_25_hashes=train_25_hashes,
        eval_25_hashes=eval_25_hashes,
    )

    # 5. Dosyaları ve Görselleri Kaydet (Kayıpsız RGB PNG ve Çift Yönlü SHA-256 Doğrulaması)
    print(f"\n{LINE}")
    print("  4) Kayıpsız RGB PNG Kaydı ve SHA-256 Çift Yönlü Doğrulaması")
    print(LINE)
    verified_ood, png_save_failures = save_clean_ood_csv(
        filepath=OOD_EVAL_25_CSV,
        records=clean_ood,
        images_dir=OOD_IMAGES_DIR,
    )
    save_ood_report_json(
        clean_ood=verified_ood,
        corrupt_samples=corrupt_samples,
        intra_ood_duplicates=intra_ood_duplicates,
        train_leak_conflicts=train_leak_conflicts,
        eval_leak_conflicts=eval_leak_conflicts,
        label_conflicts=label_conflicts,
        png_save_failures=png_save_failures,
        all_targets_met=all_targets_met,
        output_path=REPORT_JSON_PATH,
    )

    # 6. Özet Raporu Sun
    print_summary_report(
        clean_ood=verified_ood,
        corrupt_samples=corrupt_samples,
        intra_ood_duplicates=intra_ood_duplicates,
        train_leak_conflicts=train_leak_conflicts,
        eval_leak_conflicts=eval_leak_conflicts,
        label_conflicts=label_conflicts,
        png_save_failures=png_save_failures,
    )

    # Açık bellek temizliği
    for c in candidates:
        if c.pil_image is not None and hasattr(c.pil_image, "close") and callable(c.pil_image.close):
            c.pil_image.close()

    elapsed = time.time() - start_time
    print(f"  Tamamlanma süresi: {elapsed:.1f} saniye.\n")


if __name__ == "__main__":
    main()
