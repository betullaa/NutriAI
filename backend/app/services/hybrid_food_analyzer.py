"""
NutriAI — Hibrit Yemek Tanıma Karar Motoru (Yaklaşım C)
=======================================================
Bu modül, yerel Ollama görsel-dil modeli (qwen2.5vl:7b) ile yerel 25 sınıflı
MobileNetV3-Small modelinin çıktılarını deterministik kurallarla uzlaştırır.

Tasarım İlkeleri:
1. Katman Ayrımı:
   - `normalize_food_label` ve `match_ollama_to_25_classes`: Saf (pure) metin
     normalizasyonu ve sınıf eşleştirme fonksiyonlarıdır.
   - `reconcile_predictions`: Ağ, GPU, model veya dosya sistemine dokunmayan
     saf (pure) karar fonksiyonudur.
   - `analyze_food_hybrid`: Sıralı model çağrılarını ve besin servisi
     entegrasyonunu yönetir.
2. Sıralı Model Çağrısı (İstek İçi):
   - Hibrit modda geçerli görsel başına en fazla 1 Ollama isteği yapılır.
   - Ollama `not_food`, `uncertain` veya `error` döndürürse MobileNet hiç
     çalıştırılmaz.
   - Not: Tekil istek içindeki sıralı çalışma, birden fazla kullanıcının
     eşzamanlı isteklerinden ayrı bir konudur; tek başına tüm GPU bellek
     sınırlarını ortadan kaldırdığı iddia edilmez.
3. S4 ve S5 Politika Ayrımı:
   - S4 (Başlangıçta MobileNet yok — `classifier is None`): Uygulama başlarken
     checkpoint yüklenemediyse sistem tasarım gereği tekil Ollama fallback
     modunda çalışır (`source="ollama"`).
   - S5 (Çalışma zamanı MobileNet hatası): `classifier` yüklü ve hibrit doğrulama
     beklenirken çıkarım sırasında istisna veya bozuk model çıktısı oluşursa,
     hatayı sessizce gizlememek için `status="error"`, `source=None` döner.
4. Karar Politikaları:
   - `raw_90`: Dondurulmuş 4D.1 eşikleri ve 4C.2-v1 etiket kuralları.
   - `legacy`: S6–S9b davranışı ve isteğe bağlı OOD enerji eşiği.
"""

from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field, replace
from enum import Enum
import logging
import math
import re
from typing import Any, Literal, Optional
import unicodedata

from starlette.concurrency import run_in_threadpool

from app.models.schemas import FoodAnalysisResponse, TopPrediction
from app.services.food_classifier import (
    DISPLAY_NAMES,
    EXPECTED_25_CLASSES,
    FoodClassifierError,
)
from app.services.food_recognition import MAX_FOOD_NAME_LENGTH, _INVALID_NAMES, recognize_food
from app.services.nutrition import get_nutrition_info
from app.services import raw90_rules

logger = logging.getLogger(__name__)
diagnostics_logger = logging.getLogger("uvicorn.error.nutriai")

VALID_ANALYSIS_MODES = frozenset({"hybrid", "mobilenet_only", "ollama_only"})
EXPECTED_25_SET = frozenset(EXPECTED_25_CLASSES)
EXPECTED_TOP_K = min(3, len(EXPECTED_25_CLASSES))

# FoodClassifierService.predict() 4 ondalık basamağa yuvarlama (round(..., 4))
# kullandığından kayan nokta temsili ve yuvarlama farkları için güvenli toleranslar:
_TOP1_CONFIDENCE_TOLERANCE = 1e-4
_SCORE_ORDER_TOLERANCE = 1e-6

# Türkçe karakter dönüşüm tablosu (NFC sonrası uygulanır)
_TURKISH_CHAR_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ş": "s",
        "ş": "s",
        "Ğ": "g",
        "ğ": "g",
        "Ü": "u",
        "ü": "u",
        "Ö": "o",
        "ö": "o",
        "Ç": "c",
        "ç": "c",
        "Â": "a",
        "â": "a",
        "Î": "i",
        "î": "i",
        "Û": "u",
        "û": "u",
        "_": " ",
        "-": " ",
    }
)

# Çoklu yemek veya liste belirten ayraçlar: tek bir sınıf eşleşmesi sayılamaz
_MULTI_ITEM_SEPARATORS = (",", "/", ";", "+", "&", "|")

# Belirsizlik veya çoklu yemek bağlaçları (tam kelime olarak kontrol edilir)
_UNCERTAIN_OR_MULTI_TOKENS = frozenset(
    {
        "veya",
        "olabilir",
        "muhtemelen",
        "belki",
        "sanirim",
        "gibidir",
        "gibi",
        "benzeri",
        "karisik",
    }
)

# 25 sınıfın kanonik adları ve yalnızca doğrudan yazım/çekim varyantları.
# Doğrulanmamış bölgesel alt türler bilerek eklenmemiştir.
RAW_CLASS_ALIASES: dict[str, tuple[str, ...]] = {
    "asure": ("asure", "aşure", "asure tatlisi", "aşure tatlısı"),
    "baklava": ("baklava",),
    "biber_dolmasi": (
        "biber_dolmasi",
        "biber dolması",
        "biber dolma",
        "dolma biber",
    ),
    "borek": ("borek", "börek"),
    "cig_kofte": ("cig_kofte", "çiğ köfte", "cigkofte", "çiğköfte"),
    "enginar": ("enginar", "enginar yemeği", "zeytinyağlı enginar"),
    "et_sote": ("et_sote", "et sote", "etsote", "et sotesi"),
    "gozleme": ("gozleme", "gözleme"),
    "hamsi": ("hamsi", "hamsi tava", "hamsi balığı"),
    "hunkar_begendi": (
        "hunkar_begendi",
        "hünkar beğendi",
        "hünkâr beğendi",
        "hunkarbegendi",
    ),
    "icli_kofte": ("icli_kofte", "içli köfte", "iclikofte", "içliköfte"),
    "ispanak": ("ispanak", "ıspanak", "ıspanak yemeği"),
    "izmir_kofte": ("izmir_kofte", "izmir köfte", "izmir köftesi"),
    "karniyarik": ("karniyarik", "karnıyarık"),
    "kebap": ("kebap", "kebab"),
    "kisir": ("kisir", "kısır"),
    "kuru_fasulye": ("kuru_fasulye", "kuru fasulye", "kurufasulye"),
    "lahmacun": ("lahmacun",),
    "lokum": ("lokum", "türk lokumu"),
    "manti": ("manti", "mantı"),
    "mucver": ("mucver", "mücver", "kabak mücveri", "kabak mücver"),
    "pirinc_pilavi": ("pirinc_pilavi", "pirinç pilavı"),
    "simit": ("simit", "türk simidi"),
    "taze_fasulye": (
        "taze_fasulye",
        "taze fasulye",
        "yeşil fasulye",
        "zeytinyağlı taze fasulye",
    ),
    "yaprak_sarma": (
        "yaprak_sarma",
        "yaprak sarma",
        "yaprak sarması",
        "zeytinyağlı yaprak sarma",
        "zeytinyağlı yaprak sarması",
        "asma yaprağı sarması",
    ),
}

# Birden fazla sınıfı veya sınıf dışı yemekleri kapsayan genel/belirsiz adlar.
# Örneğin 'dolma' hem biber_dolmasi hem yaprak_sarma hem kabak/patlıcan dolması
# olabileceğinden kesin sınıf eşleşmesi kabul edilmez.
RAW_AMBIGUOUS_GENERIC_TERMS: tuple[str, ...] = (
    "dolma",
    "dolması",
    "zeytinyağlı dolma",
    "etli dolma",
    "sarma",
    "sarması",
    "zeytinyağlı sarma",
    "etli sarma",
    "köfte",
    "fasulye",
    "pilav",
    "balık",
    "et",
    "et yemeği",
    "sebze",
    "sebze yemeği",
    "zeytinyağlı",
    "zeytinyağlı yemek",
    "sote",
    "kızartma",
    "hamur işi",
    "tatlı",
    "şerbetli tatlı",
    "sütlü tatlı",
    "salata",
    "çorba",
    "meze",
    "kahvaltı",
    "kahvaltılık",
    "yemek",
    "yiyecek",
    "içecek",
    "tabak",
    "porsiyon",
)


def normalize_food_label(raw_label: str) -> str:
    """
    Yemek adını deterministik biçimde kanonik ASCII küçük harf biçimine dönüştürür.

    - Unicode bileşik karakterleri (NFD/NFC) normalize eder.
    - Türkçe büyük/küçük harfleri ('İ', 'I', 'ı', 'ş', 'ğ', 'ü', 'ö', 'ç', 'â')
      veri kaybı veya birleşik nokta ('i\\u0307') üretmeden dönüştürür.
    - Alt çizgi ve tireleri boşluğa çevirir; fazla boşlukları sadeleştirir.
    """
    if not isinstance(raw_label, str):
        return ""

    composed = unicodedata.normalize("NFC", raw_label.strip())
    # Kenar tırnaklarını temizle
    composed = composed.strip("\"'`“”‘’.")
    translated = composed.translate(_TURKISH_CHAR_MAP).lower()
    # Olası ayrık birleşik işaretleri (Mn: Nonspacing_Mark, örn. \u0307) temizle
    decomposed = unicodedata.normalize("NFD", translated)
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return " ".join(without_marks.split())


def _build_verified_alias_tables() -> tuple[dict[str, str], frozenset[str]]:
    """
    25 sınıfın tam kapsamasını ve sıfır çakışma kuralını doğrulayarak
    arama tablolarını oluşturur.
    """
    if set(RAW_CLASS_ALIASES.keys()) != EXPECTED_25_SET:
        missing = EXPECTED_25_SET - set(RAW_CLASS_ALIASES.keys())
        extra = set(RAW_CLASS_ALIASES.keys()) - EXPECTED_25_SET
        raise ValueError(
            f"RAW_CLASS_ALIASES 25 sınıfla tam örtüşmüyor! Eksik: {missing}, Fazla: {extra}"
        )

    ambiguous_set = frozenset(
        normalize_food_label(term)
        for term in RAW_AMBIGUOUS_GENERIC_TERMS
        if normalize_food_label(term)
    )

    alias_to_class: dict[str, str] = {}
    for class_code in EXPECTED_25_CLASSES:
        candidates = list(RAW_CLASS_ALIASES[class_code])
        # Kanonik sınıf kodu ve DISPLAY_NAMES karşılığı her zaman dahil edilir
        candidates.append(class_code)
        if class_code in DISPLAY_NAMES:
            candidates.append(DISPLAY_NAMES[class_code])

        for raw_alias in candidates:
            norm = normalize_food_label(raw_alias)
            if not norm:
                raise ValueError(f"Boş alias tanımı: {class_code}")
            if norm in ambiguous_set:
                raise ValueError(
                    f"Genel/belirsiz ifade ('{norm}') '{class_code}' sınıfına alias olamaz!"
                )
            existing_owner = alias_to_class.get(norm)
            if existing_owner is not None and existing_owner != class_code:
                raise ValueError(
                    f"Çakışmalı alias tespit edildi: '{norm}' hem '{existing_owner}' "
                    f"hem '{class_code}' sınıfına atanmış!"
                )
            alias_to_class[norm] = class_code

    return alias_to_class, ambiguous_set


ALIAS_TO_25_CLASS, AMBIGUOUS_GENERIC_SET = _build_verified_alias_tables()


class LabelMatchKind(str, Enum):
    """Ollama yemek adının 25 sınıflı MobileNet tahminiyle ilişki türü."""

    EXACT_SAME_CLASS = "exact_same_class"
    EXACT_DIFFERENT_CLASS = "exact_different_class"
    AMBIGUOUS_OR_GENERIC = "ambiguous_or_generic"
    UNLISTED_FOOD_LABEL = "unlisted_food_label"


@dataclass(frozen=True)
class LabelMatchResult:
    """İsim eşleştirme çıktısı."""

    kind: LabelMatchKind
    normalized_label: str
    matched_class: Optional[str] = None


def match_ollama_to_25_classes(
    ollama_food_name: str,
    mobilenet_predicted_class: str,
) -> LabelMatchResult:
    """
    Ollama'nın döndürdüğü Türkçe yemek adını normalize eder ve MobileNet'in
    top-1 sınıfıyla deterministik tam ifade eşleştirmesi yapar.

    Alt dizge (substring) veya bulanık benzerlik kullanılmaz.
    Sözlükte bulunmayan adlar 'UNLISTED_FOOD_LABEL' olarak işaretlenir; bunun
    gerçek/doğrulanmış bir yemek adı olduğu varsayılmaz.
    """
    if not isinstance(ollama_food_name, str) or not ollama_food_name.strip():
        return LabelMatchResult(
            kind=LabelMatchKind.AMBIGUOUS_OR_GENERIC,
            normalized_label="",
        )

    # Çoklu yemek ayraçları içeren yanıtlar tek bir sınıfla eşleştirilmez
    if any(sep in ollama_food_name for sep in _MULTI_ITEM_SEPARATORS):
        return LabelMatchResult(
            kind=LabelMatchKind.AMBIGUOUS_OR_GENERIC,
            normalized_label=normalize_food_label(ollama_food_name),
        )

    norm = normalize_food_label(ollama_food_name)
    if not norm:
        return LabelMatchResult(
            kind=LabelMatchKind.AMBIGUOUS_OR_GENERIC,
            normalized_label="",
        )

    tokens = norm.split()
    if any(tok in _UNCERTAIN_OR_MULTI_TOKENS for tok in tokens):
        return LabelMatchResult(
            kind=LabelMatchKind.AMBIGUOUS_OR_GENERIC,
            normalized_label=norm,
        )
    if "ya da" in norm or " ve " in f" {norm} ":
        return LabelMatchResult(
            kind=LabelMatchKind.AMBIGUOUS_OR_GENERIC,
            normalized_label=norm,
        )

    if norm in AMBIGUOUS_GENERIC_SET:
        return LabelMatchResult(
            kind=LabelMatchKind.AMBIGUOUS_OR_GENERIC,
            normalized_label=norm,
        )

    matched_class = ALIAS_TO_25_CLASS.get(norm)
    if matched_class is not None:
        if matched_class == mobilenet_predicted_class:
            return LabelMatchResult(
                kind=LabelMatchKind.EXACT_SAME_CLASS,
                normalized_label=norm,
                matched_class=matched_class,
            )
        return LabelMatchResult(
            kind=LabelMatchKind.EXACT_DIFFERENT_CLASS,
            normalized_label=norm,
            matched_class=matched_class,
        )

    return LabelMatchResult(
        kind=LabelMatchKind.UNLISTED_FOOD_LABEL,
        normalized_label=norm,
    )


@dataclass(frozen=True)
class HybridCalibrationConfig:
    """
    Hibrit politika seçimi ve eski politika için isteğe bağlı enerji eşiği.

    ood_energy_threshold varsayılan olarak None'dır. Tanımlandığında sonlu bir
    reel sayı olmalıdır (negatif LogSumExp değerleri matematiksel olarak geçerlidir).
    """

    ood_energy_threshold: Optional[float] = None
    policy: raw90_rules.HybridPolicy = "legacy"

    def __post_init__(self) -> None:
        if self.policy not in ("raw_90", "legacy"):
            raise ValueError("Geçersiz hibrit karar politikası.")
        if self.policy == "raw_90" and self.ood_energy_threshold is not None:
            raise ValueError("raw_90 sabit eşik kullanır; özel enerji eşiği legacy politikası içindir.")
        val = self.ood_energy_threshold
        if val is None:
            return
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(
                "ood_energy_threshold sonlu bir sayı veya None olmalıdır."
            )
        object.__setattr__(self, "ood_energy_threshold", float(val))


@dataclass(frozen=True)
class ValidatedMobileNetOutput:
    """Doğrulanmış MobileNet çıkarım verisi."""

    predicted_class: str
    display_name: str
    confidence: float
    energy_score: float
    top3_predictions: list[TopPrediction] = field(default_factory=list)


class InvalidModelOutputError(Exception):
    """Model çıktısı beklenen sözleşmeye uymadığında fırlatılır."""


def _matches_canonical_display_name(raw_display: Any, canonical_display: str) -> bool:
    """Görünen adın DISPLAY_NAMES içindeki kanonik Türkçe adla birebir uyumunu denetler."""
    if not isinstance(raw_display, str):
        return False
    stripped = raw_display.strip()
    if not stripped:
        return False
    return unicodedata.normalize("NFC", stripped) == unicodedata.normalize(
        "NFC", canonical_display
    )


def validate_mobilenet_output(raw: Any) -> ValidatedMobileNetOutput:
    """
    MobileNet servis çıktısının alanlarını, sınıf ve görünen ad tutarlılığını,
    top-3 sıralama sözleşmesini ve sayısal sınırlarını savunmacı biçimde doğrular.
    """
    if not isinstance(raw, dict):
        raise InvalidModelOutputError("MobileNet çıktısı sözlük biçiminde değil.")

    pred_class = raw.get("predicted_class")
    if not isinstance(pred_class, str) or pred_class not in EXPECTED_25_SET:
        raise InvalidModelOutputError("Geçersiz MobileNet predicted_class değeri.")

    canonical_display = DISPLAY_NAMES[pred_class]
    raw_display = raw.get("display_name")
    if not _matches_canonical_display_name(raw_display, canonical_display):
        raise InvalidModelOutputError(
            "MobileNet display_name değeri predicted_class ile tutarsız veya geçersiz."
        )

    raw_conf = raw.get("confidence")
    if (
        isinstance(raw_conf, bool)
        or not isinstance(raw_conf, (int, float))
        or not math.isfinite(raw_conf)
        or raw_conf <= 0.0
        or raw_conf > 1.0
    ):
        raise InvalidModelOutputError("Geçersiz MobileNet confidence değeri.")
    main_conf = float(raw_conf)

    raw_energy = raw.get("energy_score")
    if (
        isinstance(raw_energy, bool)
        or not isinstance(raw_energy, (int, float))
        or not math.isfinite(raw_energy)
    ):
        raise InvalidModelOutputError("Geçersiz veya sonlu olmayan energy_score değeri.")

    raw_top3 = raw.get("top3_predictions")
    if not isinstance(raw_top3, list) or len(raw_top3) != EXPECTED_TOP_K:
        raise InvalidModelOutputError(
            f"MobileNet top3_predictions listesi tam {EXPECTED_TOP_K} öğe içermelidir."
        )

    validated_top3: list[TopPrediction] = []
    seen_classes: set[str] = set()
    prev_conf: float | None = None

    for expected_rank, item in enumerate(raw_top3, start=1):
        if not isinstance(item, dict):
            raise InvalidModelOutputError("top3_predictions öğesi sözlük değil.")
        rank = item.get("rank")
        c_name = item.get("class_name")
        d_name = item.get("display_name")
        c_conf = item.get("confidence")

        if isinstance(rank, bool) or not isinstance(rank, int) or rank != expected_rank:
            raise InvalidModelOutputError(
                f"Geçersiz top3 rank sırası: beklenen {expected_rank}, alınan {rank!r}."
            )
        if not isinstance(c_name, str) or c_name not in EXPECTED_25_SET:
            raise InvalidModelOutputError("Geçersiz top3 class_name değeri.")
        if c_name in seen_classes:
            raise InvalidModelOutputError(
                f"MobileNet top3_predictions içinde tekrarlanan sınıf: '{c_name}'."
            )
        seen_classes.add(c_name)

        canonical_item_display = DISPLAY_NAMES[c_name]
        if not _matches_canonical_display_name(d_name, canonical_item_display):
            raise InvalidModelOutputError(
                "MobileNet top3 display_name değeri class_name ile tutarsız veya geçersiz."
            )

        if (
            isinstance(c_conf, bool)
            or not isinstance(c_conf, (int, float))
            or not math.isfinite(c_conf)
            or c_conf < 0.0
            or c_conf > 1.0
        ):
            raise InvalidModelOutputError("Geçersiz top3 confidence değeri.")

        item_conf = float(c_conf)
        if prev_conf is not None and item_conf > prev_conf + _SCORE_ORDER_TOLERANCE:
            raise InvalidModelOutputError(
                "MobileNet top3_predictions puanları büyükten küçüğe sıralı değil."
            )
        prev_conf = item_conf

        validated_top3.append(
            TopPrediction(
                rank=expected_rank,
                class_name=c_name,
                display_name=canonical_item_display,
                confidence=item_conf,
            )
        )

    if validated_top3[0].class_name != pred_class:
        raise InvalidModelOutputError(
            "MobileNet top3 1. sıra sınıfı ile predicted_class uyuşmuyor."
        )

    if abs(validated_top3[0].confidence - main_conf) > _TOP1_CONFIDENCE_TOLERANCE:
        raise InvalidModelOutputError(
            "MobileNet ana confidence değeri ile top3 1. sıra confidence değeri tutarsız."
        )

    return ValidatedMobileNetOutput(
        predicted_class=pred_class,
        display_name=canonical_display,
        confidence=main_conf,
        energy_score=float(raw_energy),
        top3_predictions=validated_top3,
    )


@dataclass(frozen=True)
class HybridDecision:
    """Saf hibrit karar motoru çıktısı."""

    status: Literal["predicted", "not_food", "uncertain", "error"]
    source: Optional[Literal["mobilenet", "ollama", "hybrid"]]
    confidence_measured: bool
    is_placeholder: bool
    food_name: str
    display_name: Optional[str]
    confidence: float
    energy_score: Optional[float]
    top3_predictions: list[TopPrediction]
    message: str
    should_fetch_nutrition: bool
    branch: str | None = None


def reconcile_predictions(
    ollama_food_name: str,
    mobilenet_output: ValidatedMobileNetOutput,
    calibration: HybridCalibrationConfig | None = None,
) -> HybridDecision:
    """
    Ollama yemek doğrulaması ('predicted') ve doğrulanmış MobileNet çıktısını
    S6–S9b karar tablosuna göre uzlaştıran saf (pure) fonksiyon.

    Ağ, GPU, model veya dosya işlemi gerçekleştirmez.
    """
    cfg = calibration or HybridCalibrationConfig()
    clean_ollama_name = ollama_food_name.strip()
    if cfg.policy == "raw_90":
        return _reconcile_raw90(clean_ollama_name, mobilenet_output)
    match = match_ollama_to_25_classes(
        clean_ollama_name,
        mobilenet_output.predicted_class,
    )
    decision = _reconcile_match(clean_ollama_name, mobilenet_output, match.kind, cfg.ood_energy_threshold)
    branches = {
        LabelMatchKind.EXACT_SAME_CLASS: "S6_agreement",
        LabelMatchKind.EXACT_DIFFERENT_CLASS: "S7_disagreement",
        LabelMatchKind.AMBIGUOUS_OR_GENERIC: "S8_generic",
        LabelMatchKind.UNLISTED_FOOD_LABEL: "S9b_open_set" if decision.status == "predicted" else "S9a_unlisted",
    }
    return replace(decision, branch=branches[match.kind])


def _reconcile_match(
    clean_ollama_name: str,
    mobilenet_output: ValidatedMobileNetOutput,
    kind: LabelMatchKind,
    threshold: float | None,
) -> HybridDecision:
    # S6 — Tam Sınıf Uzlaşması (EXACT_SAME_CLASS)
    if kind == LabelMatchKind.EXACT_SAME_CLASS:
        conf = mobilenet_output.confidence
        return HybridDecision(
            status="predicted",
            source="hybrid",
            confidence_measured=True,
            is_placeholder=False,
            food_name=mobilenet_output.predicted_class,
            display_name=mobilenet_output.display_name,
            confidence=conf,
            energy_score=mobilenet_output.energy_score,
            top3_predictions=list(mobilenet_output.top3_predictions),
            message=(
                "Görseldeki yemek her iki yerel model tarafından uyumlu biçimde "
                f"'{mobilenet_output.display_name}' olarak değerlendirilmiştir. "
                f"Gösterilen Softmax puanı (%{conf * 100:.1f}) MobileNetV3-Small "
                "modelinin kalibre edilmemiş ham puanıdır; kesin doğruluk garantisi değildir."
            ),
            should_fetch_nutrition=True,
        )

    # S7 — 25 Sınıf İçi Model Çelişkisi (EXACT_DIFFERENT_CLASS)
    if kind == LabelMatchKind.EXACT_DIFFERENT_CLASS:
        return HybridDecision(
            status="uncertain",
            source="hybrid",
            confidence_measured=False,
            is_placeholder=True,
            food_name="Tanımlanamadı",
            display_name=None,
            confidence=0.0,
            energy_score=mobilenet_output.energy_score,
            top3_predictions=[],
            message=(
                "Görsel analiz modelleri farklı yemek sınıfları ürettiği için "
                "güvenilir tek bir tahmin sunulamadı. Lütfen daha net bir "
                "fotoğrafla tekrar deneyin."
            ),
            should_fetch_nutrition=False,
        )

    # S8 — Genel veya Belirsiz Yemek İfadesi (AMBIGUOUS_OR_GENERIC)
    if kind == LabelMatchKind.AMBIGUOUS_OR_GENERIC:
        return HybridDecision(
            status="uncertain",
            source="hybrid",
            confidence_measured=False,
            is_placeholder=True,
            food_name="Tanımlanamadı",
            display_name=None,
            confidence=0.0,
            energy_score=mobilenet_output.energy_score,
            top3_predictions=[],
            message=(
                "Görselde yiyecek algılandı ancak yemek türü tek bir sınıfla "
                "kesin olarak doğrulanamadı. Lütfen yemeğin net göründüğü bir "
                "fotoğrafla tekrar deneyin."
            ),
            should_fetch_nutrition=False,
        )

    # S9a / S9b — 25 Sınıf Sözlüğünde Bulunmayan Yemek Adı (UNLISTED_FOOD_LABEL)
    if threshold is not None and mobilenet_output.energy_score < threshold:
        # S9b: Açıkça yapılandırılmış OOD eşiğinin altında enerji skoru.
        # İlgisiz MobileNet Softmax puanı ve top3 listesi kesinlikle aktarılmaz.
        return HybridDecision(
            status="predicted",
            source="hybrid",
            confidence_measured=False,
            is_placeholder=False,
            food_name=clean_ollama_name,
            display_name=clean_ollama_name,
            confidence=0.0,
            energy_score=mobilenet_output.energy_score,
            top3_predictions=[],
            message=(
                "Görsel 25 sınıflı uzman model kapsamı dışında değerlendirildiği "
                "için açık uçlu yerel görsel dil modelinin tahmini sunulmuştur. "
                "Bu ad doğrulanmış kesin bir sonuç değildir ve ölçülmüş güven "
                "puanı bulunmamaktadır."
            ),
            should_fetch_nutrition=True,
        )

    # S9a (threshold is None) veya energy_score >= threshold (eşitlik ve üstü):
    # Bir modelin diğerinden otomatik olarak üstün olduğu varsayılmaz -> uncertain.
    return HybridDecision(
        status="uncertain",
        source="hybrid",
        confidence_measured=False,
        is_placeholder=True,
        food_name="Tanımlanamadı",
        display_name=None,
        confidence=0.0,
        energy_score=mobilenet_output.energy_score,
        top3_predictions=[],
        message=(
            "Modeller görseldeki yemek konusunda uzlaşamadı ve tahmin "
            "güvenilir biçimde doğrulanamadı. Lütfen daha net bir fotoğrafla "
            "tekrar deneyin."
        ),
        should_fetch_nutrition=False,
    )


_RAW90_INVALID_TERMS = frozenset(map(normalize_food_label, _INVALID_NAMES))
_LOGGABLE_LABELS = (
    ALIAS_TO_25_CLASS.keys() | AMBIGUOUS_GENERIC_SET | raw90_rules.EXTRA_ALIASES.keys()
    | raw90_rules.AMBIGUOUS_TERMS | raw90_rules.GENERIC_TERMS | raw90_rules.OUTSIDE_TERMS
)


def _raw90_match(name: str) -> tuple[str, str | None]:
    normalized = normalize_food_label(name)
    if (not 0 < len(name) <= MAX_FOOD_NAME_LENGTH or normalized in _RAW90_INVALID_TERMS
            or any(unicodedata.category(char).startswith("C") for char in name)):
        return "invalid", None
    tokens = set(normalized.split())
    if tokens & raw90_rules.ALTERNATIVES or " ya da " in f" {normalized} ":
        return "ambiguous", None
    if any(separator in name for separator in _MULTI_ITEM_SEPARATORS) or tokens & raw90_rules.LIST_TOKENS:
        return "multiple", None
    if normalized in raw90_rules.AMBIGUOUS_TERMS:
        return "ambiguous", None
    if normalized in raw90_rules.GENERIC_TERMS:
        return "generic", None
    label = raw90_rules.EXTRA_ALIASES.get(normalized) or ALIAS_TO_25_CLASS.get(normalized)
    if label is not None:
        return "matched", label
    return ("outside" if normalized in raw90_rules.OUTSIDE_TERMS else "unmapped"), None


def _reconcile_raw90(name: str, mobile: ValidatedMobileNetOutput) -> HybridDecision:
    category, label = _raw90_match(name)
    kinds = LabelMatchKind
    if label == mobile.predicted_class:
        return replace(_reconcile_match(name, mobile, kinds.EXACT_SAME_CLASS, None), branch="agreement")
    if label is not None:
        return replace(_reconcile_match(name, mobile, kinds.EXACT_DIFFERENT_CLASS, None), branch="disagreement")
    if category == "invalid":
        return replace(_ollama_result_to_decision({"status": "error"}), branch="invalid_label")
    if category == "outside":
        decision = _reconcile_match(name, mobile, kinds.UNLISTED_FOOD_LABEL, raw90_rules.ENERGY_THRESHOLD)
        return replace(decision, branch="outside_below_energy" if decision.status == "predicted" else "outside")
    if (category == "unmapped" and mobile.energy_score >= raw90_rules.ENERGY_THRESHOLD
            and mobile.confidence >= raw90_rules.MIN_RAW_MSP):
        return replace(
            _reconcile_match(name, mobile, kinds.EXACT_SAME_CLASS, None),
            branch="mobile_supported_by_scores",
            message=(
                "Ollama yemek algıladı ancak adı doğrulanamadı. Yerel MobileNet modelinin "
                "tahmini sunulmuştur. Gösterilen ham Softmax puanı kesin doğruluk garantisi değildir."
            ),
        )
    kind = kinds.UNLISTED_FOOD_LABEL if category == "unmapped" else kinds.AMBIGUOUS_OR_GENERIC
    return replace(_reconcile_match(name, mobile, kind, None), branch=category)


def _decision_to_response(
    decision: HybridDecision,
    nutrition_fn: Callable[[str], dict[str, Any]],
    *,
    unverified_ollama_candidate: str | None = None,
) -> FoodAnalysisResponse:
    """HybridDecision nesnesini FoodAnalysisResponse şemasına dönüştürür."""
    nutrition_data: dict[str, Any] = {}
    if decision.should_fetch_nutrition and decision.status == "predicted":
        nutrition_data = nutrition_fn(decision.food_name)

    return FoodAnalysisResponse(
        unverified_ollama_candidate=unverified_ollama_candidate,
        status=decision.status,
        source=decision.source,
        confidence_measured=decision.confidence_measured,
        is_placeholder=decision.is_placeholder,
        food_name=decision.food_name,
        display_name=decision.display_name,
        confidence=decision.confidence,
        energy_score=decision.energy_score,
        top3_predictions=decision.top3_predictions,
        message=decision.message,
        **nutrition_data,
    )


_GENERIC_SERVICE_ERROR_MESSAGE = (
    "Yemek tanıma servisinde beklenmeyen bir hata oluştu. "
    "Lütfen daha sonra tekrar deneyin."
)
_DEFAULT_OLLAMA_PREDICTED_MESSAGE = (
    "Yemek adı yerel Ollama modeli tarafından tahmin edilmiştir. "
    "Bu tahmin doğrulanmış bir sonuç değildir."
)
_DEFAULT_NOT_FOOD_MESSAGE = "Model bu görselde yiyecek veya içecek algılamadı."
_DEFAULT_UNCERTAIN_MESSAGE = "Görselin yiyecek veya içecek içerdiği belirlenemedi."

# Yalnızca son kullanıcıya doğrudan gösterilmesi güvenli olan hata mesajları.
# Bunun dışındaki teknik hata ayrıntıları yalnızca sunucu loglarında tutulur.
_ALLOWED_PUBLIC_ERROR_MESSAGES = frozenset(
    {
        "Ollama servisine bağlanılamadı. Lütfen Ollama'nın çalıştığından emin olun.",
        "Yemek tanıma isteği zaman aşımına uğradı. Lütfen daha sonra tekrar deneyin.",
        "Yemek tanıma sırasında beklenmeyen bir hata oluştu.",
        _GENERIC_SERVICE_ERROR_MESSAGE,
    }
)

# Hata dışı mesajlarda ve yemek adlarında da dahili dosya yolu, traceback,
# bağlantı adresi/port, istisna adı veya gizli yapılandırma sızıntısını önler.
_SENSITIVE_MESSAGE_RE = re.compile(
    r"(?i)"
    r"(?:\\"
    r"|[a-z]:[/\\]"
    r"|/(?:usr|var|etc|opt|home|root|tmp|app|backend|ml|lib|proc|mnt|srv)/"
    r"|\.(?:py|pyc|pt|pth|onnx|env|toml|ya?ml|json|sql|db|sqlite|log|ini|cfg)\b"
    r"|traceback\b"
    r"|most recent call last"
    r"|file\s+[\"']"
    r"|\bline\s+\d+\b"
    r"|\b(?:exception|error:|winerror|errno|stacktrace|cuda|oom)\b"
    r"|\b[a-z_]*(?:error|exception)\b\s*:"
    r"|https?://|wss?://"
    r"|\b(?:127\.0\.0\.1|0\.0\.0\.0|localhost)\b"
    r"|:\d{2,5}\b"
    r"|\bport\s+\d+\b"
    r"|/api/[a-z0-9/_-]+"
    r"|\b(?:api[_-]?key|secret|token|bearer|password|passwd|authorization)\b"
    r"|qwen\d*"
    r")"
)


def _contains_sensitive_or_invalid_text(text: str, *, max_len: int = 300) -> bool:
    """Metinde dahili yol, traceback, bağlantı ayrıntısı veya kontrol karakteri arar."""
    if len(text) > max_len:
        return True
    if any(ch in text for ch in ("\n", "\r", "\x00")):
        return True
    return bool(_SENSITIVE_MESSAGE_RE.search(text))


def _sanitize_non_error_message(
    raw_message: Any,
    *,
    fallback: str,
) -> str:
    """
    Hata dışı Ollama mesajlarını doğrular; teknik veya hassas bilgi tespit edilirse
    kullanıcı dostu varsayılan mesajı döndürür.
    """
    if not isinstance(raw_message, str):
        return fallback
    cleaned = raw_message.strip()
    if not cleaned:
        return fallback
    if _contains_sensitive_or_invalid_text(cleaned):
        logger.warning("Görsel analiz yanıt mesajında hassas/teknik içerik engellendi.")
        return fallback
    return cleaned


def _sanitize_error_message(raw_message: Any, *, rec_status: Any) -> str:
    """
    Servis hata mesajlarını güvenli beyaz liste ve hassas içerik denetiminden geçirir.
    Onaylı kullanıcı mesajları dışındaki tüm teknik ayrıntılar yalnızca sunucu
    loglarında bırakılır.
    """
    cleaned = raw_message.strip() if isinstance(raw_message, str) else ""
    if (
        cleaned
        and cleaned in _ALLOWED_PUBLIC_ERROR_MESSAGES
        and not _contains_sensitive_or_invalid_text(cleaned)
    ):
        return cleaned

    if cleaned or rec_status != "error":
        logger.warning("Görsel analiz servisinden onaylanmamış bir hata ayrıntısı alındı.")
    return _GENERIC_SERVICE_ERROR_MESSAGE


def _ollama_result_to_decision(recognition: Any) -> HybridDecision:
    """
    Tekil Ollama sonucunu (S1, S2, S3, S4) güvenli biçimde HybridDecision'a çevirir.
    Yalnızca onaylı hata mesajları kullanıcıya iletilir.
    """
    if not isinstance(recognition, dict):
        logger.warning(
            "Görsel analiz servisinden sözlük olmayan yanıt alındı: %s",
            type(recognition).__name__,
        )
        return HybridDecision(
            status="error",
            source=None,
            confidence_measured=False,
            is_placeholder=True,
            food_name="Tanımlanamadı",
            display_name=None,
            confidence=0.0,
            energy_score=None,
            top3_predictions=[],
            message="Görsel analiz servisinden geçersiz yanıt alındı.",
            should_fetch_nutrition=False,
        )

    rec_status = recognition.get("status")
    raw_message = recognition.get("message")

    if rec_status == "predicted":
        raw_name = recognition.get("food_name")
        clean_name = raw_name.strip() if isinstance(raw_name, str) else ""
        if not clean_name or _contains_sensitive_or_invalid_text(
            clean_name, max_len=100
        ):
            logger.warning("Görsel analiz servisinden geçersiz food_name alındı.")
            return HybridDecision(
                status="error",
                source=None,
                confidence_measured=False,
                is_placeholder=True,
                food_name="Tanımlanamadı",
                display_name=None,
                confidence=0.0,
                energy_score=None,
                top3_predictions=[],
                message="Görsel analiz servisinden geçerli yemek adı alınamadı.",
                should_fetch_nutrition=False,
            )
        return HybridDecision(
            status="predicted",
            source="ollama",
            confidence_measured=False,
            is_placeholder=False,
            food_name=clean_name,
            display_name=clean_name,
            confidence=0.0,
            energy_score=None,
            top3_predictions=[],
            message=_sanitize_non_error_message(
                raw_message,
                fallback=_DEFAULT_OLLAMA_PREDICTED_MESSAGE,
            ),
            should_fetch_nutrition=True,
        )

    if rec_status == "not_food":
        return HybridDecision(
            status="not_food",
            source="ollama",
            confidence_measured=False,
            is_placeholder=True,
            food_name="Tanımlanamadı",
            display_name=None,
            confidence=0.0,
            energy_score=None,
            top3_predictions=[],
            message=_sanitize_non_error_message(
                raw_message,
                fallback=_DEFAULT_NOT_FOOD_MESSAGE,
            ),
            should_fetch_nutrition=False,
        )

    if rec_status == "uncertain":
        return HybridDecision(
            status="uncertain",
            source="ollama",
            confidence_measured=False,
            is_placeholder=True,
            food_name="Tanımlanamadı",
            display_name=None,
            confidence=0.0,
            energy_score=None,
            top3_predictions=[],
            message=_sanitize_non_error_message(
                raw_message,
                fallback=_DEFAULT_UNCERTAIN_MESSAGE,
            ),
            should_fetch_nutrition=False,
        )

    return HybridDecision(
        status="error",
        source=None,
        confidence_measured=False,
        is_placeholder=True,
        food_name="Tanımlanamadı",
        display_name=None,
        confidence=0.0,
        energy_score=None,
        top3_predictions=[],
        message=_sanitize_error_message(raw_message, rec_status=rec_status),
        should_fetch_nutrition=False,
    )


async def analyze_food_hybrid(
    processed_image_bytes: bytes,
    classifier: Any | None,
    *,
    calibration: HybridCalibrationConfig | None = None,
    recognize_fn: Callable[[bytes], Coroutine[Any, Any, dict[str, Any]]] = recognize_food,
    nutrition_fn: Callable[[str], dict[str, Any]] = get_nutrition_info,
) -> FoodAnalysisResponse:
    """
    Sıralı Hibrit Analiz Akışı (Yaklaşım C — S1..S9b):
    1. Önce yerel Ollama VLM ile tek bir görsel analiz çağrısı yapılır.
    2. Yanıt `not_food` (S1), `uncertain` (S2) veya `error` (S3) ise MobileNet
       hiç çalıştırılmaz ve ilgili durum döner.
    3. Yanıt `predicted` ise:
       - `classifier is None` (S4 — başlangıçta model yüklenemedi): tekil Ollama
         fallback sonucu döner.
       - `classifier` mevcut: `run_in_threadpool` üzerinden MobileNet çıkarımı
         yapılır; çalışma zamanı veya çıktı doğrulama hatasında S5 (`status="error"`,
         `source=None`) döner; geçerli çıktıda `reconcile_predictions` (S6–S9b)
         uygulanır.
    """
    cfg = calibration or HybridCalibrationConfig()

    def respond(
        decision: HybridDecision, branch: str | None, label: str | None = None,
        mobile: ValidatedMobileNetOutput | None = None,
    ) -> FoodAnalysisResponse:
        if diagnostics_logger.isEnabledFor(logging.DEBUG):
            normalized = normalize_food_label(label) if label is not None else None
            safe_label = normalized if normalized is None or normalized in _LOGGABLE_LABELS else "[redacted]"
            diagnostics_logger.debug(
                "Hibrit karar: policy=%s ollama_label=%r mobilenet_top1=%s raw_msp=%s "
                "energy_score=%s branch=%s status=%s",
                cfg.policy, safe_label, mobile.predicted_class if mobile else None,
                mobile.confidence if mobile else None, mobile.energy_score if mobile else None,
                branch, decision.status,
            )
        candidate = None
        if decision.status == "uncertain" and mobile is not None and label is not None:
            category, _ = _raw90_match(label)
            normalized = normalize_food_label(label)
            if category in ("matched", "outside") or (
                category == "unmapped"
                and normalized not in AMBIGUOUS_GENERIC_SET
                and not normalized.endswith((" yemek", " yemegi", " dish", " food", " meal"))
                and any(char.isalpha() for char in normalized)
            ):
                candidate = label
        return _decision_to_response(
            decision, nutrition_fn, unverified_ollama_candidate=candidate,
        )

    try:
        recognition = await recognize_fn(processed_image_bytes)
    except Exception:
        logger.error("Hibrit analizde Ollama çağrısı sırasında beklenmeyen hata.")
        return respond(
            HybridDecision(
                status="error",
                source=None,
                confidence_measured=False,
                is_placeholder=True,
                food_name="Tanımlanamadı",
                display_name=None,
                confidence=0.0,
                energy_score=None,
                top3_predictions=[],
                message=(
                    "Görsel doğrulama servisine ulaşılamadığı için analiz "
                    "güvenli şekilde tamamlanamadı. Lütfen daha sonra tekrar deneyin."
                ),
                should_fetch_nutrition=False,
            ),
            "ollama_error",
        )

    ollama_decision = _ollama_result_to_decision(recognition)

    # S1 (not_food), S2 (uncertain), S3 (error): MobileNet çalıştırılmaz.
    if ollama_decision.status != "predicted":
        return respond(ollama_decision, f"ollama_{ollama_decision.status}")

    # S4: MobileNet başlangıçta yüklenmemişse (lifespan fallback durumu),
    # eldeki tekil Ollama tahmini ikinci bir istek atılmadan kullanılır.
    if classifier is None:
        logger.warning(
            "FoodClassifierService mevcut değil; hibrit akış S4 tekil Ollama "
            "fallback sonucu ile tamamlanıyor."
        )
        return respond(ollama_decision, "ollama_fallback", ollama_decision.food_name)

    # S5..S9b: MobileNet yüklü — sıralı olarak threadpool üzerinde çalıştır.
    # Not: S4'ten farklı olarak burada classifier aktif bir bileşendir; çalışma
    # zamanında hata üretirse veya bozuk çıktı dönerse S5 gereği sessizce
    # gizlenmez ve açıkça status="error", source=None döndürülür.
    try:
        raw_prediction = await run_in_threadpool(
            classifier.predict, processed_image_bytes
        )
        validated_mn = validate_mobilenet_output(raw_prediction)
    except (FoodClassifierError, InvalidModelOutputError):
        logger.warning("Hibrit analizde MobileNet çıkarım/doğrulama hatası.")
        return respond(
            HybridDecision(
                status="error",
                source=None,
                confidence_measured=False,
                is_placeholder=True,
                food_name="Tanımlanamadı",
                display_name=None,
                confidence=0.0,
                energy_score=None,
                top3_predictions=[],
                message=(
                    "Görsel sınıflandırma modeli çalıştırılırken bir sorun "
                    "oluştuğu için analiz tamamlanamadı. Lütfen tekrar deneyin."
                ),
                should_fetch_nutrition=False,
            ),
            "mobile_error", ollama_decision.food_name,
        )
    except Exception:
        logger.error("Hibrit analizde MobileNet beklenmeyen çalışma zamanı hatası.")
        return respond(
            HybridDecision(
                status="error",
                source=None,
                confidence_measured=False,
                is_placeholder=True,
                food_name="Tanımlanamadı",
                display_name=None,
                confidence=0.0,
                energy_score=None,
                top3_predictions=[],
                message=(
                    "Yemek analizi sırasında beklenmeyen bir hata oluştu. "
                    "Lütfen tekrar deneyin."
                ),
                should_fetch_nutrition=False,
            ),
            "mobile_error", ollama_decision.food_name,
        )

    final_decision = reconcile_predictions(
        ollama_decision.food_name,
        validated_mn,
        calibration=cfg,
    )
    return respond(final_decision, final_decision.branch, ollama_decision.food_name, validated_mn)


async def analyze_food_ollama_only(
    processed_image_bytes: bytes,
    *,
    recognize_fn: Callable[[bytes], Coroutine[Any, Any, dict[str, Any]]] = recognize_food,
    nutrition_fn: Callable[[str], dict[str, Any]] = get_nutrition_info,
) -> FoodAnalysisResponse:
    """
    Yalnızca yerel Ollama VLM ile analiz yapar (kontrollü karşılaştırma modu).
    MobileNet yüklü olsa bile çalıştırılmaz.
    """
    try:
        recognition = await recognize_fn(processed_image_bytes)
    except Exception:
        logger.error("ollama_only analiz çağrısı sırasında beklenmeyen hata.")
        return _decision_to_response(
            HybridDecision(
                status="error",
                source=None,
                confidence_measured=False,
                is_placeholder=True,
                food_name="Tanımlanamadı",
                display_name=None,
                confidence=0.0,
                energy_score=None,
                top3_predictions=[],
                message=(
                    "Yemek analizi servisi şu anda kullanılamıyor. "
                    "Lütfen daha sonra tekrar deneyin."
                ),
                should_fetch_nutrition=False,
            ),
            nutrition_fn,
        )

    decision = _ollama_result_to_decision(recognition)
    return _decision_to_response(decision, nutrition_fn)
