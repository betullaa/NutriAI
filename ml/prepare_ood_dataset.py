#!/usr/bin/env python3
"""
NutriAI — OOD (Bilinmeyen Yemek) Değerlendirme Veri Seti Hazırlama Scripti
==========================================================================
Bu script, 4 sınıflı modelimizin (biber_dolmasi, borek, manti, yaprak_sarma)
tanımadığı yemekleri (Out-of-Distribution / OOD) tespit edebilmesini
değerlendirmek amacıyla bir test listesi ('ml/data/ood_eval.csv') hazırlar.

Önemli Metodolojik Notlar:
  1. Bu OOD kümesi, aynı veri setinin ('TurkishFoods-15') eval bölümünde bulunan
     kalan 11 yemek kategorisinden oluşur.
  2. Aynı kaynaktan geldiği için "yakın dağılım" (near-OOD) ilk geliştirme
     değerlendirmesi niteliğindedir. Gerçek dünya senaryolarında pizza, suşi,
     hamburger veya yemek dışı nesneler gibi "uzak dağılım" (far-OOD) girdiler de
     sisteme gelecektir.
  3. Bu veriler KESİNLİKLE model eğitiminde kullanılmaz; 4 sınıflı modelimizin
     bilinmeyen yemeklere aşırı özgüvenle yanlış sınıf atamasını ölçmek ve
     tespit eşikleri belirlemek için ayrılmıştır.
  4. 'test' bölümü asla yüklenmez, açılmaz veya kullanılmaz.

İşlem Adımları:
  1. Hugging Face önbelleğinden yalnızca 'split="eval"' bölümü yüklenir.
  2. Modelin bildiği 4 sınıf filtrelenir; kalan 11 kategori OOD adayı seçilir.
  3. Görseller kontrollü açılarak (bytes/path) doğrulanır; bozuk olanlar elenir.
  4. RGB PNG piksellerinden SHA-256 hash'leri hesaplanır.
  5. OOD adayları arasındaki mükerrer kopyalar tekilleştirilir.
  6. 'clean_train.csv' ve 'clean_eval.csv' listelerindeki SHA-256 özetleriyle
     çakışan (bilinen sınıflarla ortak) görseller OOD listesinden çıkarılır.
  7. Aynı hash'e farklı OOD kategorisi atanmışsa (çelişki) otomatik karar
     verilmez ve listeye dahil edilmez.
  8. Kalan temiz OOD örnekleri 'ml/data/ood_eval.csv' dosyasına kaydedilir.
"""

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import sys

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-15"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"

CLEAN_TRAIN_CSV = DATA_DIR / "clean_train.csv"
CLEAN_EVAL_CSV = DATA_DIR / "clean_eval.csv"
OOD_EVAL_CSV = DATA_DIR / "ood_eval.csv"
OOD_CONFLICTS_CSV = DATA_DIR / "ood_conflicts.csv"

# Modelimizin bildiği 4 hedef sınıf (OOD değerlendirmesinden hariç tutulacaklar)
KNOWN_CATEGORIES = {"biber_dolmasi", "borek", "manti", "yaprak_sarma"}

# TurkishFoods-15 veri setindeki 15 sınıftan bilinen 4 sınıf çıkarıldığında
# beklenen tam 11 OOD kategorisi
EXPECTED_OOD_CATEGORIES = {
    "cig_kofte",
    "enginar",
    "hamsi",
    "hunkar_begendi",
    "icli_kofte",
    "ispanak",
    "kebap",
    "kisir",
    "kuru_fasulye",
    "lokum",
    "simit",
}

ALL_DATASET_CATEGORIES = KNOWN_CATEGORIES | EXPECTED_OOD_CATEGORIES

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


# ── Veri Yapısı ───────────────────────────────────────────────────────────────


@dataclass
class OODRecord:
    original_index: int
    label: str
    sha256: str | None
    is_corrupt: bool = False


# ── Yardımcı Fonksiyonlar (audit_dataset.py ve prepare_dataset.py ile uyumlu) ──


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden SHA-256 özeti üretir."""
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def _resolve_label(example: dict, label_names: list[str] | None) -> str:
    """Örnekten kategori adını çıkarır."""
    label = example.get("label")
    if label_names is not None and isinstance(label, int):
        return label_names[label]
    return str(label)


def _open_from_raw(raw: dict) -> Image.Image | None:
    """Ham veri sözlüğünden (bytes veya path) Pillow görseli açar."""
    img_bytes = raw.get("bytes")
    if img_bytes:
        return Image.open(io.BytesIO(img_bytes))

    img_path = raw.get("path")
    if img_path and os.path.isfile(img_path):
        return Image.open(img_path)

    return None


def _safe_open_image(example: dict) -> Image.Image | None:
    """Görseli kontrollü açar, doğrular ve yükler; bozuksa None döner."""
    raw = example.get("image")
    if raw is None:
        return None

    try:
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        # Doğrulama adımı
        img.verify()
        img.close()

        # Yeniden aç ve pikselleri belleğe yükle
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        img.load()
        return img
    except Exception:
        return None


# ── Bilinen Sınıfların Hash'lerini Yükleme ─────────────────────────────────────


def load_known_hashes() -> tuple[set[str], set[str]]:
    """
    clean_train.csv ve clean_eval.csv dosyalarındaki SHA-256 özetlerini okur.
    Her iki dosya da zorunludur; herhangi biri eksikse, 'sha256' sütunu bulunamazsa
    veya boşsa açıklayıcı hata fırlatarak işlemi durdurur.
    """
    def _read_file_hashes(csv_path: Path, split_name: str) -> set[str]:
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"❌ HATA: Zorunlu temiz veri listesi bulunamadı:\n"
                f"  -> {csv_path}\n"
                f"OOD değerlendirme kümesi oluşturulmadan önce '{split_name}' temiz listesi mevcut olmalıdır.\n"
                f"Lütfen önce 'ml/prepare_dataset.py' scriptini çalıştırın."
            )

        hashes = set()
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            if "sha256" not in fieldnames:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} dosyasında zorunlu 'sha256' sütunu bulunamadı!"
                )

            for row_num, row in enumerate(reader, start=2):
                sha = (row.get("sha256") or "").strip()
                if not sha:
                    raise ValueError(
                        f"❌ HATA: {csv_path.name} satır {row_num}: 'sha256' alanı boş olamaz! Satır verisi: {row}"
                    )
                hashes.add(sha)

        if not hashes:
            raise ValueError(f"❌ HATA: {csv_path.name} dosyası boş veya hiç geçerli hash içermiyor!")

        print(f"    ✓ {csv_path.name} yüklendi: {len(hashes):,} hash")
        return hashes

    train_hashes = _read_file_hashes(CLEAN_TRAIN_CSV, "train")
    eval_hashes = _read_file_hashes(CLEAN_EVAL_CSV, "eval")

    return train_hashes, eval_hashes


# ── OOD Adaylarını Tarama ─────────────────────────────────────────────────────


def scan_ood_candidates(dataset, label_names: list[str] | None) -> list[OODRecord]:
    """
    'eval' bölümündeki 4 bilinen sınıf dışındaki örnekleri tarar ve hash üretir.
    Yalnızca tanımlı 11 OOD kategorisi kabul edilir; beklenmeyen bir etiket varsa hata fırlatır.
    """
    print(f"\n  🔍  'eval' bölümü taranıyor ({len(dataset):,} toplam örnek)...")

    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    candidates: list[OODRecord] = []

    for idx, example in enumerate(dataset):
        label_str = _resolve_label(example, label_names)

        # Modelimizin bildiği 4 sınıf OOD adayı DEĞİLDİR (atlanır)
        if label_str in KNOWN_CATEGORIES:
            continue

        # Beklenmeyen etiket denetimi: 11 OOD kategorisi dışındaysa sessizce ekleme, hata ver!
        if label_str not in EXPECTED_OOD_CATEGORIES:
            raise ValueError(
                f"❌ HATA: 'eval' bölümünde indeks {idx}'te beklenmeyen kategori etiketi tespit edildi: '{label_str}'.\n"
                f"Beklenen 11 OOD kategorisi: {sorted(EXPECTED_OOD_CATEGORIES)}"
            )

        img = _safe_open_image(example)
        if img is None:
            candidates.append(
                OODRecord(
                    original_index=idx,
                    label=label_str,
                    sha256=None,
                    is_corrupt=True,
                )
            )
            continue

        try:
            h_val = _image_hash(img)
            candidates.append(
                OODRecord(
                    original_index=idx,
                    label=label_str,
                    sha256=h_val,
                    is_corrupt=(h_val is None),
                )
            )
        finally:
            img.close()

    return candidates


# ── Filtreleme ve Temizleme Mantığı ───────────────────────────────────────────


def filter_and_clean_ood(
    candidates: list[OODRecord],
    known_hashes: set[str],
) -> tuple[
    list[OODRecord],  # clean_ood
    list[OODRecord],  # intra_ood_duplicates (çıkarılan mükerrerler)
    list[OODRecord],  # known_overlaps (bilinen sınıflarla çakışanlar)
    list[OODRecord],  # label_conflicts (farklı OOD etiketi çelişkisi)
    list[OODRecord],  # corrupt_samples (bozuklar)
]:
    """
    OOD adaylarını ayıklar:
      - Bozuk olanlar ayrılır.
      - Farklı etiketli aynı hash'ler (çelişki) listeye alınmaz.
      - Bilinen 4 sınıfla ortak olanlar (leakage/çakışma) çıkarılır.
      - Kendi içindeki birebir tekrarlardan yalnızca ilki tutulur.
    """
    corrupt_samples = [r for r in candidates if r.is_corrupt or not r.sha256]
    valid_candidates = [r for r in candidates if not r.is_corrupt and r.sha256]

    # Hash'lere göre grupla
    hash_to_records: dict[str, list[OODRecord]] = defaultdict(list)
    for r in valid_candidates:
        hash_to_records[r.sha256].append(r)

    # 1. Etiket çelişkisi kontrolü (aynı hash, farklı OOD etiketi)
    conflicting_hashes: set[str] = set()
    label_conflicts: list[OODRecord] = []
    for h, recs in hash_to_records.items():
        distinct_labels = {r.label for r in recs}
        if len(distinct_labels) > 1:
            conflicting_hashes.add(h)
            label_conflicts.extend(recs)

    # 2. Bilinen sınıflarla (clean_train / clean_eval) çakışma kontrolü
    known_overlaps: list[OODRecord] = []
    for r in valid_candidates:
        if r.sha256 in known_hashes and r.sha256 not in conflicting_hashes:
            known_overlaps.append(r)

    # 3. Temiz OOD listesini oluştur (tekilleştirme)
    clean_ood: list[OODRecord] = []
    intra_ood_duplicates: list[OODRecord] = []
    seen_ood_hashes: set[str] = set()

    for r in valid_candidates:
        # Çelişkili ise dahil etme
        if r.sha256 in conflicting_hashes:
            continue

        # Bilinen sınıflarla çakışıyorsa dahil etme
        if r.sha256 in known_hashes:
            continue

        # Kendi içinde mükerrer ise yalnızca ilk kopyayı tut
        if r.sha256 in seen_ood_hashes:
            intra_ood_duplicates.append(r)
            continue

        seen_ood_hashes.add(r.sha256)
        clean_ood.append(r)

    return (
        clean_ood,
        intra_ood_duplicates,
        known_overlaps,
        label_conflicts,
        corrupt_samples,
    )


# ── CSV Kaydetme ─────────────────────────────────────────────────────────────


def save_to_csv(filepath: Path, records: list[OODRecord]) -> None:
    """Temiz OOD örneklerini CSV olarak yazar."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_index", "label", "sha256"])
        for r in records:
            writer.writerow([r.original_index, r.label, r.sha256])


def save_conflicts_csv(filepath: Path, conflicts: list[OODRecord]) -> None:
    """Çelişkili etiket örneklerini CSV olarak yazar."""
    if not conflicts:
        return
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_index", "label", "sha256"])
        for r in conflicts:
            writer.writerow([r.original_index, r.label, r.sha256])


# ── Raporlama ─────────────────────────────────────────────────────────────────


def print_summary_report(
    candidates: list[OODRecord],
    clean_ood: list[OODRecord],
    intra_ood_duplicates: list[OODRecord],
    known_overlaps: list[OODRecord],
    label_conflicts: list[OODRecord],
    corrupt_samples: list[OODRecord],
) -> None:
    """Sonuçları detaylı özet tablo olarak konsola yazdırır."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD Veri Seti Hazırlama Raporu")
    print(DOUBLE_LINE)

    # Kategori bazlı başlangıç ve kalan sayıları
    def _cat_counts(recs: list[OODRecord]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for r in recs:
            c[r.label] += 1
        return c

    initial_counts = _cat_counts(candidates)
    clean_counts = _cat_counts(clean_ood)
    all_ood_cats = sorted(initial_counts.keys())

    # 1) Kategori Dağılımı Tablosu
    print(f"\n{LINE}")
    print("  1) OOD Kategori Dağılımı (Kalan 11 Sınıf)")
    print(LINE)
    print(f"    {'Kategori':<22s}  {'Başlangıç':>10s}  {'Temiz Kalan':>12s}")
    print(f"    {'-'*22}  {'-'*10}  {'-'*12}")
    for cat in all_ood_cats:
        init_cnt = initial_counts.get(cat, 0)
        clean_cnt = clean_counts.get(cat, 0)
        print(f"    {cat:<22s}  {init_cnt:>10,d}  {clean_cnt:>12,d}")
    print(f"    {'-'*22}  {'-'*10}  {'-'*12}")
    print(
        f"    {'TOPLAM':<22s}  {len(candidates):>10,d}  {len(clean_ood):>12,d}"
    )

    # 2) Ayıklama ve Temizleme Detayları
    print(f"\n{LINE}")
    print("  2) Ayıklama ve Temizleme Detayları")
    print(LINE)
    print(f"    Bozuk / okunamayan görseller             : {len(corrupt_samples):>5,d}")
    print(f"    OOD içi mükerrer kopyalar (çıkarılan)    : {len(intra_ood_duplicates):>5,d}")
    print(f"    Bilinen 4 sınıfla çakışan (çıkarılan)    : {len(known_overlaps):>5,d}")
    print(f"    Etiket çelişkisi tespit edilen örnekler  : {len(label_conflicts):>5,d}")

    if label_conflicts:
        print("\n    ⚠  Çelişkili Görseller (Farklı etiketli aynı hash):")
        conflicts_by_hash: dict[str, list[OODRecord]] = defaultdict(list)
        for r in label_conflicts:
            conflicts_by_hash[r.sha256].append(r)
        for h, recs in conflicts_by_hash.items():
            desc = ", ".join(f"[{r.original_index}]={r.label}" for r in recs)
            print(f"       SHA-256 …{h[:12]} → {desc}")

    # 3) Kaydedilen Dosyalar
    print(f"\n{LINE}")
    print("  3) Kaydedilen Dosyalar")
    print(LINE)
    print(f"    OOD Değerlendirme Listesi : {OOD_EVAL_CSV} ({len(clean_ood):,} satır)")
    if label_conflicts:
        print(f"    Etiket Çelişki Listesi    : {OOD_CONFLICTS_CSV} ({len(label_conflicts):,} satır)")

    # 4) Metodolojik Uyarı
    print(f"\n{LINE}")
    print("  ⚠  METODOLOJİK BİLGİLENDİRME")
    print(LINE)
    print(
        "  • Bu OOD veri seti, eğitimde kullanılan veri kaynağının ('TurkishFoods-15')\n"
        "    'eval' bölümündeki diğer 11 Türk yemeği sınıfından derlenmiştir.\n"
        "  • Bu küme, sisteme gelen ve modelin bilmediği yemekleri (near-OOD) tespit etme\n"
        "    yeteneğini ilk kez ölçmek için ayrılmış bir geliştirme değerlendirme setidir.\n"
        "  • Bu görüntüler KESİNLİKLE model eğitimine dahil edilmemelidir.\n"
        "  • Gerçek dünyada pizza, suşi, hamburger veya yemek dışı nesneler gibi farklı\n"
        "    dağılımlardan gelecek görseller için de modelin davranışını test etmek gerekecektir."
    )
    print(f"{DOUBLE_LINE}\n")


# ── Ana Fonksiyon ─────────────────────────────────────────────────────────────


def main() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD (Bilinmeyen Yemek) Veri Seti Hazırlığı")
    print(DOUBLE_LINE)
    print(f"  Veri seti          : {DATASET_NAME}")
    print(f"  Önbellek dizini    : {CACHE_DIR}")
    print(f"  İncelenen bölüm    : eval (yalnızca)")
    print(f"  Bilinen 4 sınıf    : {', '.join(sorted(KNOWN_CATEGORIES))}")
    print("  Not                : 'test' bölümü denetime/eğitime dahil edilmez.")

    # 1. Bilinen sınıfların hash'lerini oku
    print(f"\n{LINE}")
    print("  1) Bilinen Sınıfların Temiz CSV Hash'lerinin Yüklenmesi")
    print(LINE)
    try:
        train_hashes, eval_hashes = load_known_hashes()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n  {exc}")
        sys.exit(1)

    known_hashes = train_hashes | eval_hashes
    print(f"    Toplam tekil bilinen hash sayısı: {len(known_hashes):,}")

    # 2. Yalnızca 'eval' bölümünü yükle
    print(f"\n{LINE}")
    print("  2) Hugging Face Önbelleğinden 'eval' Bölümünün Yüklenmesi")
    print(LINE)
    try:
        hf_eval = load_dataset(
            DATASET_NAME,
            split="eval",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))
    except Exception as exc:
        print(f"\n  ❌ 'eval' bölümü yüklenemedi: {exc}")
        sys.exit(1)

    print(f"    ✓ 'eval' bölümü başarıyla yüklendi ({len(hf_eval):,} örnek).")
    print("    ✓ 'test' bölümü açılmadı / yüklenmedi.")

    # Etiket isimlerini çıkar
    label_names = None
    if hasattr(hf_eval, "features") and "label" in hf_eval.features:
        feat = hf_eval.features["label"]
        if hasattr(feat, "names"):
            label_names = feat.names

    # 3. OOD adaylarını tara
    try:
        candidates = scan_ood_candidates(hf_eval, label_names)
    except ValueError as exc:
        print(f"\n  {exc}")
        sys.exit(1)

    print(f"    ✓ OOD adayı örnek sayısı (11 kategori): {len(candidates):,}")

    # 4. Filtrele ve temizle
    (
        clean_ood,
        intra_ood_duplicates,
        known_overlaps,
        label_conflicts,
        corrupt_samples,
    ) = filter_and_clean_ood(candidates, known_hashes)

    # 5. CSV'ye kaydet
    save_to_csv(OOD_EVAL_CSV, clean_ood)
    if label_conflicts:
        save_conflicts_csv(OOD_CONFLICTS_CSV, label_conflicts)

    # 6. Rapor yazdır
    print_summary_report(
        candidates=candidates,
        clean_ood=clean_ood,
        intra_ood_duplicates=intra_ood_duplicates,
        known_overlaps=known_overlaps,
        label_conflicts=label_conflicts,
        corrupt_samples=corrupt_samples,
    )


if __name__ == "__main__":
    main()
