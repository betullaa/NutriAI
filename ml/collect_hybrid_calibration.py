"""Validate development indices and collect restartable, per-model predictions."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from prepare_hybrid_calibration_split import (
    DATA_DIR,
    EXPECTED_25_CLASSES,
    EXPECTED_OOD_CATEGORIES,
    OUTPUT_CSV_COLUMNS,
    OUTPUTS_DIR,
    bytes_sha256,
    file_sha256,
    is_valid_sha256_hex,
    validate_split_integrity,
)

BACKEND = DATA_DIR.parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

SPLITS = ("dev_cal", "dev_val")
INDEX_HASHES = {
    "dev_cal.csv": "3388e4846c425c1a8d4e8081f0ab2e14b72fdb07658fee1b4e5acd00c3e832bb",
    "dev_val.csv": "4be7205ec40d1995975ef302de6a9d83fd09f956aef82639012c2aa45771394a",
    "food5k_non_food_dev_cal.csv": "0e74093a71e54784486a57b54c4994d5ff85c8cb3dc123467c12202b95ad951a",
    "food5k_non_food_dev_val.csv": "166085f652268f26a11804bf9694d46da585e388c7cabca4b1a9d02d45c34054",
}
FOOD5K_COLUMNS = (
    "record_id calibration_split split_type expected_status category subcategory binary_label "
    "class_id source_dataset download_source archive_layout archive_member_path source_split "
    "original_id image_path width height original_sha256 compat_rgb_sha256 phash_64 dhash_64 "
    "license reuse_restrictions review_status reviewed_at_utc"
).split()
EVAL_ARROW = (
    "hf_cache/yunusserhat___turkish_foods-25/default/0.0.0/"
    "3e5026a17d14df81a25f0b6cdb16a58301fbb83c/turkish_foods-25-eval.arrow"
)
EVAL_ARROW_HASH = "0796e6332c515388602f6b060e1f53da1fd80b089ab7374dce8e57ddfcb6dda7"
EVAL_ARROW_ROWS = 1146
# Keep the 4B.2 identifier for the same prediction and cache semantics.
# Change it when collector code changes the meaning or format of a cached prediction.
COLLECTOR_COMPATIBILITY_SHA256 = "aceb95f42c96c9aff75a8f07a9e7589162d0951a1cc08a01715e08fdeffc1541"


@dataclass(frozen=True)
class Sample:
    record_id: str
    split: str
    kind: str
    label: str
    image_sha256: str
    rgb_sha256: str
    path: str = ""
    index: int = -1


def checked_path(root: Path, relative: str) -> Path:
    """Resolve a canonical relative path without following aliases into other data."""
    relative_path = PurePosixPath(relative)
    if (relative_path.is_absolute() or relative_path.as_posix() != relative
            or ".." in relative_path.parts or any(c in relative for c in "\\:")):
        raise ValueError("Geçersiz göreli dosya yolu.")
    target = root / relative_path
    if target.resolve() != target:
        raise ValueError("Bağlantı üzerinden veri erişimi engellendi.")
    return target


def read_index(path: Path, columns: list[str], approved_hash: str) -> list[dict]:
    content = path.read_bytes()
    if bytes_sha256(content) != approved_hash:
        raise ValueError(f"{path.name}: onaylı indeks SHA-256 özeti uyuşmuyor.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    if reader.fieldnames != columns:
        raise ValueError(f"{path.name}: CSV şeması uyuşmuyor.")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.name}: eksik veya fazla CSV alanı.")
    return rows


def parse_sample(row: dict, split: str, food5k: bool) -> Sample:
    record_id = row["record_id"]
    kind = row["split_type"]
    path = row["image_path"]
    if row["calibration_split"] != split:
        raise ValueError(f"{record_id}: bölüm etiketi hatalı.")
    if food5k:
        source = {"dev_cal": "training", "dev_val": "validation"}[split]
        prefix = {"dev_cal": "f5k_cal_", "dev_val": "f5k_val_"}[split]
        if (kind != "NON_FOOD" or row["source_dataset"] != "epfl_food_5k"
                or row["source_split"] != source or row["expected_status"] != "not_food"
                or row["binary_label"] != "non_food" or row["class_id"] != "0"
                or row["review_status"] != "approved" or row["category"] != "food5k_non_food"
                or not record_id.startswith(prefix) or not record_id[len(prefix):].isdigit()
                or path != f"food5k_non_food/{row['original_id']}"
                or PurePosixPath(path).parent.as_posix() != f"food5k_non_food/{source}"
                or PurePosixPath(path).suffix != ".jpg"
                or min(int(row["width"]), int(row["height"])) <= 0):
            raise ValueError(f"{record_id}: Food-5K kaydı geçersiz.")
        image_hash, rgb_hash = row["original_sha256"], row["compat_rgb_sha256"]
        label, index = "non_food", -1
    else:
        label, image_hash = row["label"], row["sha256"]
        index = int(row["original_index"])
        rgb_hash = image_hash
        if kind == "ID":
            valid = (
                record_id == f"tf25_eval:{index}" and 0 <= index < EVAL_ARROW_ROWS
                and row["source_dataset"] == "yunusserhat/TurkishFoods-25"
                and row["source_split"] == "eval" and row["source_csv"] == "ml/data/clean_eval_25.csv"
                and row["ood_type"] == "id" and label in EXPECTED_25_CLASSES and path == ""
            )
        else:
            valid = (
                kind == "OOD" and index >= 0 and record_id == f"food101_train:{index}"
                and row["source_dataset"] == "ethz/food101" and row["source_split"] == "train"
                and row["source_csv"] == "ml/data/ood_eval_25.csv"
                and label in EXPECTED_OOD_CATEGORIES and row["ood_type"] == EXPECTED_OOD_CATEGORIES[label]
                and path == f"ood_images_25/{label}_{index}_{image_hash[:12]}.png"
            )
        if not valid:
            raise ValueError(f"{record_id}: ID/OOD kaydı geçersiz.")
    if not all(map(is_valid_sha256_hex, (image_hash, rgb_hash))):
        raise ValueError(f"{record_id}: SHA-256 biçimi geçersiz.")
    return Sample(record_id, split, kind, label, image_hash, rgb_hash, path, index)


def load_indices(data_dir: Path = DATA_DIR) -> dict[str, list[Sample]]:
    samples = {}
    main_rows = {}
    for split in SPLITS:
        rows = main_rows[split] = read_index(
            checked_path(data_dir, f"hybrid_calibration/{split}.csv"),
            OUTPUT_CSV_COLUMNS, INDEX_HASHES[f"{split}.csv"],
        )
        filename = f"food5k_non_food_{split}.csv"
        non_food = read_index(
            checked_path(data_dir, f"hybrid_calibration/{filename}"),
            FOOD5K_COLUMNS, INDEX_HASHES[filename],
        )
        if len(non_food) != 120:
            raise ValueError(f"{split}: Food-5K kayıt sayısı 120 olmalı.")
        samples[split] = sorted(
            [parse_sample(row, split, False) for row in rows]
            + [parse_sample(row, split, True) for row in non_food],
            key=lambda sample: sample.record_id,
        )

    combined = samples["dev_cal"] + samples["dev_val"]
    base_rows = main_rows["dev_cal"] + main_rows["dev_val"]
    # Only the two approved manifests are used, never the source CSVs named in them.
    source_id = [{k: v for k, v in row.items() if k != "calibration_split"}
                 for row in base_rows if row["split_type"] == "ID"]
    source_ood = [{k: v for k, v in row.items() if k != "calibration_split"}
                  for row in base_rows if row["split_type"] == "OOD"]
    validate_split_integrity(source_id, source_ood, main_rows["dev_cal"], main_rows["dev_val"])
    ids, hashes, paths = set(), set(), set()
    for sample in combined:
        image_hashes = {sample.image_sha256, sample.rgb_sha256}
        if (sample.record_id in ids or hashes.intersection(image_hashes)
                or (sample.path and sample.path in paths)):
            raise ValueError(f"{sample.record_id}: indekslerde yinelenen kimlik, özet veya yol.")
        ids.add(sample.record_id)
        hashes.update(image_hashes)
        if sample.path:
            paths.add(sample.path)
    return samples


class DevelopmentImages:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.eval_table = None

    def read(self, sample: Sample) -> bytes:
        from app.utils.image_processing import MAX_FILE_SIZE_BYTES

        if sample.split not in SPLITS:
            raise ValueError("Yalnızca geliştirme bölümleri okunabilir.")
        if sample.kind == "ID":
            if sample.path or not 0 <= sample.index < EVAL_ARROW_ROWS:
                raise ValueError("Yalnızca eval Arrow içindeki ID indeksleri okunabilir.")
            if self.eval_table is None:
                from datasets import Dataset

                path = checked_path(self.data_dir, EVAL_ARROW)
                if file_sha256(path) != EVAL_ARROW_HASH:
                    raise ValueError("TurkishFoods-25 eval Arrow özeti uyuşmuyor.")
                self.eval_table = Dataset.from_file(str(path)).data
                if self.eval_table.num_rows != EVAL_ARROW_ROWS:
                    raise ValueError("TurkishFoods-25 eval Arrow satır sayısı uyuşmuyor.")
            entry = self.eval_table.slice(sample.index, 1).column("image")[0].as_py()
            raw = entry["bytes"] if entry else None
            if not raw:
                raise ValueError("Eval görseli Arrow içinde bayt olarak bulunamadı.")
        else:
            allowed_parent = {
                "OOD": "ood_images_25",
                "NON_FOOD": "food5k_non_food/training" if sample.split == "dev_cal"
                else "food5k_non_food/validation",
            }.get(sample.kind)
            if PurePosixPath(sample.path).parent.as_posix() != allowed_parent:
                raise ValueError("Görsel yolu bu geliştirme bölümü için izinli değil.")
            path = checked_path(self.data_dir, sample.path)
            with path.open("rb") as stream:
                raw = stream.read(MAX_FILE_SIZE_BYTES + 1)
            if bytes_sha256(raw) != sample.image_sha256:
                raise ValueError("Yerel görsel SHA-256 özeti uyuşmuyor.")
        if len(raw) > MAX_FILE_SIZE_BYTES:
            raise ValueError("Görsel backend dosya boyutu sınırını aşıyor.")
        return raw


def preprocess(sample: Sample, raw: bytes) -> bytes:
    from PIL import Image
    from app.utils.image_processing import validate_and_process_image

    if sample.kind == "ID":
        with Image.open(io.BytesIO(raw)) as image:
            expected_format = image.format
    else:
        expected_format = "PNG" if sample.kind == "OOD" else "JPEG"
    result = validate_and_process_image(raw, expected_format)
    if result.error or not result.processed_data:
        raise ValueError(result.error or "Backend işlenmiş görsel üretemedi.")
    # ID hashes describe RGB PNG content, while Food-5K also has a raw byte hash.
    if sample.kind != "OOD":
        from prepare_non_food_dataset import legacy_compat_image_hash

        with Image.open(io.BytesIO(raw)) as image:
            if legacy_compat_image_hash(image) != sample.rgb_sha256:
                raise ValueError("RGB PNG uyumluluk özeti uyuşmuyor.")
    return result.processed_data


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def mobilenet_scores(logits: dict) -> dict:
    if set(logits) != set(EXPECTED_25_CLASSES) or not all(map(finite_number, logits.values())):
        raise ValueError("MobileNet 25 sonlu logit döndürmeli.")
    ranked = sorted(logits, key=lambda label: (-logits[label], label))
    peak = logits[ranked[0]]
    weights = {label: math.exp(score - peak) for label, score in logits.items()}
    total = math.fsum(weights.values())
    probabilities = {label: weight / total for label, weight in weights.items()}
    return {
        "status": "predicted",
        "label": ranked[0],
        "logits": logits,
        "probabilities": probabilities,
        "top3": [{"label": label, "probability": probabilities[label]} for label in ranked[:3]],
        "energy_score": peak + math.log(total),
        "is_calibrated": False,
    }


def valid_result(engine: str, result: dict) -> bool:
    if not isinstance(result, dict) or not finite_number(result.get("duration_seconds")):
        return False
    if result["duration_seconds"] < 0:
        return False
    if engine == "mobilenet":
        expected = mobilenet_scores(result["logits"])
        return result == {**expected, "duration_seconds": result["duration_seconds"]}
    if set(result) != {"status", "label", "duration_seconds", "error"} or result["error"] is not None:
        return False
    if result["status"] == "predicted":
        return isinstance(result["label"], str) and bool(result["label"].strip()) and len(result["label"]) <= 100
    return result["status"] in ("not_food", "uncertain") and result["label"] is None


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def cached_success(path: Path, identity: dict, engine: str) -> bool:
    try:
        envelope = json.loads(path.read_bytes())
        body = envelope["record"]
        return (
            envelope["sha256"] == bytes_sha256(canonical_json(body))
            and body["identity"] == identity
            and is_valid_sha256_hex(body["processed_sha256"])
            and valid_result(engine, body["result"])
        )
    except (FileNotFoundError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False


async def collect(samples, split, engine, config, output, read_image, process_image, predict, *, limit=None):
    if split not in SPLITS or engine not in ("mobilenet", "ollama") or any(s.split != split for s in samples):
        raise ValueError("Tek çalıştırmada tek bir geliştirme bölümü ve model seçilmeli.")
    fingerprint = bytes_sha256(canonical_json(config))
    summary = Counter(reused=0, completed=0, failed=0)
    directory = checked_path(output, f"{split}/{engine}/{fingerprint}")
    for sample in sorted(samples, key=lambda item: item.record_id)[:limit]:
        stem = bytes_sha256(sample.record_id.encode("utf-8"))
        success_path = checked_path(directory, f"{stem}.json")
        identity = {
            "split": split, "record_id": sample.record_id, "kind": sample.kind,
            "expected_label": sample.label, "index_sha256": sample.image_sha256,
            "rgb_or_ood_sha256": sample.rgb_sha256, "engine": engine,
            "config": config, "config_fingerprint": fingerprint, "image_sha256": None,
        }
        processed_sha = None
        started = perf_counter()
        try:
            raw = read_image(sample)
            identity["image_sha256"] = bytes_sha256(raw)
            if cached_success(success_path, identity, engine):
                summary["reused"] += 1
                continue
            processed = process_image(sample, raw)
            processed_sha = bytes_sha256(processed)
            started = perf_counter()
            result = await predict(processed)
            if not isinstance(result, dict):
                raise ValueError("Model yanıtı bir kayıt olmalı.")
            result = {"duration_seconds": perf_counter() - started, **result}
            if not valid_result(engine, result):
                raise ValueError(result.get("error") or "Model çıktısı eksik veya geçersiz.")
        except Exception as exc:
            # Store only known adapter/image errors verbatim. Unexpected errors can include local paths.
            message = str(exc) if type(exc) is ValueError else type(exc).__name__
            result = {"status": "error", "label": None, "error": message,
                      "duration_seconds": perf_counter() - started}
            path = checked_path(directory, f"{stem}.error.json")
            summary["failed"] += 1
        else:
            path = success_path
            summary["completed"] += 1
        body = {"identity": identity, "processed_sha256": processed_sha, "result": result}
        atomic_write(path, canonical_json({"record": body, "sha256": bytes_sha256(canonical_json(body))}))
    return dict(summary)


def preprocessing_config() -> dict:
    import PIL
    from PIL import features

    return {
        "record_version": 1,
        "collector_sha256": COLLECTOR_COMPATIBILITY_SHA256,
        "preprocessing_version": "backend-image-processing-1024-v1",
        "image_processing_sha256": file_sha256(BACKEND / "app/utils/image_processing.py"),
        "image_hash_helper_sha256": file_sha256(DATA_DIR.parent / "prepare_non_food_dataset.py"),
        "pillow": PIL.__version__,
        "codecs": {codec: features.version(codec) for codec in ("jpg", "zlib", "webp")},
    }


def create_mobilenet(device_option: str):
    import torch
    import torchvision
    from app.services import food_classifier

    device = device_option
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = food_classifier.DEFAULT_MODEL_PATH
    checkpoint_hash = file_sha256(model_path)
    config = {
        **preprocessing_config(),
        "model_id": "mobilenetv3_small_25class",
        "checkpoint_sha256": checkpoint_hash,
        "classifier_sha256": file_sha256(Path(food_classifier.__file__)),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda if device == "cuda" else None,
        "cudnn": torch.backends.cudnn.version() if device == "cuda" else None,
        "gpu_tf32": torch.backends.cuda.matmul.allow_tf32 if device == "cuda" else None,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32 if device == "cuda" else None,
    }
    classifier = None

    async def predict(processed: bytes) -> dict:
        nonlocal classifier
        if classifier is None:
            loaded = food_classifier.FoodClassifierService(model_path, device=device)
            if file_sha256(model_path) != checkpoint_hash:
                raise ValueError("MobileNet checkpoint yükleme sırasında değişti.")
            classifier = loaded
        return mobilenet_forward(classifier, processed, torch)

    return config, predict


def mobilenet_forward(classifier, processed: bytes, torch) -> dict:
    # The backend predict() rounds scores and discards logits. Reuse its tensor and model.
    with torch.inference_mode():
        tensor = classifier._prepare_tensor(processed)
        output = classifier.model(tensor)
        if tuple(output.shape) != (1, len(EXPECTED_25_CLASSES)):
            raise ValueError("MobileNet çıktı tensörünün boyutu geçersiz.")
        logits = output[0].tolist()
    return mobilenet_scores(dict(zip(classifier.class_names, logits, strict=True)))


async def create_ollama(client):
    from app.services import food_recognition

    base_url = food_recognition.OLLAMA_URL.removesuffix("/api/generate")
    model_id = food_recognition.OLLAMA_MODEL

    async def installed_digest():
        response = await client.get(f"{base_url}/api/tags")
        response.raise_for_status()
        digests = [model.get("digest", "") for model in response.json()["models"]
                   if model.get("name") == model_id]
        if (len(digests) != 1 or not isinstance(digests[0], str)
                or not is_valid_sha256_hex(digests[0].removeprefix("sha256:"))):
            raise ValueError("Kurulu Ollama modelinin SHA-256 digest değeri doğrulanamadı.")
        return digests[0].removeprefix("sha256:")

    digest = await installed_digest()
    response = await client.get(f"{base_url}/api/version")
    response.raise_for_status()
    version = response.json()["version"]
    if not isinstance(version, str) or not version:
        raise ValueError("Ollama sürümü doğrulanamadı.")
    config = {
        **preprocessing_config(),
        "model_id": model_id,
        "model_digest": digest,
        "ollama_version": version,
        "recognizer_sha256": file_sha256(Path(food_recognition.__file__)),
        "prompt_sha256": bytes_sha256(food_recognition.PROMPT.encode("utf-8")),
        "endpoint": food_recognition.OLLAMA_URL,
        "timeout_seconds": food_recognition.REQUEST_TIMEOUT,
    }

    async def predict(processed: bytes) -> dict:
        if await installed_digest() != digest:
            raise ValueError("Ollama model digest değeri değişti.")
        started = perf_counter()
        result = await food_recognition.recognize_food(processed, client=client)
        duration = perf_counter() - started
        if await installed_digest() != digest:
            raise ValueError("Ollama model digest değeri tahmin sırasında değişti.")
        status = result["status"]
        return {
            "status": status,
            "label": result["food_name"] if status == "predicted" else None,
            "error": result["message"] if status == "error" else None,
            "duration_seconds": duration,
        }

    return config, predict


def verify_images(samples: list[Sample], images: DevelopmentImages) -> dict:
    summary = Counter(verified=0, failed=0)
    for sample in samples:
        try:
            preprocess(sample, images.read(sample))
        except (ValueError, OSError) as exc:
            print(f"{sample.record_id}: {exc}", file=sys.stderr)
            summary["failed"] += 1
        else:
            summary["verified"] += 1
    return dict(summary)


async def run_collection(args, samples, images) -> dict:
    output = checked_path(OUTPUTS_DIR.parent, "outputs/hybrid_calibration_cache")

    async def run(config, predict):
        return await collect(
            samples, args.split, args.model, config, output, images.read, preprocess, predict,
            limit=args.limit,
        )

    if args.model == "mobilenet":
        return await run(*create_mobilenet(args.device))

    import httpx
    from app.services.food_recognition import REQUEST_TIMEOUT

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, trust_env=False) as client:
        return await run(*await create_ollama(client))


def positive_limit(value: str) -> int:
    limit = int(value)
    if limit < 1:
        raise argparse.ArgumentTypeError("--limit pozitif bir tam sayı olmalı.")
    return limit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate the four approved CSV manifests.")
    validate.add_argument("--verify-images", choices=SPLITS, metavar="SPLIT",
                          help="Also verify local images and backend preprocessing for one split.")
    collect_command = commands.add_parser("collect", help="Run one model on one development split.")
    collect_command.add_argument("--split", required=True, choices=SPLITS)
    collect_command.add_argument("--model", required=True, choices=("mobilenet", "ollama"))
    collect_command.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    collect_command.add_argument("--limit", type=positive_limit, metavar="N",
                                 help="Select the first N records in deterministic record ID order.")
    args = parser.parse_args(argv)
    try:
        indices = load_indices()
        images = DevelopmentImages(DATA_DIR)
        if args.command == "validate":
            for split, samples in indices.items():
                counts = Counter(sample.kind for sample in samples)
                print(f"{split}: {len(samples)} kayıt, {dict(sorted(counts.items()))}")
            if args.verify_images is None:
                return 0
            summary = verify_images(indices[args.verify_images], images)
        else:
            summary = asyncio.run(run_collection(args, indices[args.split], images))
        print(summary)
        return int(summary["failed"] > 0)
    except (AssertionError, OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Kalibrasyon çalıştırması başarısız: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Çalışma kesildi. Geçerli kayıtlar bir sonraki çalıştırmada yeniden kullanılır.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
