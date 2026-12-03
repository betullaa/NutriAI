<div align="center">

# NutriAI

**Hybrid Turkish Food Recognition & AI Nutrition Assistant**

[![English](https://img.shields.io/badge/Language-English-1f6feb?style=for-the-badge)](README.md)
[![Türkçe](https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-e11d48?style=for-the-badge)](README.tr.md)

[![Status](https://img.shields.io/badge/Status-In%20Development%20(v0.1.0)-f59e0b?style=flat-square)]()
[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV3--Small-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flutter](https://img.shields.io/badge/Flutter-Dart%203.12+-02569B?style=flat-square&logo=flutter&logoColor=white)](https://flutter.dev/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5vl%3A7b-111827?style=flat-square)](https://ollama.com/)

</div>

---

## Overview

**NutriAI** is an end-to-end computer vision and AI assistant application designed to recognize Turkish dishes from food photos and provide trustworthy, Turkish-language nutrition guidance.

The project combines a **PyTorch MobileNetV3-Small** image classifier trained via transfer learning on 25 Turkish food classes with a local **Ollama (`qwen2.5vl:7b`)** vision-language model inside a deterministic **hybrid decision engine**, served through a **FastAPI** backend and consumed by a **Flutter** client.

> **Development Status:** NutriAI is **actively under development (`v0.1.0`)**. The core FastAPI backend, hybrid food recognition engine, 25-class MobileNetV3-Small training/OOD evaluation pipeline, Ollama AI nutrition chat, and Flutter client integration are implemented with automated tests. Production OOD threshold calibration and full nutritional value lookup are still in progress.

---

## Purpose & Problem Solved

General-purpose food classifiers often underperform on regional Turkish cuisine and suffer from **overconfident misclassifications** when presented with out-of-distribution (OOD) dishes or non-food images. Meanwhile, relying solely on cloud-hosted LLMs introduces latency, cost, and privacy concerns.

NutriAI addresses these challenges by:
- Training a lightweight, locally runnable **MobileNetV3-Small** classifier specifically on curated, deduplicated Turkish food classes.
- Evaluating **Out-of-Distribution (OOD)** scoring methods (MSP, Negative Entropy, and LogSumExp Free Energy) to distinguish known dishes from unseen foods.
- Combining **Ollama (`qwen2.5vl:7b`)** and **MobileNetV3-Small** in a deterministic sequential reconciliation engine (`hybrid_food_analyzer.py`) with configurable fallback and comparison modes (`hybrid`, `mobilenet_only`, `ollama_only`).
- Grounding the Turkish nutrition chatbot with a curated nutrition knowledge base, verified answers, and response validation rules.

---

## Key Features

- **Hybrid Food Recognition Engine:** Reconciles local Ollama VLM (`qwen2.5vl:7b`) outputs with the 25-class MobileNetV3-Small classifier using deterministic rules (`hybrid`, `mobilenet_only`, `ollama_only` modes).
- **Image Integrity & Security Validation:** Strict MIME type allowlist (`JPEG`, `PNG`, `WebP`), 10 MB size cap, and Pillow-based real format verification before inference.
- **25-Class Turkish Food Classifier:** Transfer-learned `MobileNetV3-Small` returning top-1 prediction, top-3 candidates, raw softmax confidence, and LogSumExp energy score.
- **OOD Detection Research Pipeline:** Reproducible scripts comparing MSP, Negative Softmax Entropy, and LogSumExp Energy Score across 600 Far-OOD and Near-OOD samples, plus hybrid calibration dataset pipelines.
- **AI Nutrition Assistant:** Local Ollama-powered Turkish nutrition chat backed by `nutrition_basics.md`, verified static answers, and output validation.
- **Cross-Platform Flutter Client:** Image selection (`image_picker`), FastAPI integration, recognition status & confidence metadata display, and chat interface.
- **Automated Test Suite:** Deterministic `pytest` tests for backend APIs/services/hybrid reconciliation and `flutter_test` suites for frontend logic.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Flutter, Dart (`^3.12.2`), `http`, `http_parser`, `image_picker` |
| **Backend** | Python `>=3.13`, FastAPI, Uvicorn, Pydantic / Pydantic Settings, Pillow, `httpx` |
| **Machine Learning** | PyTorch, `torchvision` (`MobileNetV3-Small`), Transfer Learning, OOD Scoring (MSP, Entropy, LogSumExp Energy) |
| **Local LLM / VLM** | Ollama (`qwen2.5vl:7b`) |
| **Testing** | `pytest`, `httpx`, `flutter_test` |

---

## System Architecture

```mermaid
flowchart LR
    U[User / Flutter Client] -->|POST /api/food/analyze| API[FastAPI Backend]
    U -->|POST /api/chat/send| API

    subgraph Backend [FastAPI Application]
        VAL[Image Validation\nMIME / 10MB / Pillow]
        HYB[Hybrid Decision Engine\nhybrid / mobilenet_only / ollama_only]
        MN[MobileNetV3-Small\n25-Class Local Classifier]
        CHAT[Nutrition Chat Service\nVerified Answers + Knowledge Base + Validator]
    end

    API --> VAL --> HYB
    HYB -->|Sequential VLM Check| OLL[Local Ollama\nqwen2.5vl:7b]
    HYB -->|25-Class Inference + Energy Score| MN
    API --> CHAT --> OLL
```

---

## Project Structure

```text
NutriAI/
├── backend/
│   ├── app/
│   │   ├── main.py                        # FastAPI app, lifespan model loader, CORS
│   │   ├── config.py                      # Pydantic Settings (.env)
│   │   ├── models/schemas.py              # Request/Response Pydantic contracts
│   │   ├── routers/
│   │   │   ├── food.py                    # POST /api/food/analyze
│   │   │   └── chat.py                    # POST /api/chat/send
│   │   ├── services/
│   │   │   ├── food_classifier.py         # MobileNetV3-Small inference service
│   │   │   ├── food_recognition.py        # Ollama VLM recognition client
│   │   │   ├── hybrid_food_analyzer.py    # Deterministic hybrid reconciliation engine
│   │   │   ├── chat_assistant.py          # Ollama nutrition chat orchestrator
│   │   │   ├── knowledge_service.py       # Nutrition knowledge base loader
│   │   │   ├── verified_answers.py        # Verified nutrition Q&A lookup
│   │   │   ├── response_validator.py      # Chat output safety/format validation
│   │   │   └── nutrition.py               # Nutrition metadata mapping
│   │   ├── knowledge/nutrition_basics.md  # Grounding knowledge base
│   │   └── utils/image_processing.py      # Pillow validation & preprocessing
│   ├── tests/                             # pytest backend test suite
│   ├── .env.example                       # Environment variable template
│   └── requirements.txt
├── frontend/
│   ├── lib/
│   │   ├── main.dart                      # Flutter application entry & UI
│   │   └── app/theme.dart                 # Application theme
│   ├── test/                              # Flutter widget & food analysis tests
│   └── pubspec.yaml
├── ml/
│   ├── prepare_25class_dataset.py         # Deduplication & SHA-256 leakage-free split
│   ├── train_25class.py                   # MobileNetV3-Small 25-class training
│   ├── evaluate_ood_25class.py            # OOD evaluation (MSP, Entropy, Energy)
│   ├── prepare_hybrid_calibration_split.py # Deterministic calibration split pipeline
│   └── ...                                # 15-class baseline, OOD & audit scripts
├── .gitignore
├── README.md
└── README.tr.md
```

> **Note on Excluded Artifacts:** Large datasets (`ml/data/`), trained model checkpoints (`ml/models/*.pt`), and experiment artifacts (`ml/outputs/`) are intentionally excluded from Git via `.gitignore` to keep the repository lightweight and respect third-party dataset licensing.

---

## Machine Learning & Model Performance

### Dataset & Leakage Prevention

- **Source Dataset:** `yunusserhat/TurkishFoods-25` (25 Turkish cuisine classes: `asure`, `baklava`, `biber_dolmasi`, `borek`, `cig_kofte`, `enginar`, `et_sote`, `gozleme`, `hamsi`, `hunkar_begendi`, `icli_kofte`, `ispanak`, `izmir_kofte`, `karniyarik`, `kebap`, `kisir`, `kuru_fasulye`, `lahmacun`, `lokum`, `manti`, `mucver`, `pirinc_pilavi`, `simit`, `taze_fasulye`, `yaprak_sarma`).
- **Cleaning Pipeline (`ml/prepare_25class_dataset.py`):** Removed **662** problematic images (53 intra-train duplicates, 1 intra-eval duplicate, 10 train→eval cross-split leaks, 591 legacy 15-class eval protection removals, and 7 label conflicts) with verified **SHA-256 disjointness**.
- **Clean Splits:** **8,507** training images and **1,145** validation images (the original test split was kept untouched).

### Classification Metrics (`MobileNetV3-Small`, Transfer Learning)

| Model Variant | Classes | Best Epoch | Val Accuracy | Macro F1 | Macro Precision | Macro Recall | Val Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV3-Small (25-class)** | 25 | 9 | **85.24%** | **85.18%** | **86.97%** | **84.23%** | `0.5620` |
| MobileNetV3-Small (15-class baseline)* | 15 | 13 | 87.72% | 87.87% | 87.97% | 88.09% | `0.4766` |

*\*The 15-class and 25-class models were evaluated on different class scopes and should not be compared directly as identical benchmarks.*

### Out-of-Distribution (OOD) Detection Evaluation (25-Class Model)

Evaluated on **1,145 In-Distribution (ID)** validation images vs. **600 OOD** images across 10 unseen food categories (**420 Far-OOD**: `french_fries`, `hamburger`, `hot_dog`, `pizza`, `sushi`, `tacos`, `waffles`; **180 Near-OOD**: `caesar_salad`, `lasagna`, `spaghetti_bolognese`):

| OOD Scoring Method | All OOD AUROC (600) | All OOD FPR@95TPR |
|---|---:|---:|
| **LogSumExp Energy Score (`-Free Energy, T=1`)** | **88.87%** | **60.50%** |
| Negative Softmax Entropy (`-Entropy`) | 85.19% | 66.83% |
| Maximum Softmax Probability (`MSP`) | 83.55% | 71.17% |

> **Calibration Note:** In production (`backend/app/config.py`), `HYBRID_OOD_ENERGY_THRESHOLD` defaults to `None` so no arbitrary threshold is enforced until the hybrid calibration pipeline is finalized.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Returns API status message and version (`0.1.0`) |
| `GET` | `/health` | Health check endpoint (`{"status": "healthy"}`) |
| `POST` | `/api/food/analyze` | Accepts multipart `image` (`JPEG`/`PNG`/`WebP`, max 10 MB) and returns `FoodAnalysisResponse` (`status`, `source`, `food_name`, `display_name`, `confidence`, `energy_score`, `top3_predictions`, nutrition fields, `message`) |
| `POST` | `/api/chat/send` | Accepts `ChatRequest` (`message`, `history`) and returns Turkish nutrition assistant `ChatResponse` |

---

## Installation & Running

### Prerequisites

- **Python 3.13+**
- **Flutter SDK** (Dart `^3.12.2`)
- **Ollama** installed locally with `qwen2.5vl:7b` pulled (for VLM & AI chat features)

### 1. Backend Setup

```bash
cd backend
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

> To enable local MobileNetV3-Small inference, install PyTorch/torchvision in the environment and place the trained checkpoint at `ml/models/mobilenetv3_small_25class.pt` (trained via `ml/train_25class.py`). If the checkpoint is absent, `hybrid` mode gracefully falls back to Ollama.

Run the FastAPI server:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Run backend tests:

```bash
pytest
```

### 2. Local Ollama Setup

```bash
ollama pull qwen2.5vl:7b
ollama serve
```

### 3. Frontend Setup (Flutter)

```bash
cd frontend
flutter pub get
flutter run -d chrome
```

Run Flutter tests:

```bash
flutter test
```

---

## Roadmap & Future Improvements

- Complete hybrid OOD energy threshold calibration using the deterministic calibration split (`ml/prepare_hybrid_calibration_split.py`).
- Integrate verified macro/micronutrient lookup tables for all recognized dishes (replacing placeholder nutrition fields).
- Expand Turkish cuisine class coverage and add portion-size estimation.
- Add containerization (Docker Compose) and CI workflows for automated testing.
