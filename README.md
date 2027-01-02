# NutriAI

**Local hybrid food recognition and Turkish nutrition assistant** · [Türkçe](README.tr.md)

NutriAI is a student project combining photo analysis, a sourced nutrition catalogue, user-entered meal records and a Turkish-language assistant. Recognition and nutrition values are estimates, not medical diagnoses, treatment or personalized dietary advice.

## Features and limitations

- **Recognition:** A local Ollama `qwen2.5vl:7b` vision-language model and a MobileNetV3-Small classifier trained on 25 Turkish food classes feed a deterministic hybrid decision. Results can be `predicted`, `uncertain`, `not_food`, or `error`. A valid unverified Ollama candidate can be shown separately from an uncertain final decision. Model scores are not guaranteed probabilities of correctness.
- **Nutrition catalogue:** Version **1.3.0** has 91 foods and 89 verified reference profiles; 17 foods have no profile. Profiles describe particular preparation variants. The anchovy profile is specifically canned European anchovy in oil, drained, and must not be generalized to fried or fresh fish. See [sources and scope](backend/app/data/NUTRITION_SOURCES.md).
- **Portions:** The user explicitly chooses a food, verified profile and weight in grams. The backend scales the 100 g ready-to-eat edible reference. A photograph does not measure portion weight, and missing catalogue values are not invented.
- **Manual meals:** Users may enter packaging values with a gram, millilitre or explicitly sized portion reference. Units are not converted using an assumed density. Missing nutrients remain null and real zeros stay zero. Entries are marked as user-entered and saved only after confirmation.
- **Local profile and history:** Flutter stores the optional profile, user-provided goals and confirmed meals locally using `shared_preferences`. Daily totals use saved meal snapshots; missing nutrients remain missing or produce a clearly marked partial total. Profile and history deletion are separate. Local storage does not guarantee encryption, browser data clearing can erase it, and cross-tab concurrent writes are not guaranteed.
- **Assistant:** Safety routing and catalogue calculations run first. Answers supported by the local knowledge bank include source information. For some low-risk unmatched questions, the local model may provide a clearly labelled **unverified** general explanation; other questions are declined or require clarification. Neither model output nor filters guarantee correctness or safety. Chat is held in memory and can be cleared; profile goals and meal history are not automatically sent to chat.

## Architecture

Flutter/Dart with Material 3 and Turkish localization communicates with a Python/FastAPI backend. Pillow validates images, PyTorch/torchvision runs MobileNet, and local Ollama serves the vision-language and chat model. The backend also serves a versioned JSON nutrition catalogue and selects information from a local knowledge bank. Profile and meal storage stays on the client.

In hybrid mode Ollama runs first. Its `uncertain`, `not_food`, invalid or error outcome can return without MobileNet inference. A missing MobileNet checkpoint can lead to an Ollama-only fallback; a MobileNet runtime error is not silently reported as a successful hybrid decision.

The default hybrid policy is **raw_90**, with raw MSP threshold `0.90`, raw LogSumExp energy threshold `4.639540178681511`, and frozen label rules `4C.2-v1`. Temperature scaling (`T=1.3337359826`) was evaluated but is not substituted for raw MSP in this production decision. `mobilenet_only`, `ollama_only` and the `legacy` policy are available for comparison. `HYBRID_OOD_ENERGY_THRESHOLD` is an optional legacy setting, not the raw_90 threshold.

## Independent evaluation

The pre-specified, overlap-filtered independent cohort contains 1,078 in-distribution (ID) food images and 493 non-food images. These are results of the recorded historical protocol, not an independent evaluation of subsequent catalogue or interface additions:

| Metric | Result |
|---|---:|
| MobileNet ID Top-1 | 894/1,078 (82.93%) |
| MobileNet ID Top-3 | 1,017/1,078 (94.34%) |
| MobileNet ID macro F1 | 82.69% |
| raw_90 correct ID food recognition | 479/1,078 (44.43%) |
| raw_90 accepted food prediction accuracy | 479/513 (93.37%) |
| raw_90 food prediction coverage | 513/1,571 (32.65%) |
| raw_90 non-food false acceptance | 1/493 (0.20%) |

Accuracy among accepted predictions is not accuracy across all ID images. Filtering conservatively excluded 76 images, and there is **no independent OOD food cohort**. Label matching, unverified names and class distribution limit interpretation. See the full [independent results and denominators](ml/INDEPENDENT_RESULTS.md).

The drawing verifier and alternative decision rules remain experiments, not production behavior. Success on obvious drawings did not generalize to photorealistic synthetic images. See [recognition experiments](ml/RECOGNITION_EXPERIMENTS.md) and the [24.4](ml/CHAT_RAG_EXPERIMENT.md) and [24.5](ml/CHAT_HYBRID_EXPERIMENT.md) assistant experiment reports.

## Installation and local use

These commands are for Windows PowerShell from the repository root. Requirements are Python 3.13+, Flutter SDK with Dart `^3.12.2`, and local Ollama. Installation may need internet access. For a GPU-specific PyTorch build, follow the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip install torch torchvision
```

The trained checkpoint is not in Git. Place an authorized copy at `ml/models/mobilenetv3_small_25class.pt`. Without it, hybrid analysis may use the Ollama fallback and the reported hybrid performance does not apply. Datasets and prediction caches are also excluded from Git; check their access and licensing separately.

Use `ollama list` to check for `qwen2.5vl:7b`. If absent, `ollama pull qwen2.5vl:7b` downloads it; start `ollama serve` in a separate terminal if the server is not running. Both the model and backend use local loopback addresses.

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
flutter pub get
flutter run -d chrome --web-port 7358
```

Alternatively, run `flutter build web`, enter `build\web` and serve it with `python -m http.server 7358 --bind 127.0.0.1`. API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). `/health` reports process health; it does not itself prove that models or Ollama are available.

The Flutter API address is currently hard-coded to `127.0.0.1:8000`. On an Android device this means the device itself, not the development computer. Do not assume a phone can reach a separate backend without further network configuration and real-device verification.

## API and tests

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend process health response |
| POST | `/api/food/analyze` | Photo analysis using multipart `image` |
| GET | `/api/food/catalog` | Foods, profiles and source metadata |
| POST | `/api/food/nutrition/calculate` | Confirmed profile and gram-based calculation |
| POST | `/api/chat/send` | Chat message and bounded history |

```powershell
# From the repository root
cd backend
..\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests
cd ..\frontend
flutter test --no-pub
dart analyze --fatal-infos
```

Latest verified results: **480/480 backend tests** in this documentation pass; **358/358 Flutter tests** in the preceding mobile check. Flutter was not rerun in this documentation pass. Tests do not establish real-device, clinical or general model performance.
