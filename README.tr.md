<div align="center">

# NutriAI

**Hibrit Türk Mutfağı Yemek Tanıma ve Yapay Zekâ Destekli Beslenme Asistanı**

[![English](https://img.shields.io/badge/Language-English-1f6feb?style=for-the-badge)](README.md)
[![Türkçe](https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-e11d48?style=for-the-badge)](README.tr.md)

[![Durum](https://img.shields.io/badge/Durum-Geli%C5%9Ftirme%20A%C5%9Famas%C4%B1nda%20(v0.1.0)-f59e0b?style=flat-square)]()
[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV3--Small-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flutter](https://img.shields.io/badge/Flutter-Dart%203.12+-02569B?style=flat-square&logo=flutter&logoColor=white)](https://flutter.dev/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5vl%3A7b-111827?style=flat-square)](https://ollama.com/)

</div>

---

## Proje Hakkında

**NutriAI**, yemek fotoğraflarından Türk mutfağına özgü yemekleri tanımak ve kullanıcılara güvenilir, Türkçe beslenme rehberliği sunmak amacıyla geliştirilen uçtan uca bir bilgisayarlı görü ve yapay zekâ asistanı uygulamasıdır.

Proje; 25 Türk yemeği sınıfı üzerinde transfer öğrenme (transfer learning) ile eğitilmiş **PyTorch MobileNetV3-Small** sınıflandırıcısını, yerel **Ollama (`qwen2.5vl:7b`)** görsel-dil modeliyle deterministik bir **hibrit karar motorunda** birleştirir. Sistem **FastAPI** backend üzerinden servis edilir ve **Flutter** istemcisi aracılığıyla kullanılır.

> **Geliştirme Durumu:** NutriAI **hâlen aktif geliştirme aşamasındadır (`v0.1.0`)**. FastAPI backend servisi, hibrit yemek tanıma karar motoru, 25 sınıflı MobileNetV3-Small eğitim/OOD değerlendirme hattı, Ollama tabanlı Türkçe beslenme sohbeti ve Flutter istemci entegrasyonu otomatik testlerle birlikte uygulanmıştır. Üretim OOD eşiği kalibrasyonu ve kapsamlı besin değeri entegrasyonu devam etmektedir.

---

## Projenin Amacı ve Çözülen Problem

Genel amaçlı yemek sınıflandırıcıları yerel Türk yemeklerinde düşük başarı gösterebilmekte ve eğitim dağılımı dışındaki (OOD) yemekler veya yemek dışı görseller karşısında aşırı güvenli (overconfident) yanlış tahminler üretebilmektedir. Yalnızca bulut tabanlı büyük modellere bağlı kalmak ise gecikme, maliyet ve gizlilik sorunları doğurur.

NutriAI bu problemlere şu yaklaşımlarla çözüm sunar:
- Temizlenmiş ve yinelenen/sızıntılı örneklerden arındırılmış 25 Türk yemeği sınıfı üzerinde hafif ve yerel çalışabilen **MobileNetV3-Small** sınıflandırıcısı eğitir.
- Bilinen yemeklerle dağılım dışı (OOD) görselleri ayırt edebilmek için **MSP, Negatif Softmax Entropisi ve LogSumExp Enerji Skoru** yöntemlerini deneysel olarak karşılaştırır.
- **Ollama (`qwen2.5vl:7b`)** ve **MobileNetV3-Small** çıktılarını deterministik bir sıralı karar motorunda (`hybrid_food_analyzer.py`) uzlaştırır; `hybrid`, `mobilenet_only` ve `ollama_only` çalışma modlarını destekler.
- Türkçe beslenme sohbet asistanını kaynaklı bilgi bankası (`nutrition_basics.md`), doğrulanmış yanıtlar ve yanıt doğrulama kurallarıyla sınırlandırır.

---

## Temel Özellikler

- **Hibrit Yemek Tanıma Karar Motoru:** Yerel Ollama VLM (`qwen2.5vl:7b`) ile 25 sınıflı MobileNetV3-Small çıktılarını deterministik kurallarla birleştirir (`hybrid`, `mobilenet_only`, `ollama_only`).
- **Görsel Bütünlük ve Güvenlik Doğrulaması:** İzin verilen MIME türleri (`JPEG`, `PNG`, `WebP`), maksimum 10 MB boyut sınırı ve Pillow tabanlı gerçek format doğrulaması.
- **25 Sınıflı Türk Yemeği Sınıflandırıcısı:** Transfer öğrenme ile eğitilmiş `MobileNetV3-Small` üzerinden en olası sınıf, ilk 3 tahmin (`top3_predictions`), ham softmax güven skoru ve LogSumExp enerji skoru üretimi.
- **OOD Tespiti Araştırma Hattı:** 600 Uzak-OOD ve Yakın-OOD örneği üzerinde MSP, Negatif Entropi ve LogSumExp Enerji Skoru değerlendirmesi ile deterministik hibrit kalibrasyon veri ayrımı.
- **Yapay Zekâ Destekli Beslenme Asistanı:** Yerel Ollama modeli, beslenme bilgi bankası, doğrulanmış hazır yanıtlar ve yanıt denetleyicisi ile Türkçe sohbet.
- **Flutter İstemcisi:** Görsel seçimi (`image_picker`), FastAPI bağlantısı, tanıma durumu/kaynak/güven meta verilerinin gösterimi ve sohbet arayüzü.
- **Otomatik Test Altyapısı:** Backend API/servis/hibrit motor için `pytest`, Flutter tarafı için `flutter_test` testleri.

---

## Kullanılan Teknolojiler

| Katman | Teknolojiler |
|---|---|
| **Frontend** | Flutter, Dart (`^3.12.2`), `http`, `http_parser`, `image_picker` |
| **Backend** | Python `>=3.13`, FastAPI, Uvicorn, Pydantic / Pydantic Settings, Pillow, `httpx` |
| **Makine Öğrenmesi** | PyTorch, `torchvision` (`MobileNetV3-Small`), Transfer Learning, OOD Skorlama (MSP, Entropi, LogSumExp Enerji) |
| **Yerel LLM / VLM** | Ollama (`qwen2.5vl:7b`) |
| **Test** | `pytest`, `httpx`, `flutter_test` |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    U[Kullanıcı / Flutter İstemcisi] -->|POST /api/food/analyze| API[FastAPI Backend]
    U -->|POST /api/chat/send| API

    subgraph Backend [FastAPI Uygulaması]
        VAL[Görsel Doğrulama\nMIME / 10MB / Pillow]
        HYB[Hibrit Karar Motoru\nhybrid / mobilenet_only / ollama_only]
        MN[MobileNetV3-Small\n25 Sınıflı Yerel Model]
        CHAT[Beslenme Sohbet Servisi\nDoğrulanmış Yanıt + Bilgi Bankası + Denetleyici]
    end

    API --> VAL --> HYB
    HYB -->|Sıralı VLM Kontrolü| OLL[Yerel Ollama\nqwen2.5vl:7b]
    HYB -->|25 Sınıf Çıkarımı + Enerji Skoru| MN
    API --> CHAT --> OLL
```

---

## Proje Klasör Yapısı

```text
NutriAI/
├── backend/
│   ├── app/
│   │   ├── main.py                        # FastAPI uygulaması, lifespan model yükleyici, CORS
│   │   ├── config.py                      # Pydantic Settings (.env)
│   │   ├── models/schemas.py              # İstek/Yanıt Pydantic şemaları
│   │   ├── routers/
│   │   │   ├── food.py                    # POST /api/food/analyze
│   │   │   └── chat.py                    # POST /api/chat/send
│   │   ├── services/
│   │   │   ├── food_classifier.py         # MobileNetV3-Small çıkarım servisi
│   │   │   ├── food_recognition.py        # Ollama VLM tanıma istemcisi
│   │   │   ├── hybrid_food_analyzer.py    # Deterministik hibrit karar motoru
│   │   │   ├── chat_assistant.py          # Ollama beslenme sohbet orkestrasyonu
│   │   │   ├── knowledge_service.py       # Beslenme bilgi bankası yükleyici
│   │   │   ├── verified_answers.py        # Doğrulanmış hazır yanıtlar
│   │   │   ├── response_validator.py      # Sohbet yanıtı güvenlik/biçim denetimi
│   │   │   └── nutrition.py               # Besin bilgisi eşleme servisi
│   │   ├── knowledge/nutrition_basics.md  # Beslenme bilgi bankası
│   │   └── utils/image_processing.py      # Pillow doğrulama ve ön işleme
│   ├── tests/                             # pytest backend testleri
│   ├── .env.example                       # Ortam değişkeni şablonu
│   └── requirements.txt
├── frontend/
│   ├── lib/
│   │   ├── main.dart                      # Flutter uygulama girişi ve arayüz
│   │   └── app/theme.dart                 # Uygulama teması
│   ├── test/                              # Flutter widget ve yemek analizi testleri
│   └── pubspec.yaml
├── ml/
│   ├── prepare_25class_dataset.py         # Yinelenen ve sızıntılı görsel temizliği
│   ├── train_25class.py                   # 25 sınıflı MobileNetV3-Small eğitimi
│   ├── evaluate_ood_25class.py            # OOD değerlendirme (MSP, Entropi, Enerji)
│   ├── prepare_hybrid_calibration_split.py # Deterministik kalibrasyon ayrımı
│   └── ...                                # 15 sınıflı temel model, OOD ve denetim betikleri
├── .gitignore
├── README.md
└── README.tr.md
```

> **Hariç Tutulan Dosyalar Hakkında:** Büyük veri setleri (`ml/data/`), eğitilmiş model ağırlıkları (`ml/models/*.pt`) ve deney çıktıları (`ml/outputs/`), depo boyutunu korumak ve üçüncü parti veri seti lisanslarına uymak amacıyla `.gitignore` ile bilinçli olarak Git dışında bırakılmıştır.

---

## Yapay Zekâ, Veri Seti ve Model Performansı

### Veri Seti ve Sızıntı Önleme

- **Kaynak Veri Seti:** `yunusserhat/TurkishFoods-25` (25 Türk yemeği sınıfı: `asure`, `baklava`, `biber_dolmasi`, `borek`, `cig_kofte`, `enginar`, `et_sote`, `gozleme`, `hamsi`, `hunkar_begendi`, `icli_kofte`, `ispanak`, `izmir_kofte`, `karniyarik`, `kebap`, `kisir`, `kuru_fasulye`, `lahmacun`, `lokum`, `manti`, `mucver`, `pirinc_pilavi`, `simit`, `taze_fasulye`, `yaprak_sarma`).
- **Temizleme Hattı (`ml/prepare_25class_dataset.py`):** **662** sorunlu örnek (53 eğitim içi tekrar, 1 doğrulama içi tekrar, 10 eğitim→doğrulama sızıntısı, 591 eski 15 sınıf doğrulama koruma çıkarımı, 7 etiket çakışması) **SHA-256 ayrıklığı** doğrulanarak çıkarılmıştır.
- **Temiz Veri Bölünmesi:** **8.507** eğitim ve **1.145** doğrulama görseli (orijinal test kümesine dokunulmamıştır).

### Sınıflandırma Metrikleri (`MobileNetV3-Small`, Transfer Learning)

| Model | Sınıf Sayısı | En İyi Epoch | Doğrulama Doğruluğu | Makro F1 | Makro Kesinlik | Makro Duyarlılık | Doğrulama Kaybı |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV3-Small (25 sınıf)** | 25 | 9 | **%85,24** | **%85,18** | **%86,97** | **%84,23** | `0.5620` |
| MobileNetV3-Small (15 sınıf temel)* | 15 | 13 | %87,72 | %87,87 | %87,97 | %88,09 | `0.4766` |

*\*15 sınıflı ve 25 sınıflı modeller farklı veri/sınıf kapsamlarında değerlendirildiği için doğrudan karşılaştırılmamalıdır.*

### Dağılım Dışı (OOD) Tespiti Değerlendirmesi (25 Sınıflı Model)

**1.145 Dağılım İçi (ID)** doğrulama görseli ile 10 farklı kategoriden **600 OOD** görseli (**420 Uzak-OOD**: `french_fries`, `hamburger`, `hot_dog`, `pizza`, `sushi`, `tacos`, `waffles`; **180 Yakın-OOD**: `caesar_salad`, `lasagna`, `spaghetti_bolognese`) üzerinde değerlendirilmiştir:

| OOD Skorlama Yöntemi | Tüm OOD AUROC (600) | Tüm OOD FPR@95TPR |
|---|---:|---:|
| **LogSumExp Enerji Skoru (`-Free Energy, T=1`)** | **%88,87** | **%60,50** |
| Negatif Softmax Entropisi (`-Entropy`) | %85,19 | %66,83 |
| Maximum Softmax Probability (`MSP`) | %83,55 | %71,17 |

> **Kalibrasyon Notu:** Üretim yapılandırmasında (`backend/app/config.py`) `HYBRID_OOD_ENERGY_THRESHOLD` varsayılan olarak `None` tanımlıdır; hibrit kalibrasyon çalışması tamamlanana kadar keyfi bir eşik uygulanmaz.

---

## API Endpoint Bilgileri

| Metot | Endpoint | Açıklama |
|---|---|---|
| `GET` | `/` | API çalışma durumu ve sürüm (`0.1.0`) bilgisini döndürür |
| `GET` | `/health` | Sağlık kontrolü (`{"status": "healthy"}`) |
| `POST` | `/api/food/analyze` | Multipart `image` (`JPEG`/`PNG`/`WebP`, maks. 10 MB) alır ve `FoodAnalysisResponse` döndürür (`status`, `source`, `food_name`, `display_name`, `confidence`, `energy_score`, `top3_predictions`, besin alanları, `message`) |
| `POST` | `/api/chat/send` | `ChatRequest` (`message`, `history`) alır ve Türkçe beslenme asistanı yanıtı (`ChatResponse`) döndürür |

---

## Kurulum ve Çalıştırma

### Gereksinimler

- **Python 3.13+**
- **Flutter SDK** (Dart `^3.12.2`)
- **Ollama** (yerel olarak kurulu ve `qwen2.5vl:7b` modeli indirilmiş)

### 1. Backend Kurulumu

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

> Yerel MobileNetV3-Small çıkarımı için ortamda PyTorch/torchvision kurulu olmalı ve eğitilmiş ağırlık dosyası `ml/models/mobilenetv3_small_25class.pt` yolunda bulunmalıdır (`ml/train_25class.py` ile üretilebilir). Model dosyası yoksa `hybrid` mod güvenli şekilde Ollama fallback ile çalışır.

FastAPI sunucusunu başlatma:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend testlerini çalıştırma:

```bash
pytest
```

### 2. Yerel Ollama Kurulumu

```bash
ollama pull qwen2.5vl:7b
ollama serve
```

### 3. Frontend Kurulumu (Flutter)

```bash
cd frontend
flutter pub get
flutter run -d chrome
```

Flutter testlerini çalıştırma:

```bash
flutter test
```

---

## Gelecekte Yapılabilecek Geliştirmeler

- Deterministik kalibrasyon bölünmesi (`ml/prepare_hybrid_calibration_split.py`) kullanılarak üretim OOD enerji eşiğinin kalibre edilmesi.
- Tanınan yemekler için doğrulanmış makro ve mikro besin değeri veri tabanının entegre edilmesi.
- Türk mutfağı sınıf sayısının artırılması ve porsiyon tahmini eklenmesi.
- Docker Compose ve otomatik CI test hatlarının eklenmesi.
