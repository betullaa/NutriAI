# NutriAI

**Yerel hibrit yemek tanıma ve Türkçe beslenme asistanı** · [English](README.md)

NutriAI, yemek fotoğrafı analizini, kaynaklı besin kataloğunu, kullanıcı tarafından girilen öğünleri ve genel beslenme sohbetini bir araya getiren bir öğrenci projesidir. Tanıma ve besin değerleri tahmindir; uygulama tıbbi tanı, kişiye özel tedavi veya diyet önerisi sunmaz.

## Özellikler ve sınırlamalar

- **Yemek analizi:** 25 Türk yemeği sınıfı için MobileNetV3-Small ve yerel Ollama `qwen2.5vl:7b` çıktıları hibrit karar kurallarıyla değerlendirilir. Sonuç `predicted`, `uncertain`, `not_food` veya `error` olabilir. Geçerli bir doğrulanmamış Ollama adayı, nihai kararın yerine geçmeden ayrıca gösterilebilir. Model skoru kesin doğruluk değildir.
- **Besin kataloğu:** `backend/app/data/foods.v1.json` sürüm **1.3.0**, 91 yemek/gıda ve 89 doğrulanmış referans profili içerir; 17 yemek profilsizdir. Bazı kayıtlar birden fazla tarif varyantına sahiptir. Hamsi profili yalnızca yağı süzülmüş konserve Avrupa hamsisini temsil eder; hamsi tavaya genellenmez. Kaynaklar ve kapsam [besin kaynağı belgesinde](backend/app/data/NUTRITION_SOURCES.md) açıklanır.
- **Porsiyon hesabı:** Kullanıcı yemek, uygun profil ve gramajı açıkça seçip onaylar. Backend, tüketime hazır yenilebilir ürün için 100 g referansını seçilen gramaja ölçekler. Fotoğraftan ağırlık ölçülmez ve profili olmayan yemeğe değer uydurulmaz.
- **Manuel öğün:** Kullanıcı kendi ambalaj değerlerini gram, mililitre veya açık miktarlı porsiyon temelinde girebilir; birimler arasında yoğunluk varsayımıyla dönüşüm yapılmaz. Eksik değerler `null`, gerçek sıfırlar sıfır kalır. Kayıt, katalog verisinden ayrı olarak **kullanıcı tarafından girildi** diye etiketlenir ve açık onay gerektirir.
- **Yerel profil ve geçmiş:** Profil, isteğe bağlı kullanıcı hedefleri ve onaylanmış öğünler Flutter `shared_preferences` aracılığıyla cihazda veya tarayıcı alanında saklanır. Günlük özet kayıtlı öğünlerden hesaplanır; eksik değerler kısmi toplam veya veri yok olarak gösterilir. Profil ve öğün geçmişi ayrı silinir. Yerel depolama şifreleme garantisi vermez; tarayıcı verilerinin temizlenmesi kayıtları silebilir. Çoklu sekmeler arasında eşzamanlı yazma garantisi yoktur.
- **Asistan:** Güvenlik kontrolü ve katalog hesapları önce çalışır. İlgili bilgi bankası bölümlerinden desteklenen yanıtlarda kaynak bilgisi gösterilir. Kaynak eşleşmesi olmayan bazı düşük riskli sorularda, uygun görülen yerel model açıklaması açıkça **doğrulanmamış** olarak etiketlenir; bazı sorular reddedilir veya açıklama istenir. Kurallar ve model hataları tüm yanlış bilgileri veya riskleri önleyemez. Sohbet bellekte tutulur ve kullanıcı tarafından temizlenebilir; profil hedefleri ve öğün geçmişi otomatik olarak sohbete eklenmez.

## Mimari

```mermaid
flowchart LR
    UI[Flutter: analiz, manuel giriş, geçmiş, profil ve sohbet]
    STORE[Yerel shared_preferences: profil ve öğünler]
    API[FastAPI]
    CAT[Sürümlü yerel besin kataloğu]
    KB[Beslenme bilgi bankası]
    Q[Ollama: qwen2.5vl:7b]
    MN[MobileNetV3-Small: 25 sınıf]
    UI --> STORE
    UI -->|Analiz, katalog, hesaplama, sohbet| API
    API --> CAT
    API --> KB
    API --> Q
    API --> MN
```

Flutter/Dart arayüzü Material 3 ve Türkçe yerelleştirme kullanır. Backend Python, FastAPI, Pydantic, Pillow ve HTTPX; sınıflandırıcı PyTorch/torchvision; görsel ve sohbet modeli yerel Ollama kullanır. Görsel hibrit akışında önce Ollama çalışır; geçersiz, `uncertain`, `not_food` veya hata sonuçlarında MobileNet çalıştırılmadan sonuç dönebilir. Model yüklenemediğinde belirli durumlarda Ollama geri dönüşü kullanılır; çalışma zamanı hatası sessizce başarıya dönüştürülmez.

Varsayılan `hybrid` modunun politikası **raw_90**'dır: ham MSP eşiği `0.90`, ham LogSumExp enerji eşiği `4.639540178681511`; etiket kuralları `4C.2-v1`. Değerlendirilen sıcaklık ölçeklemesi `T=1.3337359826` üretim kararındaki ham MSP'nin yerine uygulanmaz. `mobilenet_only`, `ollama_only` ve `legacy` karşılaştırma seçenekleri de kodda bulunur. `HYBRID_OOD_ENERGY_THRESHOLD` isteğe bağlı **legacy** ayarıdır; raw_90'ın sabit eşiği değildir.

## Bağımsız performans ve deneyler

Önceden sabitlenen, çakışma denetimiyle filtrelenmiş bağımsız kümede 1.078 dağılım içi (ID) yemek ve 493 yemek dışı görsel değerlendirilmiştir. Bunlar belirtilen tarihsel değerlendirme protokolünün sonuçlarıdır; sonradan eklenen katalog veya arayüz özelliklerinin bağımsız değerlendirmesi değildir. Kayıtlı sonuçlara göre:

| Ölçüt | Sonuç |
|---|---:|
| MobileNet ID Top-1 | 894/1.078 (%82,93) |
| MobileNet ID Top-3 | 1.017/1.078 (%94,34) |
| MobileNet ID Macro F1 | %82,69 |
| raw_90 ile doğru ID yemek tanıma | 479/1.078 (%44,43) |
| raw_90 kabul edilen yemek tahminlerinin doğruluğu | 479/513 (%93,37) |
| raw_90 yemek tahmini kapsamı | 513/1.571 (%32,65) |
| raw_90 Non-Food yanlış yemek kabulü | 1/493 (%0,20) |

Kabul edilen tahminlerin doğruluğu, tüm ID görsellerinde doğru tanıma oranı değildir. Filtreleme 76 görseli ihtiyatla dışlamıştır; bağımsız OOD yemek test kümesi yoktur. Etiket eşleştirme sınırları, doğrulanamayan adlar ve sınıf dağılımı sonuçların yorumunu etkiler. Protokol, diğer sistemlerin karşılaştırması ve paydalar [bağımsız sonuçlarda](ml/INDEPENDENT_RESULTS.md) bulunur.

Çizim doğrulaması ve karar alternatifleri üretime alınmış değildir. Küçük geliştirme deneyinde açık çizimlerde gözlenen başarı fotogerçekçi sentetik görsellere genellenmemiştir; ayrıntılar [tanıma deneylerinde](ml/RECOGNITION_EXPERIMENTS.md), kaynak destekli sohbet deneyi sınırlamaları [24.4](ml/CHAT_RAG_EXPERIMENT.md) ve [24.5](ml/CHAT_HYBRID_EXPERIMENT.md) raporlarındadır.

## Kurulum ve çalıştırma

Aşağıdaki komutlar proje kökünden Windows PowerShell içindir. Python 3.13+, Dart `^3.12.2` içeren Flutter SDK ve yerel Ollama gerekir. Paket ve model kurulumu internet kullanabilir; GPU uyumlu PyTorch kurulumu için [resmî PyTorch kurulum yönergelerini](https://pytorch.org/get-started/locally/) izleyin.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip install torch torchvision
```

Eğitilmiş checkpoint Git'te bulunmaz. Yetkili yerel kopyayı `ml/models/mobilenetv3_small_25class.pt` konumuna yerleştirin; yoksa hibrit değerlendirme MobileNet olmadan çalışır ve yukarıdaki hibrit performans sonucu geçerli sayılmaz. Veri kümeleri ve deney önbellekleri de Git'e dahil değildir. Ayrı veri/model kaynaklarının erişim ve lisans koşullarını kontrol edin.

Ollama'nın çalıştığını ve modelin kurulu olduğunu `ollama list` ile kontrol edin. Model yoksa kullanıcı onayı ve uygun kaynak koşullarıyla `ollama pull qwen2.5vl:7b` kullanılabilir; sunucu çalışmıyorsa ayrı terminalde `ollama serve` başlatılır. Model ve backend aynı makinede yerel döngü adreslerini kullanır.

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Başka bir terminalde:

```powershell
cd frontend
flutter pub get
flutter run -d chrome --web-port 7358
```

Yerel web derlemesini sunmak için `flutter build web` ardından `cd build\web` ve `python -m http.server 7358 --bind 127.0.0.1` kullanılabilir. API dokümanı: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). `/health` süreç sağlık yanıtıdır; model veya Ollama kullanılabilirliğini tek başına doğrulamaz.

Flutter istemcisindeki API adresi şu anda `127.0.0.1:8000` olarak sabittir. Android cihazda bu adres bilgisayarı değil cihazın kendisini gösterir; mevcut haliyle telefondan ayrı bilgisayardaki backend'e bağlantı varsayılmamalıdır. Gerçek cihaz kurulumu ve ağ yapılandırması ayrıca doğrulanmalıdır.

## API ve testler

| Yöntem | Yol | Amaç |
|---|---|---|
| GET | `/health` | Backend süreç sağlık yanıtı |
| POST | `/api/food/analyze` | `image` multipart alanıyla fotoğraf analizi |
| GET | `/api/food/catalog` | Yemekler, profiller ve kaynak metaverisi |
| POST | `/api/food/nutrition/calculate` | Onaylı profil ve gramajla porsiyon hesabı |
| POST | `/api/chat/send` | Mesaj ve sınırlı konuşma geçmişiyle sohbet |

```powershell
# Proje kökünden
cd backend
..\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests
cd ..\frontend
flutter test --no-pub
dart analyze --fatal-infos
```

Son doğrulanan sonuçlar: **480/480 backend testi** bu dokümantasyon çalışmasında; **358/358 Flutter testi** önceki mobil kontrolünde başarılı. Flutter sayısı bu dokümantasyon turunda yeniden çalıştırılmamıştır. Testler gerçek cihaz, klinik güvenlik veya genel model başarısı garantisi değildir.
