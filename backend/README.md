# NutriAI backend

FastAPI backend'i yerel yemek analizi, besin kataloğu ve hesaplaması ile sohbet API'sini sunar. Güncel kurulum, model dosyası, API ve test bilgileri için [Türkçe proje README'sine](../README.tr.md) bakın.

Varsayılan analiz modu `hybrid`, hibrit politika `raw_90`'dır. MobileNet checkpoint'i Git dışında `ml/models/mobilenetv3_small_25class.pt` altında beklenir; Ollama görsel ve sohbet modeli `qwen2.5vl:7b` için yerel sunucu gerekir. Checkpoint eksikliğinde geri dönüş davranışı ve performans sınırlamaları ana README'de açıklanır.

| Yöntem | Yol | Amaç |
|---|---|---|
| GET | `/health` | Süreç sağlık yanıtı; model kullanılabilirliğini doğrulamaz |
| POST | `/api/food/analyze` | Multipart görsel analizi |
| GET | `/api/food/catalog` | Yerel katalog ve profil bilgileri |
| POST | `/api/food/nutrition/calculate` | Kullanıcı onaylı gramaj hesabı |
| POST | `/api/chat/send` | Sınırlı geçmişle Türkçe sohbet |

API şeması çalışan yerel sunucuda [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) adresindedir. Web CORS ayarları localhost ve 127.0.0.1 geliştirme origin'leri içindir. İstemci adresleri şu anda loopback kullandığından Android cihazın ayrı bir bilgisayardaki backend'e erişimi ayrıca yapılandırılmalıdır.

Besin değerlerinin kaynakları ve tarif sınırları [NUTRITION_SOURCES.md](app/data/NUTRITION_SOURCES.md) dosyasında, bağımsız değerlendirme sonuçları [INDEPENDENT_RESULTS.md](../ml/INDEPENDENT_RESULTS.md) dosyasındadır. Sohbetin doğrulanmamış genel açıklamaları kaynaklı kanıt sayılmamalıdır.
