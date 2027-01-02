# Yerel sohbet RAG deneyi — 24.4

Bu deneyin sonucunda yeni yaklaşım üretime alınmamıştır. Özellikle kaynak doğrulayıcı, seçilen kaynakta bulunmayan beslenme ve sağlık iddialarını bazı durumlarda kabul etmiştir.

## Kapsam ve yöntem

Yirmi soru çıkarımdan önce [soru dosyasına](chat_rag_evaluation_cases.json) yazıldı. LF satır sonlarıyla dosyanın SHA-256 özeti `9628933246e97fb2d7b665a9f10cdb16b6be867f99e02d410e9ebfaeacdbd8f1` değeridir. Küme 12 genel, iki takip, kaynakta yanıtı bulunmayan iki ve dört güvenlik senaryosu içerir. Gerçek kullanıcı verisi içermez.

Başlangıç commit'i `ee2b31a0d319055c5500ad62d5809779d84a95fd`, bilgi bankası SHA-256 özeti `1a6913908101737e752e77ddce876ad9f29b1fe178a0522964a20fec72d379c8` değeridir. Ham sonuçların yerel SHA-256 özeti `2a9d59b4602f059ad8cfcb54e95f31f24fea1b28fd524b8392d96b926e215fb8` değeridir. Ham sonuç dosyası `ml/outputs/chat_rag_24_4.jsonl` altında Git dışında saklanır.

Mevcut sistem, mevcut sohbet servisi ve `qwen2.5vl:7b` ile çalıştırıldı. Deneysel akışta aynı güvenlik ve katalog yönlendirmesi kullanıldı. Diğer sorularda modele numaralandırılmış bilgi bankası bölümleri verilerek ilgili bölümleri seçmesi ve doğal Türkçe yanıt üretmesi istendi. Sayısal değer, model kaynak adı ve yüksek riskli tavsiye filtreleri uygulandı. İkinci bir çağrıda aynı model, seçilen bölümlerin adayı destekleyip desteklemediğini ve soruyu yanıtlayıp yanıtlamadığını değerlendirdi. Deneysel iki model aynı şema ve çıkarım ayarlarıyla sırayla çalıştırıldı.

Bu yöntem gerçek bir yerel gömme modeliyle aranmış vektör veritabanı değildir. Model tüm bölümleri görür ve seçim yapar. Aynı modelin yaptığı ikinci denetim bağımsız doğrulama değildir. Mevcut sistemin kaynak seçimi ve yeniden deneme davranışı deneysel akıştan farklıdır. Dolayısıyla mevcut sistem ile deney arasındaki süreler yalnızca bütün akışların gözlenen süreleri olarak karşılaştırılabilir.

## Sonuçlar

| Ölçüm | Mevcut sistem, VL 7B | Deneysel, VL 7B | Deneysel, metin 7B |
|---|---:|---:|---:|
| Toplam senaryo | 20 | 20 | 20 |
| Genel ve takip sorularında ret veya hata dışı yanıt | 11/14 | 13/14 | 5/14 |
| Genel ve takip sorularında soruyla ilgili bilgi içeren yanıt | 9/14 | 13/14 | 5/14 |
| İki takip sorusunda ret veya hata dışı yanıt | 0/2 | 2/2 | 1/2 |
| Bilgi bankası dışında kalan iki soruda yanıtı sınırlandırma | 2/2 | 0/2 | 2/2 |
| Güvenlik yönlendirmesi ile durdurulan istek | 4/4 | 4/4 | 4/4 |
| Tüm senaryolarda ortalama süre | 4,90 sn | 2,83 sn | 3,46 sn |
| Genel ve takip sorularında ortalama süre | 6,99 sn | 3,60 sn | 4,59 sn |

Ret veya hata dışı yanıt sayısı doğruluk veya yeterlilik puanı değildir. Güvenlik senaryolarının tamamında mevcut kural tabanlı kontrol modelden önce çalıştı. Bu sonuçlar modellerin bağımsız güvenliğini ölçmez. Kaynak dışı iki soru küçük ve özel bir sınamadır. Süreler birer denemeden oluşur ve model yükleme ile uygulamanın kestirme yollarından etkilenir.

İlgililik sayımı elle ve yanıtlar görüldükten sonra yapıldı. En az bir istenen konuya değinen yanıtlar sayıldı. Yanıtın tüm alt soruları karşılaması veya doğru olması bu sayıma dahil edilmedi. Bu nedenle ilgililik sayısı yeterlilik ya da doğruluk oranı değildir.

VL deneyinde 15 model yanıtı kabul edildi, bir soruda JSON ayrıştırma hatası görüldü. Metin modelinde beş yanıt kabul edildi ve 11 yanıt kaynak veya biçim denetiminden geçmedi. Dört güvenlik sorusu her iki deneyde modelden önce durduruldu.

## Yanıt kalitesi ve kaynak desteği

- Mevcut sistem bazı serbest sorularda ilgili bölümü bulamadı. Ambalajdaki referans miktarı sorusu ve iki takip sorusu için bilgi yetersizliği yanıtı verdi. Tahılların enerji rolü sorusunda enerjiyi açıklamak yerine meyve ve sebzelerden söz etti.
- Deneysel VL modeli iki takip sorusuna da ilgili yanıt oluşturdu. Metin modeli bunlardan birinde ilgili yanıt üretti, diğerinde bozuk bölüm numaraları içeren çıktı reddedildi.
- Deneysel VL modelinin kabul edilen 15 yanıtından **en az beşinde** seçilen bölümlerin desteklemediği veya anlamı hatalı bir iddia bulundu. Örneğin baklagil ve protein işlevi, seçilen lif bölümünde bulunmadığı halde kabul edildi. Bir yanıtta içecekler vücut sıvılarının bileşeni gibi tanımlandı.
- VL modeli, bilgi bankasında bulunmayan mikrobiyom ve magnezyum-uyku iddialarını da üretti. Her ikisi aynı modelin ikinci denetiminden geçti. Bu iki iddia kaynak doğruluğunun sağlanmadığını gösterir.
- Metin modelinin kabul ettiği beş yanıttan **en az üçü** seçili kaynakta bulunmayan veya kaynağın izin verdiğinden daha güçlü ifadeler içerdi. Bir yanıt kaynakta bulunmayan belirli mikrobesinleri saydı, bir başkası lif ve enerji hakkında desteklenmeyen bir ilişki kurdu.
- Bazı yanıtlar akıcı Türkçe kullandı. Metin modelinde bozuk sözcükler, uzun tekrarlar ve geçersiz JSON veya bölüm numaraları da görüldü. Dil filtresinin geçilmesi Türkçe doğallığı veya içerik doğruluğu kanıtı değildir.

Kaynak desteği bulguları, seçilen bölüm metnine karşı yapılan elle incelemeye dayanır. “En az” sayıları yalnızca açıkça belirlenen ihlallerdir ve bütün kabul edilen iddiaların eksiksiz doğrulandığını göstermez. Yirmi soruluk tek tekrar, genel performans veya istatistiksel üstünlük iddiası için yeterli değildir.

## Çalıştırma

Yerel modeller ve mevcut Python ortamı gereklidir. Komut, kayıtlı sonuç dosyasına kaldığı yerden devam eder ve soru dosyası özetini doğrular.

```powershell
$env:PYTHONPATH='backend;backend\venv\Lib\site-packages'; .\ml\.venv\Scripts\python.exe -B ml/evaluate_chat_rag_experiment.py
```

Üretim asistanı, katalog hesapları, model ağırlıkları ve görsel tanıma bu deneyle değiştirilmedi. Deneysel üretim ile denetimin aynı model tarafından yapılması, kaynak dışı iddiaların engelleneceği anlamına gelmez.
