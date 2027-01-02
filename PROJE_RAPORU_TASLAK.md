# NutriAI Projesi — Teknik Rapor Taslağı

> Bu belge, proje deposunun `33b6c42` referansındaki kaynak koduna ve mevcut deney raporlarına dayanır. Ölçümler kendi veri kapsamları ve protokolleriyle verilmiştir. Bu taslak sırasında yeni model deneyi veya yazılım testi çalıştırılmamıştır.

## 1. Projenin amacı ve problem tanımı

NutriAI, yemek fotoğrafı analizi ile kaynaklı besin değerlerini ve kullanıcı tarafından tutulan öğün kayıtlarını tek bir yerel uygulamada birleştirmeyi amaçlayan bir öğrenci projesidir. Kullanıcı, fotoğraftan önerilen yemeği inceleyebilir veya katalogdan yemek seçebilir; uygun bir besin profili varsa porsiyonunu kendisi belirleyerek yaklaşık besin değerlerini hesaplayabilir. Katalogda uygun profil bulunmadığında ambalajdan okuduğu değerlerle manuel öğün kaydı oluşturabilir. Genel beslenme soruları için Türkçe bir sohbet ekranı da bulunur. [1]

Temel sorun, bir fotoğraftan yemeğin adını, tarifini ve miktarını güvenilir biçimde çıkarmanın zor olmasıdır. Aynı yemeğin malzemeleri ve pişirme yöntemleri değişebilir. Belirli sınıflarla eğitilmiş bir görüntü modeli, bu sınıfların dışında kalan bir yemeği veya yemek dışı bir nesneyi bilinen sınıflardan birine atayabilir. Bu nedenle uygulama tanıma sonucunu, katalog eşleşmesini ve besin profili bulunmasını ayrı aşamalar olarak ele alır; kullanıcının yemek, profil ve gramaj onayını ister. Fotoğraftan kesin ağırlık ölçüldüğü varsayılmaz.

Projenin çıktıları kişiye özel tanı, tedavi veya diyet planı yerine geçmez. Bu sınırlama, hem besin değerlerinin tarif ve ürünlere göre değişmesinden hem de model ve güvenlik kontrollerinin hata yapabilmesinden kaynaklanır.

## 2. Kullanılan teknolojiler

| Katman | Teknoloji ve görevi |
|---|---|
| İstemci | Flutter ve Dart; Material 3, Türkçe yerelleştirme, fotoğraf seçimi, analiz, besin girişi, geçmiş, profil ve sohbet ekranları |
| Yerel istemci depolaması | `shared_preferences` ile kullanıcı profili ve öğün kayıtları |
| Backend | Python, FastAPI ve Pydantic; API sözleşmeleri ve servisler |
| Görsel işleme | Pillow ile yüklenen görsellerin doğrulanması ve ön işlenmesi |
| Özel görüntü modeli | PyTorch ve torchvision ile MobileNetV3-Small; 25 Türk yemeği sınıfı |
| Yerel görsel-dil modeli | Ollama üzerinden `qwen2.5vl:7b`; görsel analiz ve sohbet |
| Besin kaynakları | Yerel, sürümlü JSON kataloğu; USDA FNDDS referansları ve kaynak metaverisi |
| Test | Backend için `pytest`, Flutter için widget ve birim testleri |

Teknoloji seçimi ve kurulum ayrıntıları proje README'sinde yer alır. [1]

## 3. Sistem mimarisi

```mermaid
flowchart LR
    U[Kullanıcı] --> F[Flutter arayüzü]
    F --> L[Yerel profil ve öğün deposu]
    F -->|Fotoğraf, katalog, hesaplama ve sohbet| A[FastAPI]
    A --> V[Görsel doğrulama ve hibrit karar]
    V --> Q[Yerel Ollama: Qwen2.5-VL 7B]
    V --> M[MobileNetV3-Small: 25 sınıf]
    A --> C[Besin kataloğu ve hesaplama servisi]
    A --> K[Beslenme bilgi bankası ve sohbet güvenliği]
    K --> Q
```

Flutter istemcisi fotoğrafı veya kullanıcının açık seçimlerini backend'e iletir. FastAPI, yemek analizi için `/api/food/analyze`, katalog için `/api/food/catalog`, porsiyon hesabı için `/api/food/nutrition/calculate` ve sohbet için `/api/chat/send` uç noktalarını sunar. Görsel girişinde izin verilen dosya türü, boyut ve gerçek görüntü biçimi denetlenir. Tanıma sonuçları katalogla eşleşse bile besin profilinin uygunluğu otomatik olarak kabul edilmez. [1]

Profil ve öğünler istemci tarafında saklanır. Öğün kaydı, hesaplandığı andaki değer ve kaynak metaverisinin anlık görüntüsünü içerir; sonradan katalog güncellenmesi eski kaydı yeniden hesaplamaz. Sohbet geçmişi uygulama oturumu içinde tutulur ve temizlenebilir. Kullanıcı profili ve öğün geçmişi sohbet bağlamına otomatik olarak eklenmez. [1]

## 4. Veri seti ve MobileNet eğitimi

MobileNetV3-Small modeli, `yunusserhat/TurkishFoods-25` veri setindeki 25 yemek sınıfı için transfer öğrenme yöntemiyle geliştirilmiştir. Temizlenmiş eğitim listesi **8.507**, geliştirme doğrulama listesi **1.145** görsel içerir. Eğitim betiği, eğitim ve doğrulama kayıtlarının SHA-256 özetleriyle ayrılığını denetler; bu aşamadaki doğrulama sonucu bağımsız nihai test olarak sunulmaz. [2]

Eğitimde 224 × 224 görüntü girdisi, rastgele kırpma, yatay çevirme, döndürme ve sınırlı renk değişimi kullanılmıştır. Kayıp fonksiyonu sınıf frekansına göre ağırlıklandırılmış çapraz entropidir. Kaydedilen yapılandırmada AdamW, başlangıç öğrenme oranı `0,0003`, batch boyutu `64`, en fazla `15` epoch ve Macro F1 için `3` epoch erken durdurma sabrı bulunur. En iyi checkpoint geliştirme doğrulama **Macro F1** ölçütüne göre seçilmiştir. [2]

| Geliştirme doğrulama ölçütü | Kaydedilen sonuç |
|---|---:|
| En iyi epoch | 9 |
| Top-1 doğruluk | %85,24 |
| Macro F1 | %85,18 |
| Macro precision | %86,97 |
| Macro recall | %84,23 |
| Doğrulama kaybı | 0,5620 |

Bu tablo eğitim sırasında kullanılan geliştirme doğrulama kümesine aittir. Bölüm 9'daki bağımsız ID testi farklı bir veri bölümüdür; iki sonuç aynı örneklem veya aynı değerlendirme aşaması değildir.

## 5. Qwen ve hibrit yemek tanıma yaklaşımı

Varsayılan `hybrid` akışında görsel önce yerel Ollama sunucusundaki `qwen2.5vl:7b` modeline gönderilir. Qwen geçerli bir yemek tahmini üretirse MobileNet çıktısı ile yemek adı eşleştirmesi ve model skorları karar motorunda değerlendirilir. Qwen sonucu `uncertain`, `not_food` veya `error` ise MobileNet çağrısı atlanabilir. Sonuç durumları kullanıcıya ayrı gösterilir; belirsiz sonuç doğrulanmış yemek olarak sunulmaz. [1, 3]

Üretim varsayılanı **raw_90** politikasında ham maksimum softmax olasılığı eşiği `0,90`, ham LogSumExp enerji eşiği `4,639540178681511` ve dondurulmuş `4C.2-v1` etiket kuralları kullanılır. Türkçe/İngilizce adlar için deterministik normalizasyon uygulanır; yetersiz veya belirsiz adlar zorla 25 sınıftan birine eşleştirilmez. MobileNet'in 25 sınıfı, genişletilebilir besin kataloğunun toplam yemek kapsamı değildir. Hibrit sonuç belirsizse uygun bir Ollama adı ayrıca **doğrulanmamış aday** olarak sunulabilir; aday nihai doğru tahmin olarak sayılmaz. [1, 3]

Sıcaklık ölçeklemesinde geliştirilen `T = 1,3337359826`, kayıtlı değerlendirmede güven kalibrasyonunu incelemek için kullanılmıştır. Bu sıcaklık, üretim raw_90 kararındaki **ham** MSP yerine uygulanmamaktadır. Bağımsız ID kümesinde kalibrasyon öncesi ve sonrası NLL `0,643303 → 0,581762`, ECE `0,072429 → 0,035158` olarak raporlanmıştır; bu değerler dağılım dışı yemeklerde doğruluk garantisi değildir. [4]

Çizim ayrımı için geliştirilen ek Qwen doğrulayıcısında JSON Schema, 36 görsellik geliştirme denemesinde çıktı sözleşmesi ihlalini `14/36 → 0/36` düşürmüştür. Ancak sonraki 22 görsellik sınamada `3/3` fotogerçekçi sentetik görsel gerçek fotoğraf olarak sınıflandırılmıştır. Şemaya uygun JSON, görsel kararın doğru olduğunu kanıtlamadığından bu deneysel doğrulayıcı üretime alınmamıştır. [3]

## 6. Besin kataloğu ve porsiyon hesaplaması

Yerel katalog `1.3.0` sürümünde **91 yemek/gıda kaydı ve 89 doğrulanmış referans profili** içerir; 17 yemek için profil bulunmamaktadır. Katalog yemek kimlikleri model sınıfı kimliklerinden bağımsızdır. Profiller bir yemeğin belirli hazırlanışını, kaynağını, kaynak kayıt kodunu, referans miktarını ve sınırlamalarını saklar. USDA FNDDS 2021–2023 kaynak değerleri 100 g tüketime hazır yenilebilir ürün temelindedir. FNDDS değerleri proje tarafından laboratuvarda ölçülmüş değerler değildir. [5]

Hesaplama, kullanıcının açıkça onayladığı profil ve gramajı kullanır. Besin öğesi için genel ölçekleme bağıntısı:

**Porsiyon değeri = 100 g referans değeri × porsiyon gramı / 100**

Enerji kcal; protein, toplam karbonhidrat, yağ ve lif gram cinsinden gösterilir. FNDDS toplam karbonhidrat ile kullanılabilir karbonhidrat birbirinden ayrıdır; katalogda kullanılabilir karbonhidrat verisi bulunmayan alanlar `null` kalır. İçecekler için 100 g değeri doğrulanmamış yoğunluk varsayımıyla 100 ml'ye çevrilmez. Kullanıcı farklı tarifler arasından uygun profili seçmelidir. Örneğin hamsi profili yalnızca yağı süzülmüş konserve Avrupa hamsisini temsil eder; hamsi tava için genel bir değer değildir. [5]

## 7. Manuel öğün kaydı

Kullanıcı fotoğraf veya katalog profili olmadan ürün adını ve ambalaj üzerindeki besin değerlerini girebilir. Referans gram, mililitre veya miktarı belirtilmiş porsiyon olabilir; tüketilen miktar aynı birimde değerlendirilir. Boş bırakılan besin alanları `null` olarak saklanır, gerçek sıfırlar sıfır kalır. Kullanıcı hesaplanan değerleri önizler ve ayrıca onay verirse kayıt oluşturulur. Profilsiz katalog yemeğinden açılan mevcut formda yemek adı başlangıç değeri olarak aktarılır ve düzenlenebilir. [1]

Manuel kayıtlar doğrulanmış katalog profili gibi gösterilmez; **kullanıcı tarafından girildi** etiketi taşır. Yerel öğün deposu katalog ve manuel kayıtları birlikte saklar. Günlük özet yalnızca kaydedilmiş öğünleri toplar; değerlerin bir kısmı eksikse kısmi toplam belirtilir, tamamı eksikse sıfır üretilmez. Tarih yerel tüketim günü üzerinden ele alınır.

## 8. Yapay zekâ asistanı

Sohbet isteğinde önce mevcut güvenlik kontrolleri ve uygunsa katalog hesaplama akışı çalışır. Tanı, tedavi, ilaç dozu veya tehlikeli kilo kaybı gibi belirlenen riskli isteklerde güvenli yönlendirme yapılır. Açık bir katalog sorusunda besin değerleri model tarafından tahmin edilmez; uygun yemek, profil ve gramaj bilgileri üzerinden hesaplama servisinden alınır. [1]

Genel sorularda yerel bilgi bankasından soruyla ilişkili bölümler seçilir; kaynaklı yanıtlar bölüm bilgisiyle gösterilir. Eşleşme bulunmayan bazı düşük riskli sorularda modelin kısa genel açıklaması, güvenlik ve biçim denetiminden geçerse açıkça **doğrulanmamış** diye etiketlenir. Belirsiz veya desteklenmeyen durumlarda sistem bilgi yetersizliği belirtebilir ya da açıklama isteyebilir. Kural tabanlı seçim, model yanıt denetimi ve tıbbi güvenlik filtreleri bütün hataları veya yanlış yönlendirmeleri yakalayamaz.

24.4 ve 24.5 kaynak destekli sohbet deneyleri üretim sisteminin güncel doğruluğu olarak yorumlanmamalıdır. 24.4'te aynı modelin kendi ürettiği yanıtı denetlemesine rağmen kaynak dışı iddialar kabul edilmiştir. 24.5'te daha katı kaynak kimliği seçimi, yeni kümedeki genel ve takip sorularında `0/12` tam yanıt üretmiştir; deneysel yöntem bu nedenle üretime alınmamıştır. Bunlar küçük geliştirme denemeleridir. [6, 7]

## 9. Test ve deney sonuçları

### 9.1. Yazılım testleri

Depodaki son belgelenmiş regresyon sonuçları **480/480 backend** ve **358/358 Flutter** testidir. Flutter testleri arasında 320, 390 ve 430 mantıksal piksel yerleşimleri, hata ve yeniden deneme akışları ile manuel giriş kontrolleri bulunur. Bu sayılar yazılım davranışına yönelik test sonuçlarıdır; görüntü modelinin doğruluğu veya tıbbi güvenliğin kanıtı değildir. Bu rapor hazırlanırken testler yeniden çalıştırılmamıştır. [1]

### 9.2. Bağımsız görüntü değerlendirmesi

Önceden sabitlenmiş filtreleme protokolüyle bağımsız kohortta **1.078 ID yemek** ve **493 Non-Food** görsel kalmıştır. Filtreleme, model sonuçları görülmeden 69 ID ve 7 Non-Food olmak üzere **76** görseli tam çakışma veya çözümlenmemiş yakın kopya bağlantıları nedeniyle dışlamıştır. Yakın kopya adayları kesin kopya olarak etiketlenmemiştir. İki model için toplam **3.142 geçerli tahmin kaydı** doğrulanmıştır. Bağımsız OOD yemek kohortu yoktur. [4]

| Ölçüt | MobileNet-only | Ollama-only | Legacy hibrit | raw_90 hibrit |
|---|---:|---:|---:|---:|
| Doğru ID yemek / tüm ID | 894/1.078 (%82,93) | 138/1.078 (%12,80) | 103/1.078 (%9,55) | 479/1.078 (%44,43) |
| Doğru / kabul edilen yemek | 894/1.571 (%56,91) | 138/1.070 (%12,90) | 103/107 (%96,26) | 479/513 (%93,37) |
| Kabul edilen yemek / tüm görsel | 1.571/1.571 (%100) | 1.070/1.571 (%68,11) | 107/1.571 (%6,81) | 513/1.571 (%32,65) |
| Belirsiz / tüm görsel | 0/1.571 | 18/1.571 (%1,15) | 981/1.571 (%62,44) | 575/1.571 (%36,60) |
| Non-Food yanlış yemek kabulü | 493/493 (%100) | 8/493 (%1,62) | 0/493 (%0) | 1/493 (%0,20) |

MobileNet-only, kapalı sınıf yapısı nedeniyle tüm Non-Food örneklerine bir yemek sınıfı atamıştır. raw_90, legacy'ye göre bu kümede daha fazla yemek sonucu üretirken bir Non-Food yanlış kabulü ve daha fazla yanlış veya doğrulanamayan yemek sonucu vermiştir. Kabul edilen tahminler içindeki `%93,37`, tüm ID görsellerindeki `%44,43` doğru tanıma ile aynı payda veya anlamı taşımaz. Ollama adlarının eşleştirme sözlüğüyle doğrulanamaması, kabul doğruluğunun yorumunu sınırlar. [4]

MobileNet'in aynı bağımsız ID kümesindeki **Top-3 doğruluğu 1.017/1.078 (%94,34)**, **Macro F1 değeri %82,69** olarak kaydedilmiştir. Bu rakamlar Bölüm 4'teki eğitim doğrulama sonuçlarından ayrıdır. [4]

### 9.3. Ölçülen işlem süresi ve geliştirme deneyleri

Bağımsız değerlendirmede 1.571 başarılı kayıt üzerinden MobileNet çağrılarının ortalaması `0,011309 sn`, medyanı `0,009008 sn`; Ollama çağrılarının ortalaması `1,536063 sn`, medyanı `1,511457 sn` olarak kaydedilmiştir. Ölçümler ilgili yerel donanım ve model çağrıları içindir; görsel yükleme ve arayüz etkileşimini kapsayan uçtan uca API süresi olarak sunulamaz. İlk Ollama denemelerinden birinde geçersiz JSON kaydedilmiş, yeniden denemede geçerli kayıt alınmıştır; ilk başarısız çağrının süresi saklanmamıştır. [4]

Küçük, bağımsız olmayan 20 görsellik geliştirme denemesinde Qwen `10/15`, raw_90 ise `8/15` gerçek yemek örneğinde doğru isim üretmiştir; hibritin `8/8` kabul doğruluğu tüm yemeklerdeki doğruluk olarak okunmamalıdır. Çizim ve fotogerçekçi sentetik görsellerin yanlış kabulü daha sonraki pilotlarda ortaya çıkmıştır. Bu küçük deneyler yeni politika veya genel performans üstünlüğü kanıtı değildir. [3]

## 10. Sınırlamalar ve gelecek çalışmalar

- **Veri kapsamı:** Bağımsız OOD yemek değerlendirmesi yoktur. 76 görselin ihtiyatlı dışlanması sızıntı riskini azaltmayı amaçlar ancak örneklem ve sınıf dağılımını değiştirir. Tek bir veri kaynağındaki sonuçlar gerçek dünya performansını garanti etmez.
- **Tanıma:** Kapalı sınıflı MobileNet sınıf dışı veya yemek dışı görselleri yanlış sınıflandırabilir. Qwen adları ve yanıt biçimi değişken olabilir; doğru yemek ailesi ile doğru tarif varyantı aynı şey değildir. Fotogerçekçi sentetik içeriklerin güvenilir ayrımı çözülmüş değildir.
- **Besin profilleri:** 17 yemek profilsizdir. Referans değerler gerçek tabağın hazırlanışını veya miktarını otomatik belirlemez. Konserve hamsi gibi belirli varyantların başka tariflere genellenmesi doğru değildir.
- **Sohbet ve güvenlik:** Kaynaklı bilgi bankasının kapsamı sınırlıdır; doğrulanmamış model açıklamaları hata içerebilir. Filtreler ve uyarılar tıbbi güvenlik veya bilimsel doğruluk için mutlak güvence sağlamaz.
- **Yerel veri ve platform:** Yerel depolama şifreleme garantisi vermez, tarayıcı verileri silinirse kayıtlar kaybolabilir ve çoklu sekme yazmaları için koordinasyon garantisi yoktur. İstemcideki `127.0.0.1` adresi Android telefondan geliştirme bilgisayarına otomatik olarak bağlanmaz; gerçek cihaz ve ağ düzeni ayrıca doğrulanmalıdır.

Gelecekte doğrulanabilir kaynaklarla eksik profillerin artırılması, farklı tarif ve gerçek dünya görüntülerinde bağımsız değerlendirme, güvenilir görsel türü ayrımı ve gerçek cihaz testleri değerlendirilebilir. Bu çalışmalar tamamlanmış gibi sunulmamalıdır.

## 11. Sonuç ve kaynakça

NutriAI, 25 sınıflı yerel görüntü sınıflandırıcısını genel amaçlı bir görsel-dil modeliyle birleştiren; tanıma sonucunu kullanıcı onaylı besin hesabı ve yerel öğün kaydıyla ilişkilendiren bir prototiptir. Bağımsız değerlendirme, raw_90'ın kabul ettiği tahminlerde yüksek doğruluk yanında sınırlı kapsam ve kalan hata olasılığını göstermektedir. Katalog verilerinin tarif kapsamı, eksik değerlerin açık gösterimi ve kaynaklı ile doğrulanmamış sohbet yanıtlarının ayrımı sonucun güvenli yorumlanması için önemlidir.

### Kaynakça

1. [NutriAI Türkçe README ve güncel mimari](README.tr.md).
2. [MobileNetV3-Small eğitim betiği](ml/train_25class.py); yerel kaydedilmiş eğitim sonuçları `ml/outputs/train_25class_metrics.json` (deney çıktısı Git dışında tutulur). Veri kaynağı: [TurkishFoods-25](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25).
3. [NutriAI yemek tanıma deneyleri ve sınırlamaları](ml/RECOGNITION_EXPERIMENTS.md); [hibrit politika sabitleri](backend/app/services/raw90_rules.py).
4. [Bağımsız değerlendirme protokolü](ml/INDEPENDENT_EVALUATION.md) ve [bağımsız sonuçlar](ml/INDEPENDENT_RESULTS.md).
5. [NutriAI besin kaynakları ve tarif kapsamı](backend/app/data/NUTRITION_SOURCES.md); [USDA FoodData Central veri erişimi](https://fdc.nal.usda.gov/download-datasets/) ve [USDA veri lisansı](https://fdc.nal.usda.gov/api-guide/).
6. [24.4 kaynak destekli sohbet deneyi](ml/CHAT_RAG_EXPERIMENT.md).
7. [24.5 hibrit asistan deneyi](ml/CHAT_HYBRID_EXPERIMENT.md).
8. NutriAI yerel beslenme bilgi bankasında kullanılan genel kaynaklar: [DSÖ — Healthy diet](https://www.who.int/en/news-room/fact-sheets/detail/healthy-diet), [MedlinePlus — Protein in diet](https://medlineplus.gov/ency/article/002467.htm), [MedlinePlus — Fiber](https://medlineplus.gov/ency/article/002470.htm) ve [FDA — Nutrition Facts Label](https://www.fda.gov/food/nutrition-facts-label/how-understand-and-use-nutrition-facts-label).
