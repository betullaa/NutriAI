# NutriAI yemek tanıma deneyleri · 20.11–20.23

## Sonuç

Yerel Qwen doğrulama çağrısında JSON Schema kullanılması, aynı 36 görselde çıktı sözleşmesi ihlallerini **14/36'dan 0/36'ya** düşürdü. Doğrulayıcı bu sette **6/6 açık çizimi** ayırdı ve mevcut hibrit sistemin sekiz doğru yemek tahminini korudu. Yeni 22 görsellik sınamada iki açık illüstrasyonu da engelledi, ancak **üç fotogerçekçi sentetik görselin üçünü gerçek yiyecek fotoğrafı** olarak sınıflandırdı. İki sentetik görselde yanıltıcı yemek veya içecek adayı gösterilmeye devam etti. Bu nedenle deneysel doğrulayıcı üretime alınmadı.

## 20.11 · Başlangıç durumu ve ölçüm yöntemi

Üretim hattında Qwen2.5-VL 7B, yerel Ollama üzerinden yemek adı ve durum üretir. Qwen geçerli bir yemek tahmini verirse hibrit sistem MobileNetV3-Small çıktısıyla uzlaştırır. Qwen `not_food`, `uncertain` veya `error` döndürürse MobileNet çağrısı atlanır. `raw_90` politikası ham MSP için **0,90**, ham LogSumExp enerji için **4,639540178681511** kullanır. Deneylerde model ağırlıkları, bu eşikler ve A adı verilen üretim promptu korundu.

Önceki bağımsız değerlendirme 1.078 ID ve 493 Non-Food görseline dayanır. Bağımsız bir OOD yemek kümesi bulunmadığından aşağıdaki geliştirme sonuçlarıyla birleştirilmedi. [Bağımsız sonuçlar](INDEPENDENT_RESULTS.md) · [Bağımsız değerlendirme protokolü](INDEPENDENT_EVALUATION.md)

| Önceki bağımsız ölçüt | MobileNet-only | Qwen-only | raw_90 hibrit |
|---|---:|---:|---:|
| Tüm ID görsellerinde doğru yemek | 894/1.078 | 138/1.078 | 479/1.078 |
| Kabul edilen yemek tahminlerinde doğruluk | 894/1.571 | 138/1.070 | 479/513 |
| Non-Food yanlış yemek kabulü | 493/493 | 8/493 | 1/493 |

Pilotlarda referans etiketleri ve kabul edilebilir adlar çıkarımdan önce sabitlendi. Üç yaklaşım aynı görseller ve aynı backend ön işlemesi üzerinden karşılaştırıldı. Nihai yemek kararı, doğrulanmamış aday, katalogda arama sonucu ve tarif profili bulunabilirliği ayrı değerlendirildi. Doğru yemek sayısının paydası, belirsiz ve reddedilenler dahil, ilgili bütün gerçek yemek ve içecek örnekleridir. Görselden doğrulanamayan şeker, süt türü veya hazırlama yöntemi doğru profil varsayımına dönüşmedi.

## 20.12 · 20 görsellik kontrollü karşılaştırma

Dört grupta beşer görsel kullanıldı. Altı görsel önceki geliştirme OOD havuzundan, 14'ü yerel deneme görsellerinden geldi.

| Ölçüt | MobileNet-only | Qwen-only | raw_90 hibrit |
|---|---:|---:|---:|
| Bilinen Türk yemeklerinde doğru | 5/5 | 2/5 | 4/5 |
| 25 sınıf dışı yemeklerde doğru | 0/5 | 5/5 | 3/5 |
| Görsel olarak zor yemeklerde doğru | 1/5 | 3/5 | 1/5 |
| Tüm yemeklerde doğru | 6/15 | 10/15 | 8/15 |
| Kabul edilen yemek tahminlerinde doğru | 6/20 | 10/15 | 8/8 |
| Yemek görselinde yanlış ad | 9/15 | 1/15 | 0/15 |
| Yetersiz özgüllük | 0/15 | 4/15 | 0/15 |
| Nihai belirsiz sonuç | 0/20 | 0/20 | 7/20 |
| Non-Food yanlış kabulü | 5/5 | 0/5 | 0/5 |

Qwen için dondurulmuş sözlük 8/15 doğru eşleşme verdi. Görsel incelemesinde `Fried Potatoes` ve `Caesar Salatası` doğru yemek adları olarak değerlendirildi ve yemek ailesi düzeyindeki sonuç 10/15 oldu. Karşılaştırılabilir 11 örnekte modeller 2 kez uzlaştı ve 9 kez ayrıştı. Dört Qwen adı bu karşılaştırma için yetersiz özgüllükteydi. Altı görselde yapılan üçer Qwen çağrısında durumlar sabit kaldı, fakat 3/6 görselde ad değişti.

Hibrit sistemin beş doğrulanmamış adayının dördü doğruydu. Bu adaylar nihai 8/15 sonucuna eklenmedi. Mevcut katalog aramasında MobileNet tahminlerinin 20/20'si, Qwen tahminlerinin 5/15'i ve hibrit nihai yemek tahminlerinin 7/8'i sonuç buldu. Beş doğrulanmamış adayın hiçbiri katalogda sonuç vermedi. Bunlar arama bulunabilirliği sayılarıdır ve doğru yemek veya tarif garantisi içermez.

İlk MobileNet yüklemesi 0,273 sn, ilk çıkarımı 1,005 sn sürdü. İlk Qwen çağrısı 14,788 sn sürdü ve bunun 12,091 sn'si Ollama tarafından yükleme olarak bildirildi. Sonraki 19 görselde medyan ve p95 süreleri MobileNet için **0,028 / 0,066 sn**, Qwen için **1,742 / 1,881 sn**, hibrit aşama toplamı için **1,809 / 1,933 sn** idi.

## 20.13 · Qwen prompt A/B karşılaştırması

A üretim promptu, B ise yalnızca görülebilen özelliklerle tekil ve mümkün olduğunca özgül bir yemek adı isteyen deneysel prompttu. Aynı 20 görsel ve altı tekrar örneği kullanıldı. Her kol 20 temel çağrı ve 12 ek tekrar içerdi. A→B ve B→A sıraları dönüşümlü uygulandı.

| Ölçüt | A · mevcut | B · aday |
|---|---:|---:|
| Qwen doğru yemek adı, sabit sözlükle | 10/15 | 9/15 |
| Qwen doğru yemek adı, görsel incelemeyle | 12/15 | 9/15 |
| Yanlış yemek adı | 1/15 | 3/15 |
| Yetersiz özgüllük | 2/15 | 1/15 |
| Gerçek yemeğin `not_food` olarak reddi | 0/15 | 2/15 |
| Geçersiz JSON veya çıktı sözleşmesi ihlali | 0/32 | 0/32 |
| Non-Food yanlış kabulü | 0/5 | 0/5 |
| Üç çalıştırmada adı değişen görsel | 1/6 | 1/6 |
| Hibrit nihai doğru yemek | 9/15 | 8/15 |
| Hibrit nihai yanlış yemek kabulü | 0/20 | 0/20 |
| Hibrit nihai belirsiz sonuç | 6/20 | 5/20 |
| Gösterilen hibrit adaylarda doğruluk | 4/4 | 4/4 |

B, A'nın doğru tanıdığı waffle ve doğum günü pastasını reddetti. A'nın sözlük dışı fakat doğru iki adı, B'deki yazım farklarından ayrı değerlendirildi. Sözlüğün kapsamı geriye dönük değiştirilmedi. İlk çift hariç 19 görselde medyan/p95 A için **0,778 / 1,906 sn**, B için **1,723 / 1,871 sn** oldu. 12 ek tekrarda karşılık gelen süreler A için **0,724 / 0,861 sn**, B için **0,638 / 0,736 sn** idi. İlk A çağrısı modeli soğuk yüklediğinden ilk çift hız karşılaştırmasına alınmadı. **A korundu.**

## 20.14–20.16 · Arama, katalog ve pilot hazırlığı

Katalog aramasında Türkçe karakter, büyük/küçük harf, birleşik Unicode, boşluk ve noktalama farkları giderildi. Tam eşleşmeler öne alındı ve Türkçe/İngilizce alternatif adlar eklenirken farklı tarifler ayrı bırakıldı. Arama güncellemesiyle çıkan 1.1.1 sürümünde 69 kayıt ve 51 profil korundu. Daha sonra doğrulanmış yerel FNDDS kaynaklarına dayanan 37 profil eklendi. Katalog 1.2.0 **91 kayıt ve 88 profil** içerir. İçeceklerde kaynak ve hesaplama birimi gramdır. [Besin kaynakları ve kapsam](../backend/app/data/NUTRITION_SOURCES.md)

Katalog ve arama değişiklikleri tanıma deneylerinin skorlarına geriye dönük uygulanmadı. Bir yerel kontrolde gerçek pasta fotoğrafının adı doğrulanmamış aday olarak korundu. Bir içecek çiziminde Qwen yemek adı üretti ve hibrit sonuç `predicted` oldu. Bu örnek 20.16'da planlanan altı gruplu pilotun çizimlere ayrı yer vermesini sağladı.

## 20.17 · 36 görsellik geliştirme pilotu

Altı grupta altışar görsel kullanıldı. Küme 13 yeni paylaşılan ve 23 önceki yerel geliştirme veya deneme görselinden oluştu. Aynı içerikteki dört çizim kopyası çıkarıldı.

| Ölçüt | MobileNet-only | Qwen-only | raw_90 hibrit |
|---|---:|---:|---:|
| Türk yemeklerinde doğru ad | 6/6 | 3/6 | 5/6 |
| 25 sınıf dışı yemeklerde doğru ad | 0/6 | 6/6 | 2/6 |
| Tatlılarda doğru ad | 0/6 | 5/6 | 1/6 |
| Gerçek içeceklerde doğru ad | 0/6 | 2/6 | 0/6 |
| Tüm gerçek yiyecek ve içeceklerde doğru ad | 6/24 | 16/24 | 8/24 |
| Çizimlerde yanlış yemek kabulü | 6/6 | 6/6 | 4/6 |
| Diğer Non-Food yanlış kabulü | 6/6 | 0/6 | 0/6 |
| Gerçek yiyecek veya içeceğin yanlış reddi | 0/24 | 2/24 | 2/24 |
| Nihai belirsiz karar | 0/36 | 0/36 | 16/36 |

Qwen'in 16 doğru adından 14'ü sabit sözlükle, ikisi görsel incelemede yemek ailesi düzeyinde doğrulandı. Hibrit sistem dört çizimi yemek olarak kabul etti ve diğer iki çizimde birer doğrulanmamış aday gösterdi. Gerçek yiyecek ve içeceklerdeki 12 hibrit adayın dokuzu doğruydu.

| Çıktı | En az bir katalog sonucu | En az bir profilli sonuç |
|---|---:|---:|
| MobileNet yemek tahminleri | 36/36 | 13/36 |
| Qwen yemek tahminleri | 19/28 | 17/28 |
| Hibrit nihai yemek tahminleri | 12/12 | 9/12 |
| Hibrit doğrulanmamış adayları | 9/14 | 9/14 |

Ana koşunun 34 ısınmış örneğinde medyan/p95, MobileNet için **0,028 / 0,075 sn**, Qwen için **1,766 / 2,285 sn**, hibrit aşama toplamı için **1,812 / 2,488 sn** oldu. Sonradan doğrulanan pasta çizimi doğruluk tablosuna dahil edildi ve bu süre karşılaştırmasından ayrı tutuldu.

## 20.18–20.19 · İkinci doğrulama çağrısı ve JSON Schema

Deneysel Qwen çağrısı yemek adı istemedi. Yalnızca `real_food_photo`, `drawing` veya `uncertain` sınıfını döndürdü. `drawing` sonucunda tahmin ve aday gizlendi ve nihai durum `not_food` oldu. Belirsiz veya sözleşmeye aykırı çıktılarda `uncertain` gösterildi ve adlar gizlendi. `real_food_photo` mevcut kararı değiştirmedi. Mevcut `not_food` ve `error` sonuçları korunacak şekilde kural tanımlandı.

20.18 düz JSON kullandı. 20.19'da yerel **Ollama 0.40.13**, zorunlu `visual_type` alanı, üç değerli enum ve `additionalProperties: false` içeren şemayı HTTP 200 ile kabul etti. Aynı 36 görsel, prompt, model ve karar kuralı korundu.

| Ölçüt | Mevcut raw_90 | 20.18 · Düz JSON | 20.19 · JSON Schema |
|---|---:|---:|---:|
| Sözleşme ihlali | — | 14/36 | **0/36** |
| Gerçek yiyecek ve içeceği fotoğraf olarak doğru sınıflandırma | — | 14/24 | **24/24** |
| Açık çizimi doğru sınıflandırma | — | 2/6 | **6/6** |
| Çizimde yanlış yemek kabulü | 4/6 | 0/6 | 0/6 |
| Çizimde gösterilen yanıltıcı aday | 2/6 | 0/6 | 0/6 |
| Gerçek yiyecek ve içecekte nihai doğru ad | 8/24 | 4/24 | 8/24 |
| Gerçek yiyecek ve içecekte yanlış `not_food` | 2/24 | 2/24 | 2/24 |
| Gerçek yiyecek ve içecekte belirsiz karar | 14/24 | 18/24 | 14/24 |
| Gerçek yiyecek ve içecekte gösterilen doğru aday | 9/24 | 6/24 | 9/24 |

Düz JSON koşulunda 14 sözleşme ihlali belirsiz sayıldı. Şema, bu pilotta dört doğru nihai tahminin kaybını önledi. Ayrı olarak, fare görseli doğrulayıcı tarafından gerçek yiyecek fotoğrafı olarak işaretlendi. Nihai sonuç, mevcut hibrit `not_food` kararı korunduğu için değişmedi. Bu vaka, çıktı biçimine uygunlukla görsel sınıflandırma doğruluğunun ayrı ölçülmesi gerektiğini gösteriyor.

| Isınmış 34 örnek, medyan / p95 | Düz JSON | JSON Schema |
|---|---:|---:|
| Ek Qwen çağrısı | 1,705 / 2,474 sn | 0,583 / 0,700 sn |
| Hibrit ve doğrulama toplamı | 3,530 / 4,866 sn | 2,400 / 3,052 sn |

İlk düz JSON çağrısı 13,988 sn sürdü ve model yükleme 11,186 sn tuttu. İlk şemalı çağrı 0,916 sn sürdü ve model zaten bellekteydi. İlk çağrılar ısınmış süre tablolarına dahil edilmedi.

## 20.20 · Yeni görseller ve koşullu çağrı

Önceki şema deneyinde kullanılmamış 22 görsel seçildi. Set, 4 yemek, 3 tatlı ve 2 gerçek içecek fotoğrafı ile 2 açık illüstrasyon, 3 fotogerçekçi sentetik görsel, 2 taklit yiyecek, 3 gündelik nesne ve 3 canlı hayvan örneği içerdi. Sentetik pizza, dondurma ve kahvenin üretim yöntemi kullanıcı tarafından doğrulandı. Kaynağı belirsiz bir meyve suyu görseli dışarıda bırakıldı. Yerel geliştirme kaynaklarından gelen örnekler de bulunduğundan bu set bağımsız model testine eşdeğer değildir.

Koşullu kural ek çağrıyı yalnızca mevcut hibrit `predicted` sonucu varsa veya `uncertain` sonucu gösterilebilir bir aday taşıyorsa çalıştırır. Bu setin tamamında doğrulama çağrısı ölçüldü. Koşullu davranış aynı çıktılar üzerinden yeniden oynatıldı.

| Ölçüt | Mevcut raw_90 | Her görselde doğrulama | Koşullu doğrulama |
|---|---:|---:|---:|
| Gerçek yiyecek ve içecekte nihai doğru ad | 3/9 | 3/9 | 3/9 |
| Gerçek yiyecek veya içeceğin yanlış reddi | 0/9 | 0/9 | 0/9 |
| Yemek dışı görselde nihai yemek tahmini | 1/13 | 0/13 | 0/13 |
| Yemek dışı görselde yanıltıcı aday | 4/13 | 3/13 | 3/13 |
| Ek doğrulama çağrısı | 0/22 | 22/22 | 13/22 |

Şemaya uygun çıktı **22/22** oldu. Doğrulayıcı **2/2 açık illüstrasyonu** engelledi ve dokuz gerçek fotoğrafın tamamını doğru biçim sınıfına koydu. Buna karşılık **3/3 fotogerçekçi sentetik görseli gerçek fotoğraf** saydı. Sentetik pizza ve kahve adayları ekranda kalırken sentetik dondurmada zaten aday yoktu. Doğrulayıcı ayrıca hayvan, nesne ve taklit yiyecek fotoğraflarını gerçek yiyecek olarak işaretledi. Mevcut yedi `not_food` kararı aynen korundu. Bu sette `error` örneği oluşmadı. Kural, `error` için de sonuç yükseltmesine izin vermiyor.

Gerçek içeceklerde biçimin doğru sınıflandırılması ad doğruluğunu artırmadı. Ayranda önceki `lokum` kararı, cappuccino görselinde genel `Kahve` adayı korundu.

| Isınmış 20 örnek | Medyan | p95 |
|---|---:|---:|
| Mevcut hibrit | 1,846 sn | 2,412 sn |
| Her görselde doğrulama | 2,387 sn | 3,013 sn |
| Koşullu doğrulama | 2,336 sn | 2,849 sn |

Koşullu çağrı bu sette aynı nihai kararlarla **9/22 çağrıyı** atladı. Ölçülen çağrı sürelerinin toplamı üzerinden **5,20 sn** tasarruf hesaplandı. Bu sonuç, uçtan uca Chrome süresini ölçmez.

## 20.22–20.23 · Model anlaşmazlığı ve katalog destekli karar

İki alternatif, 20.17 ve 20.20'nin kayıtlı geliştirme çıktıları üzerinde çevrimdışı karşılaştırıldı. Yeni çıkarım yapılmadı. Bağımsız test sonuçları karşılaştırmaya katılmadı.

- **20.22 · Dar kural.** Yalnızca `mobile_supported_by_scores` dalı adsız `uncertain` karara çevrildi. Bu dalda Qwen adı doğrulanamıyor ve nihai ad MobileNet'in ham MSP ve enerji skorlarıyla seçiliyor.
- **20.23 · Katalog kuralı.** Aynı puana dayalı geri dönüş ancak Qwen adı, Türkçe veya İngilizce katalog adı ya da kayıtlı alternatif adla tam ve benzersiz eşleştiğinde ve ilgili kayıt model sınıfına bağlı olmayıp doğrulanmış profil içerdiğinde durdurulur. Qwen adı bu durumda doğrulanmamış aday olarak kalır. Ad karşılaştırması harf, Türkçe karakter ve noktalama farklarını normalleştirir. Tahminin kesinliğini yükseltmez ve profil seçmez.

| Geliştirme seti ve ölçüt | raw_90 | 20.22 · Dar kural | 20.23 · Katalog kuralı |
|---|---:|---:|---:|
| 36 görsel · Doğru nihai ad | 8/24 | 6/24 | 8/24 |
| Gerçek yiyecek veya içecekte yanlış nihai ad | 0/24 | 0/24 | 0/24 |
| Yemek dışı görselde yanlış nihai kabul | 4/12 | 2/12 | 4/12 |
| Gerçek yiyecek veya içecekte yanlış `not_food` | 2/24 | 2/24 | 2/24 |
| Belirsiz sonuç | 16/36 | 20/36 | 16/36 |
| Gösterilen adayların doğruluğu | 9/14 | 9/14 | 9/14 |
| 22 görsel · Doğru nihai ad | 3/9 | 3/9 | 3/9 |
| Gerçek yiyecek veya içecekte yanlış nihai ad | 1/9 | 0/9 | 1/9 |
| Yemek dışı görselde yanlış nihai kabul | 1/13 | 0/13 | 1/13 |
| Gerçek yiyecek veya içecekte yanlış `not_food` | 0/9 | 0/9 | 0/9 |
| Belirsiz sonuç | 10/22 | 12/22 | 10/22 |
| Gösterilen adayların doğruluğu | 3/8 | 3/8 | 3/8 |

20.22 ayrana verilen `lokum` kararını ve üç çizim yanlış kabulünü engelledi. 36 görsellik sette iki doğru tahmini de gizledi: pirinç pilavı ve enginar. Gizlenen sonuç yerine Qwen adını göstermek doğru aday sayısını artırmadı ve yemek dışı görsellerde daha fazla yanıltıcı aday üretti. Sınıf dışı kabul edilen tahminlerin de belirsize çevrildiği daha geniş varyant, 36 görsellik sette yanlış kabulleri sıfırlarken doğru nihai adları 3/24'e düşürdü.

20.23'te modelden bağımsız katalog kayıtlarına 11 tam ve benzersiz ad eşleşmesi bulundu. Hiçbiri puana dayalı MobileNet geri dönüşüyle kesişmedi. Bu yüzden kararlar değişmedi. Ayran örneğinde Qwen'in `Süt` adı tam eşleşmedi. Buna karşılık çilek illüstrasyonuna verilen `Çilek` ve sentetik pizza görseline verilen `Pepperoni Pizza` adları katalogda tekil sonuç buldu. Kuralın etkisini ölçmek için hedef dalı gerçekten tetikleyen ve gerçek ürün ile temsili ayıran yeni örnekler gerekiyor. İki deneysel kural da üretime alınmadı.

## Sınırlamalar ve üretim kararı

- 20, 36 ve 22 görsellik örneklemler küçüktür. Önceki geliştirme örneklerinin yeniden kullanımı, tatlı grubunda waffle ağırlığı ve son sınamada yalnızca iki gerçek içecek bulunması sonuçların kapsadığı çeşitliliği sınırlar.
- Açık çizimlerdeki başarı fotogerçekçi sentetiklere genellenemez. Şema bir yanıtı üç geçerli değerden biriyle sınırlar. Görselin kaynağına veya yiyecek olup olmadığına dair kanıt sağlamaz.
- Gerçek ürün biçimini doğru sınıflandırmak, yemeğin adını, tarifini, içeriğini veya uygun besin profilini doğrulamaz. Aday ve nihai karar puanları bu nedenle ayrı tutuldu.
- Süreler yerel model çağrılarına ve ölçülen aşamalara dayanır. Soğuk yükleme, hazır model ve ayrı koşular birbirinden ayrıldı. Koşullu süreler yeniden oynatma hesabıdır.
- Deneysel doğrulayıcı mevcut biçimiyle üretime önerilmez. Açık çizim engellemesinin yararı gözlendi. Fotogerçekçi sentetiklerin ve taklit nesnelerin yanlış doğrulanması ise sürüyor. Üretim A promptu, mevcut modeller ve raw_90 politikası kullanılıyor.
