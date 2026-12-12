# NutriAI bağımsız değerlendirme sonuçları

## Özet

Filtrelenmiş bağımsız değerlendirmede 1.078 TurkishFoods-25 ID görseli ve 493 Food-5K Non-Food görseli kullanıldı. Dört sistem aynı 1.571 görsel üzerinde kayıtlı model çıktılarıyla değerlendirildi. raw_90, 479/1.078 ID görselini doğru tanıdı ve 513 yemek tahmininin 479'u doğrulandı. Legacy hibrit 107 tahminde 103 doğrulanmış sonuç verdi. raw_90 kapsamı artırdı, ancak daha fazla yanlış veya doğrulanamayan tahmin ve bir ek Non-Food yanlış kabulü üretti.

## Bağımsız test protokolü

[Bağımsız değerlendirme protokolü](INDEPENDENT_EVALUATION.md), kaynak ve metrik tanımlarını verir. Bu sonuçlar, çakışma denetiminin ardından sürümlendirilen `nutriai-independent-filtered-v1` kohortuna aittir. TurkishFoods-25 test bölümünden ID yemek görselleri ve Food-5K evaluation bölümünden Non-Food görselleri kullanıldı. Bağımsız OOD yemek kohortu bulunmadığı için geliştirme OOD örnekleri nihai değerlendirmeye katılmadı.

MobileNet ve Ollama her görsel için birer geçerli tahmin kaydı sağladı. MobileNet-only, Ollama-only, enerji eşiği kapalı legacy ve raw_90, bu aynı kayıtlar üzerinden karşılaştırıldı. Kurallar ve metrikler bağımsız tahminler görülmeden sabitlendi. Bağımsız sonuçlar üzerinden model optimizasyonu veya eşik seçimi yapılmadı.

## Veri ve bütünlük

- Filtreleme, bağımsız tahminler görülmeden uygulandı. 69 ID ve 7 Non-Food kaydı dışlandı. Eğitimle 8, geliştirmeyle 2 tam eşleşme dışlandı. Test içindeki tek tam tekrar çiftinden düşük indeksli örnek korundu. 11 tam eşleşmenin tümünde hem ham bayt hem RGB SHA-256 eşitti. 86 yakın aday satırı 80 benzersiz çifte indirildi. Eğitim veya geliştirmeye bağlı test örnekleri ile çözümlenmemiş test içi yakın bağlantıların bileşenleri ihtiyatlı biçimde dışlandı. Yakın adaylar kesin kopya olarak etiketlenmedi.
- Sonuç, filtrelenmiş protokol ve kohort özetleri doğrulandı. İki model için 1.571'er kayıt, toplam 3.142 başarı dosyası kontrol edildi. Kayıt özetleri, model kimlikleri, yapılandırma ve ham/işlenmiş görsel özetlerinin manifestle eşleştiği doğrulandı. Dört sistemin sonuçları mevcut kayıtlarla yeniden hesaplanıp mühürlü sonuçla karşılaştırıldı.
- Ollama için tek bir geçmiş `ValueError` kaydı bulunuyor. İşletim kaydına göre ilk çağrı geçersiz JSON üretti. Önbellek hata dosyası yanıt gövdesini veya süreyi saklamıyor. Aynı kimliğin sonraki geçerli predicted kaydı doğrulandı. Nihai veri kümesinde eksik başarı kaydı bulunmadı.
- Sonuç SHA-256: `8265f286eaa728de404430cf7aabda6e417b959e6c0198f3519f194d8d5af4fc`.
- Filtrelenmiş kohort SHA-256: `fe8b99d4778b9a0e1acc2af455db1b09305e480545d951f5c7f83cc7f63763d5`.
- Filtrelenmiş protokol SHA-256: `16ea79ca8e81622a002f5cff1601262d4fc3dd4d15a7167f267a927073483155`.
- Orijinal denetim SHA-256: `c0ff238b96ba17e50beba6608e944183ade142405972d7e1788a89c5a27a3cf9`.
- MobileNet checkpoint SHA-256: `6724be8e858d726b0a1d2e2004eaccca906e16a1a14ebf12c81a24cb8a786d3a`. Ollama model digest'i: `5ced39dfa4bac325dc183dd1e4febaa1c46b3ea28bce48896c8e69c1e79611cc`.
- Üretim politika manifesti: `59c8e1a07291d7de53901aa5f374c4c1910cddeb1b16d6c17c7366457d1c8893`. Kurallar 4C.2-v1, ham MSP eşiği 0,90, ham LogSumExp eşik değeri 4,639540178681511. Model ağırlığı diskte doğrulandı. Ollama digest'i kayıtlı yapılandırmadan doğrulandı.

## Dört yaklaşımın karşılaştırması

ID doğru tanıma tüm 1.078 ID görselini payda alır. Kabul doğruluğunun paydası yemek tahmini verilen örneklerdir. Kapsama, yanlış ve belirsizlik oranları birleştirilmiş 1.571 görsel üzerinden hesaplanır. Non-Food oranları 493 yemek dışı örneğe dayanır. Bilinen yanlış sütunu sözlükle doğrulanamayan adları ayrı tutar. Bu adlar kabul doğruluğunun paydasında kalır. Yemek görseline verilen not_food yanıtı doğru yemek tanıma sayılmaz.

### Oranlar

| Ölçüt | MobileNet-only | Ollama-only | Legacy hibrit | raw_90 hibrit |
|---|---:|---:|---:|---:|
| ID doğru yemek tanıma | 894/1078 (%82,93) | 138/1078 (%12,80) | 103/1078 (%9,55) | 479/1078 (%44,43) |
| Kabul doğruluğu | 894/1571 (%56,91) | 138/1070 (%12,90) | 103/107 (%96,26) | 479/513 (%93,37) |
| Yemek tahmini kapsamı | 1571/1571 (%100,00) | 1070/1571 (%68,11) | 107/1571 (%6,81) | 513/1571 (%32,65) |
| Bilinen yanlış yemek | 677/1571 (%43,09) | 96/1571 (%6,11) | 4/1571 (%0,25) | 26/1571 (%1,65) |
| Yanlış veya doğrulanamayan yemek | 677/1571 (%43,09) | 932/1571 (%59,33) | 4/1571 (%0,25) | 34/1571 (%2,16) |
| Belirsiz sonuç | 0/1571 (%0,00) | 18/1571 (%1,15) | 981/1571 (%62,44) | 575/1571 (%36,60) |
| Non-Food doğru tespit | 0/493 (%0,00) | 475/493 (%96,35) | 475/493 (%96,35) | 475/493 (%96,35) |
| Non-Food yanlış yemek kabulü | 493/493 (%100,00) | 8/493 (%1,62) | 0/493 (%0,00) | 1/493 (%0,20) |

### Karar sayıları

| Sistem | Doğru yemek | Bilinen yanlış | Doğrulanamayan | Belirsiz | not_food | Hata |
|---|---:|---:|---:|---:|---:|---:|
| MobileNet-only | 894 | 677 | 0 | 0 | 0 | 0 |
| Ollama-only | 138 | 96 | 836 | 18 | 483 | 0 |
| Legacy hibrit | 103 | 4 | 0 | 981 | 483 | 0 |
| raw_90 hibrit | 479 | 26 | 8 | 575 | 483 | 0 |

## MobileNet sınıflandırması

| Ölçüt | Bağımsız ID sonucu |
|---|---:|
| Top-1 | 894/1078 (%82,93) |
| Top-3 | 1017/1078 (%94,34) |
| Macro F1 | %82,69 (25 sınıfın aritmetik ortalaması) |

Precision paydası sınıfa tahmin edilen ID sayısıdır. Recall paydası gerçek sınıf desteğidir. F1, her sınıf için 2×TP / (tahmin edilen + destek) olarak hesaplandı.

### Sınıf bazlı sonuçlar

| Sınıf | Destek | Tahmin | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Aşure | 24 | 20 | 18 | 18/20 (%90,00) | 18/24 (%75,00) | 36/44 (%81,82) |
| Baklava | 37 | 43 | 34 | 34/43 (%79,07) | 34/37 (%91,89) | 68/80 (%85,00) |
| Biber Dolması | 56 | 46 | 42 | 42/46 (%91,30) | 42/56 (%75,00) | 84/102 (%82,35) |
| Börek | 76 | 71 | 59 | 59/71 (%83,10) | 59/76 (%77,63) | 118/147 (%80,27) |
| Çiğ Köfte | 26 | 35 | 24 | 24/35 (%68,57) | 24/26 (%92,31) | 48/61 (%78,69) |
| Enginar | 39 | 48 | 33 | 33/48 (%68,75) | 33/39 (%84,62) | 66/87 (%75,86) |
| Et Sote | 48 | 38 | 34 | 34/38 (%89,47) | 34/48 (%70,83) | 68/86 (%79,07) |
| Gözleme | 41 | 51 | 38 | 38/51 (%74,51) | 38/41 (%92,68) | 76/92 (%82,61) |
| Hamsi | 44 | 47 | 41 | 41/47 (%87,23) | 41/44 (%93,18) | 82/91 (%90,11) |
| Hünkar Beğendi | 26 | 25 | 23 | 23/25 (%92,00) | 23/26 (%88,46) | 46/51 (%90,20) |
| İçli Köfte | 47 | 47 | 44 | 44/47 (%93,62) | 44/47 (%93,62) | 88/94 (%93,62) |
| Ispanak | 19 | 18 | 15 | 15/18 (%83,33) | 15/19 (%78,95) | 30/37 (%81,08) |
| İzmir Köfte | 44 | 50 | 39 | 39/50 (%78,00) | 39/44 (%88,64) | 78/94 (%82,98) |
| Karnıyarık | 30 | 30 | 20 | 20/30 (%66,67) | 20/30 (%66,67) | 40/60 (%66,67) |
| Kebap | 72 | 66 | 49 | 49/66 (%74,24) | 49/72 (%68,06) | 98/138 (%71,01) |
| Kısır | 49 | 46 | 39 | 39/46 (%84,78) | 39/49 (%79,59) | 78/95 (%82,11) |
| Kuru Fasulye | 45 | 45 | 41 | 41/45 (%91,11) | 41/45 (%91,11) | 82/90 (%91,11) |
| Lahmacun | 24 | 18 | 16 | 16/18 (%88,89) | 16/24 (%66,67) | 32/42 (%76,19) |
| Lokum | 57 | 66 | 52 | 52/66 (%78,79) | 52/57 (%91,23) | 104/123 (%84,55) |
| Mantı | 52 | 45 | 44 | 44/45 (%97,78) | 44/52 (%84,62) | 88/97 (%90,72) |
| Mücver | 40 | 40 | 29 | 29/40 (%72,50) | 29/40 (%72,50) | 58/80 (%72,50) |
| Pirinç Pilavı | 48 | 51 | 43 | 43/51 (%84,31) | 43/48 (%89,58) | 86/99 (%86,87) |
| Simit | 43 | 47 | 40 | 40/47 (%85,11) | 40/43 (%93,02) | 80/90 (%88,89) |
| Taze Fasulye | 34 | 34 | 28 | 28/34 (%82,35) | 28/34 (%82,35) | 56/68 (%82,35) |
| Yaprak Sarma | 57 | 51 | 49 | 49/51 (%96,08) | 49/57 (%85,96) | 98/108 (%90,74) |

En yüksek F1: İçli Köfte (%93,62, n=47), Kuru Fasulye (%91,11, n=45), Yaprak Sarma (%90,74, n=57). En düşük F1: Karnıyarık (%66,67, n=30), Kebap (%71,01, n=72), Mücver (%72,50, n=40). Sınıfların destekleri 19–76 arasında değişiyor. Bu sıralamalar destek sayısıyla birlikte yorumlanmalıdır.

### MobileNet güven kalibrasyonu

| Ölçüt | T=1 | T=1,3337359826 | Sonra − önce |
|---|---:|---:|---:|
| NLL | 0,643303 | 0,581762 | -0,061541 |
| Multiclass Brier | 0,253752 | 0,245185 | -0,008567 |
| ECE (15 aralık) | 0,072429 | 0,035158 | -0,037271 |
| Ortalama güven | 0,896721 | 0,851485 | -0,045237 |

Aynı 1.078 ID örneği değerlendirildi. NLL doğal log kullanır. Brier, sınıflar üzerindeki kare hataların toplamının örnek başına ortalamasıdır. ECE 15 eşit genişlikli aralığa dayanır. Top-1, Top-3 ve Macro F1 sabit kaldı. Kalibre güven bu değerlendirmede ölçüldü. Üretim raw_90 kararı ham MSP kullanmaya devam ediyor.

## İşlem süreleri

| Model | Grup | Başarılı çağrı | Ortalama (s) | Medyan (s) | p95 (s) |
|---|---:|---:|---:|---:|---:|
| mobilenet | Tümü | 1571 | 0,011309 | 0,009008 | 0,017985 |
| mobilenet | ID | 1078 | 0,008927 | 0,008606 | 0,010990 |
| mobilenet | NON_FOOD | 493 | 0,016518 | 0,015259 | 0,021813 |
| ollama | Tümü | 1571 | 1,536063 | 1,511457 | 1,788119 |
| ollama | ID | 1078 | 1,570592 | 1,539535 | 1,822312 |
| ollama | NON_FOOD | 493 | 1,460563 | 1,444758 | 1,578654 |

MobileNet CUDA üzerinde RTX 4060 Laptop GPU ile, Ollama qwen2.5vl:7b ve sunucu sürümü 0.40.13 ile kaydedildi. Süreler başarılı model çağrıları içindir. Geçersiz JSON üreten ilk çağrının süresi saklanmadı. Veri aktarımı, görsel yükleme ve kullanıcıya yanıt verme dahil uçtan uca API süresi ölçülmedi.

## Geliştirme ve bağımsız test

| Sistem | dev_val ID doğru | Bağımsız ID doğru | dev_val kabul edilen ID doğruluğu | Bağımsız kabul edilen ID doğruluğu |
|---|---:|---:|---:|---:|
| MobileNet-only | 484/573 (%84,47) | 894/1078 (%82,93) | 484/573 (%84,47) | 894/1078 (%82,93) |
| Ollama-only | 80/573 (%13,96) | 138/1078 (%12,80) | 80/568 (%14,08) | 138/1062 (%12,99) |
| Legacy hibrit | 62/573 (%10,82) | 103/1078 (%9,55) | 62/65 (%95,38) | 103/107 (%96,26) |
| raw_90 hibrit | 230/573 (%40,14) | 479/1078 (%44,43) | 230/248 (%92,74) | 479/512 (%93,55) |

raw_90 Non-Food tespiti geliştirmede 119/120 (%99,17), bağımsız testte 475/493 (%96,35). Yanlış Non-Food kabulü 0/120 (%0,00) → 1/493 (%0,20).
MobileNet geliştirme Top-1 doğruluğu %84,47 ve bağımsız test Top-1 doğruluğu %82,93. Kalibrasyon sonrası ECE geliştirmede %3,3584, bağımsız testte %3,5158.

Geliştirme havuzunda 300 OOD yemek vardı. Bağımsız kümede OOD yemek bulunmadığı için geliştirmedeki 323/354 birleşik kabul doğruluğu ile bağımsız 479/513 oranı doğrudan eşdeğer değildir. Yukarıdaki ID karşılaştırması aynı tür örneklerle sınırlıdır. Geliştirme OOD verileri üzerinde önceki keşifsel analizler yapıldı.

## Bilimsel yorum ve kullanıcı deneyimi

- raw_90, legacy'ye göre 376 ek doğru yemek tahmini ve 406 daha az belirsiz yanıt üretti. Kabul doğruluğu %96,26'dan %93,37'ye düştü. Yanlış veya doğrulanamayan tahminler 4'ten 34'e yükseldi. Bu sonuç daha geniş kapsama karşılığında daha sık kullanıcı doğrulaması gerektirebilecek tahminler olduğunu gösteriyor.
- Kabul doğruluğu, yemek tahmini verilen örneklerdeki doğruluktur. raw_90 için bu ölçüm 479/513 (%93,37). ID doğru tanıma, tahmin verilmeyenler dahil tüm ID örneklerini esas alır ve 479/1.078 (%44,43) olarak ölçülmüştür. Yemek doğru tanıma ve Non-Food doğru tespiti birlikte sayılırsa 954/1.571 (%60,73) doğru sonuç vardır. Bu birleşik sonuç kohort oranına bağlıdır.
- MobileNet-only ID'de güçlü bir kapalı sınıf referansı sağladı. Yemek dışı 493 örneğin tamamına bir yemek sınıfı verdi. Uygulamada yalnızca yüksek ID doğruluğuna bakmak, bu yanlış kabulleri gözden kaçırır.
- Ollama-only için 836 yemek tahmini sabit sözlükte doğrulanamadı. Bu adlar kesin yanlış olarak yorumlanamaz. Ölçüm, Türkçe ve İngilizce ifade çeşitliliğine ve sözlüğün kapsamına duyarlı. Geçersiz JSON tekrar denemeyle düzeldi. Aynı görselde adlandırmanın tekrarlar arasında ne ölçüde değiştiği bu bağımsız deneyde ölçülmedi.
- raw_90 yine 575 belirsiz sonuç verdi. Kullanıcı açısından belirsizlik, kesin yemek veya kalori göstermeden yeniden fotoğraf çekme ya da adı doğrulama gereksinimi demektir. Çevrimdışı karar metriği, besin değeri doğruluğunu veya Flutter deneyimini ölçmez.
- İhtiyatlı dışlama benzer ancak farklı görüntüleri de çıkarmış olabilir. Yakın kopya denetimi kalan tüm olası sızıntıları kesin olarak dışlayamaz. 76 dışlama, sınıf dengesini ve verinin kapsadığı görsel çeşitliliği etkiler. Bağımsız sonuçlar filtrelenmiş ID ve Non-Food kohortlarıyla sınırlıdır.

## Yeniden üretme

Komutları proje kökünde PowerShell ile çalıştırın. Betikler, daha önce hazırlanmış yerel TurkishFoods-25 Arrow dosyalarını, Food-5K arşivini, dondurulmuş 4C/4D deney manifestlerini ve mevcut Python ortamını kullanır. Bu yerel girdiler ve model ağırlıkları depoda dağıtılmaz. İsteğe bağlı `--archive` argümanına Food-5K arşivinin yerel konumu verilebilir. Koleksiyon sırasında ilgili modelin kurulu olması gerekir. Ollama koleksiyonu, çalışan yerel Ollama servisine bağlanır.

**Mevcut, doğrulanmış önbellekten metrikleri yeniden hesaplamak** için aşağıdaki komut yeterlidir. Bu komut model çıkarımı çalıştırmaz.

```powershell
& .\ml\.venv\Scripts\python.exe -B .\ml\filter_independent_test.py evaluate --approved
```

**Aynı protokolü başlangıçtan uygulamak** için aşağıdaki adımlar, bağımsız veri erişimi ve model çıkarımı için ayrıca onay verilmiş bir çalıştırmaya aittir. `prepare` denetim manifestini üretir. Beklenen tam çakışmalar nedeniyle koleksiyonun engellendiğini bildiren sıfır dışı çıkış kodu verebilir. Orijinal denetim bu durumda korunur. Sonraki ayrı `filter` komutu yalnız raporda belgelenen orijinal denetim ve sabit kurallarla eşleştiğinde filtrelenmiş kohortu üretir. Koleksiyon komutları kesinti halinde aynı parametrelerle tekrar çalıştırılabilir.

```powershell
& .\ml\.venv\Scripts\python.exe -B .\ml\evaluate_independent_test.py protocol
& .\ml\.venv\Scripts\python.exe -B .\ml\evaluate_independent_test.py prepare --approved
& .\ml\.venv\Scripts\python.exe -B .\ml\filter_independent_test.py filter
& .\ml\.venv\Scripts\python.exe -B .\ml\filter_independent_test.py collect --approved --model mobilenet
& .\ml\.venv\Scripts\python.exe -B .\ml\filter_independent_test.py collect --approved --model ollama
& .\ml\.venv\Scripts\python.exe -B .\ml\filter_independent_test.py evaluate --approved
```

Yukarıdaki SHA-256 özetleri yayınlanan koşunun kayıtlarına aittir. Mevcut kayıtların yeniden değerlendirilmesi aynı metrikleri verir. Baştan model çıkarımı yapılırsa süreler ve Ollama metin yanıtları değişebilir. Bu nedenle yeni koşudan bayt düzeyinde aynı sonuç özeti beklenmez.
