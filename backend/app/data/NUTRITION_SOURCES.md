# NutriAI yerel besin kataloğu

`foods.v1.json`, şema sürümü **1.0.0** ve katalog sürümü **1.3.0** olan yerel referans kataloğudur. Katalog API'si (`GET /api/food/catalog`) ve porsiyon hesaplama servisi (`POST /api/food/nutrition/calculate`) bu dosyayı kullanır. 1.3.0, önceki 91 kaydı, 88 profilin kimliklerini ve kaynak değerlerini korur.

Katalog **91 yemek, içecek ve tatlı kaydı ile 89 doğrulanmış profil** içerir. MobileNet'e bağlı 25 yemek ve bunların önceki yedi profili korunur; hamsi için ayrı bir konserve ürün varyantı eklenmiştir. Kalan 66 kaydın `model_class` değeri `null`. Öğün geçmişi, kaydedildiği andaki besin değerleri ve kaynak metaverisini kendi anlık görüntüsünden okur.

**Profilsiz kalan 17 yemek** Aşure, Biber Dolması, Börek, Çiğ Köfte, Et Sote, Gözleme, Hünkâr Beğendi, İçli Köfte, İzmir Köfte, Karnıyarık, Kebap, Kısır, Lahmacun, Lokum, Mantı, Mücver ve Simit. Bu tarifler için uygun, yeniden dağıtımı doğrulanmış referans bulunmadığı için `profiles` boş ve `nutrition_available` değeri `false` kalır. Alternatif adlar manuel katalog aramasını destekler. Yemek ve profil seçimi açık onay gerektirir.

### 1.3.0: konserve hamsi varyantı

FNDDS kodu `26101110` için Foods and Beverages tablosundaki ad `Fish, anchovy`; Ingredients tablosundaki tek bileşen `Fish, anchovy, european, canned in oil, drained solids` kaydıdır. Nutrient Values tablosunda 100 g süzülmüş yenilebilir ürün için sırasıyla 210 kcal enerji, 28,89 g protein, 0 g toplam karbonhidrat, 9,71 g yağ ve 0 g lif bulunur; bu sıfırlar kaynak değerleridir. Kullanılabilir karbonhidrat `null` kalır. Bu belirli konserve ürüne ait referans hamsi tava, fırında veya taze hamsiye genellenmez. Ürün onayı gerekir; kaynakta sodyum içeriği yüksektir.

## Kaynak ve izlenebilirlik

Kaynak **USDA Food and Nutrient Database for Dietary Studies (FNDDS) 2021–2023 At A Glance**, Ekim 2024 sürümüdür. FDC ID yalnızca 6.2.B’de doğrudan doğrulanan baklava ve pirinçli etsiz yaprak sarma için kaydedildi. Diğer 87 profilde alan `null`. Yeni profiller özgün FNDDS gıda kodunu ve resmî veri sürümü sayfasını taşır. USDA FoodData Central besin verileri CC0 1.0 kapsamında sunulur. USDA’nın önerdiği atıf katalogda saklanır. [USDA ARS FNDDS tabloları](https://www.ars.usda.gov/northeast-area/beltsville-md-bhnrc/beltsville-human-nutrition-research-center/food-surveys-research-group/docs/fndds-download-databases/) · [USDA FDC lisansı](https://fdc.nal.usda.gov/api-guide/)

44 aday için yerel çalışma kitaplarının SHA-256 özetleri aşağıdaki değerlerle karşılaştırıldı. Foods and Beverages ve Nutrient Values tablolarındaki tekil satırlar, Ingredients bileşenleriyle sekiz haneli gıda kodu üzerinden birleştirildi. Özgün kaynak adı, tarif kapsamı ve beş besin değeri 11.3 aday tablosuyla yeniden karşılaştırıldı. Yeni profiller kaynak tarif kapsamını kaydeder. Örneğin Tabule ve Spanakopita ayrı yemeklerdir. Pepperonili pizza profili orta kalınlıkta restoran pizzası içindir. FNDDS kayıtları belirli bir Türk ev veya restoran tarifinin ölçümünü temsil etmez.

> U.S. Department of Agriculture, Agricultural Research Service. 2024. USDA Food and Nutrient Database for Dietary Studies 2021–2023.

| Resmî 2021–2023 At A Glance çalışma kitabı | Bayt | SHA-256 |
|---|---:|---|
| [Foods and Beverages.xlsx](https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20Foods%20and%20Beverages.xlsx) | 267140 | `ae7e41d348ff0c9d63199c12746c9dfa8ee1444ce2efb32b824ae191814d7d15` |
| [FNDDS Ingredients.xlsx](https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20FNDDS%20Ingredients.xlsx) | 1047224 | `0281173c2b4ecf758994d55038d3ec66c7752bade5219e796343205408557781` |
| [FNDDS Nutrient Values.xlsx](https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20FNDDS%20Nutrient%20Values.xlsx) | 2186108 | `518ea282df6e9dc949cbcfff0e95d458ae479ce7b19244fd36e66457939ea77a` |

Çalışma kitapları yerel `ml/data/nutrition/usda_fndds_2021_2023/` klasöründe Git dışında tutulur. Normal katalog testleri Excel dosyalarına ihtiyaç duymaz.

### 1.2.0 kapsamı

37 yeni profil, aynı sürümün Foods and Beverages, Ingredients ve Nutrient Values tablolarında özgün gıda kodu üzerinden yeniden karşılaştırıldı. Katalog, her profilde kaynak adını, kodunu, hazırlanışı ve uygulanabilirlik sınırını gösterir.

| Grup | Yeni kayıt | Yeni profil | Varyant örnekleri |
|---|---:|---:|---|
| Yemek | 6 | 10 | Sushi rulosu ve nigiri, fast food ve restoran patatesi, sossuz Sezar, sade waffle, beyaz ekmekte dana sosis, dana etli ve tavuklu taco |
| İçecek | 10 | 16 | Sade kahve ve şekerli hazır kahve, süt türüne göre latte, sıcak ve soğuk siyah çay, şekerli veya tatlandırıcılı tarifler, normal ve diyet kola |
| Tatlı | 6 | 11 | Standart ve yumuşak servis dondurma, cheesecake çeşitleri, kaplamasız brownie, iki farklı puding karışımı, flan ve sossuz meyve salatası |

İçecek değerleri de 100 g yenilebilir ürüne aittir. Porsiyon yalnızca gramla hesaplanır. Yoğunluk veya hacim dönüşümü uygulanmaz. Birden fazla profil olduğunda süt türü, tatlandırma ve tarif kapsamı kullanıcı tarafından seçilir. Türk kahvesi, ayran ve Türk sütlacı için uygun profil doğrulanmadığından yakın yabancı tarifler bu adlarla eklenmedi.

## Besin alanları ve kullanım kapsamı

Referans ağırlık tüketime hazır ürünün **100 g yenilebilir kısmıdır**. FNDDS kompozisyonu porsiyon hesabında yaklaşık referans sağlar. NutriAI bu değerler için laboratuvar ölçümü yapmadı. Fotoğraf porsiyon gramajı sağlamaz. Her profil için yemek ve varyant kullanıcı tarafından onaylanmalı, gramaj kullanıcı tarafından girilmelidir. Model tahmini tek başına profil seçimini yetkilendirmez.

| Katalog alanı | Kaynak başlığı | Birim | FDC besin kimliği |
|---|---|---|---:|
| `energy_kcal` | Energy (kcal) | kcal | 1008 |
| `protein_g` | Protein (g) | g | 1003 |
| `carbs_total_g` | Carbohydrate (g) | g | 1005 |
| `carbs_available_g` | Ayrı sütun bulunmuyor | g | — |
| `fat_g` | Total Fat (g) | g | 1004 |
| `fiber_g` | Fiber, total dietary (g) | g | 1079 |

Toplam karbonhidrat farktan hesaplanır ve diyet lifini içerir. Kullanılabilir karbonhidrat 89 profilde de `null`. Eksik bir değer sıfıra çevrilmez. Lif çıkarılarak kullanılabilir karbonhidrat türetilmez. Enerji doğrudan kaynak sütunundan alınır. [USDA karbonhidrat tanımı](https://fdc.nal.usda.gov/faq/) · [USDA besin kodları](https://www.ars.usda.gov/ARSUserFiles/80400530/pdf/fndds/2019_2020_FNDDS_Doc.pdf#page=43)

| Profil | FNDDS kodu | Kapsam |
|---|---|---|
| Karışık kuruyemişli baklava (USDA referansı) | `53441110` | Doğrudan referans. Kaynakta `Kadayif` ek açıklaması bulunur. Belirli bir yöresel baklava çeşidine atanmaz. |
| Zeytinyağlı pirinçli yaprak sarma (etsiz) | `58161510` | Doğrudan referans. Etli yaprak sarmaya uygulanmaz. |
| Sade haşlanmış enginar | `75100750` | Belirli varyant. Garnitürlü ve zeytinyağlı enginara uygulanmaz. |
| Yağla pişirilmiş sade ıspanak | `72125217` | Belirli varyant. Soğanlı, pirinçli veya kıymalı yemeğe uygulanmaz. |
| Yağ eklenmiş sade kuru beyaz fasulye | `41101110` | Belirli varyant. Salçalı veya etli sulu yemeğe uygulanmaz. |
| Tereyağı eklenmiş sade beyaz pirinç | `56205004` | Belirli varyant. Şehriyeli, et sulu veya farklı yağ oranlı pilava genellenmez. |
| Yağla pişirilmiş sade taze fasulye | `75205044` | Belirli varyant. Domatesli, soğanlı veya etli yemeğe uygulanmaz. |

`source_verification` besin kaydının doğrulandığını, `match_scope` ise referansın tarif kapsamını belirtir. Her iki kapsamda da `requires_user_confirmation: true` geçerlidir.

### Önceki API ile Excel karşılaştırması

Sıra enerji, protein, toplam karbonhidrat, toplam yağ ve lif şeklindedir.

| Kayıt | Önceki USDA API sonucu | Excel hücre değeri |
|---|---|---|
| Baklava, FDC 2708044 | 440 / 6,58 / 37,6 / 29,3 / 2,50 | 440 / 6,58 / 37,55 / 29,34 / 2,50 |
| Pirinçli yaprak sarma, FDC 2709064 | 168 / 2,28 / 13,9 / 12 / 3,1 | 168 / 2,28 / 13,88 / 11,95 / 3,1 |

Farklar önceki API çıktısının gösterim hassasiyetiyle uyumludur. Katalog yedi kaydın da Excel hücrelerini temel alır. Yalnızca kayan nokta gösterim artıkları temizlendi. Bu aşamada yeni API sorgusu yapılmadı.

## Yeni profil ekleme

1. Kaynak sürümünü, özgün kayıt adını, kimliğini, erişim bağlantısını ve yeniden dağıtım koşullarını doğrula.
2. Bileşenleri, hazırlama yöntemini, yenilebilir temeli ve tarif varyantını incele. Profilin hangi yemeklere uygulanabileceğini açıkça yaz.
3. Kaynak değerlerini ve birimlerini doğrula. Tariften hesaplanan bir profil için bileşen kayıtlarını, yenilebilir ölçülmüş son gramajı veya gerekçelendirilmiş yayımlanmış verimi ve kullanılan hesaplama yöntemini belgele.
4. Kararlı yemek kimliğini koru, benzersiz profil kimliği ata, kullanıcı onayını zorunlu tut ve katalog sürümünü ve bütünlük testlerini güncelle.

Önceki araştırmada TürKomp’ta aşure, baklava, lokum ve simit için güçlü adaylar bulundu. Yeniden dağıtım izni doğrulanana kadar bu profiller kataloğa aktarılmayacaktır. TürKomp besin değerleri bu dokümana alınmadı.
