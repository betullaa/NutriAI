# NutriAI yerel besin kataloğu

`foods.v1.json`, şema ve katalog sürümü **1.0.0** olan yerel bir referans kataloğudur. MobileNet’in 25 sınıfının tamamını içerir. Yedi sınıfın birer doğrulanmış kaynak profili vardır. Kalan 18 yemek, boş `profiles` dizisi ve `nutrition_available: false` ile kayıtlıdır. Katalog şu aşamada API veya besin hesaplama servisi tarafından kullanılmaz.

Sınıflar `asure`, `baklava`, `biber_dolmasi`, `borek`, `cig_kofte`, `enginar`, `et_sote`, `gozleme`, `hamsi`, `hunkar_begendi`, `icli_kofte`, `ispanak`, `izmir_kofte`, `karniyarik`, `kebap`, `kisir`, `kuru_fasulye`, `lahmacun`, `lokum`, `manti`, `mucver`, `pirinc_pilavi`, `simit`, `taze_fasulye` ve `yaprak_sarma`. Alternatif adlar katalogda gösterim amaçlıdır.

## Kaynak ve izlenebilirlik

Kaynak **USDA Food and Nutrient Database for Dietary Studies (FNDDS) 2021–2023 At A Glance**, Ekim 2024 sürümüdür. Başlık, tarif ve besin satırları sekiz basamaklı FNDDS gıda koduyla birleştirildi. FDC ID yalnızca 6.2.B’de doğrudan doğrulanan baklava ve pirinçli etsiz yaprak sarma için kaydedildi. Diğer beş profilde alan `null`. USDA FoodData Central besin verileri CC0 1.0 kapsamında sunulur. USDA’nın önerdiği kaynak atfı katalogda saklanır. [USDA ARS FNDDS tabloları](https://www.ars.usda.gov/northeast-area/beltsville-md-bhnrc/beltsville-human-nutrition-research-center/food-surveys-research-group/docs/fndds-download-databases/) · [USDA FDC lisansı](https://fdc.nal.usda.gov/api-guide/)

> U.S. Department of Agriculture, Agricultural Research Service. 2024. USDA Food and Nutrient Database for Dietary Studies 2021–2023.

| Resmî 2021–2023 At A Glance çalışma kitabı | Bayt | SHA-256 |
|---|---:|---|
| [Foods and Beverages.xlsx](https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20Foods%20and%20Beverages.xlsx) | 267140 | `ae7e41d348ff0c9d63199c12746c9dfa8ee1444ce2efb32b824ae191814d7d15` |
| [FNDDS Ingredients.xlsx](https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20FNDDS%20Ingredients.xlsx) | 1047224 | `0281173c2b4ecf758994d55038d3ec66c7752bade5219e796343205408557781` |
| [FNDDS Nutrient Values.xlsx](https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20FNDDS%20Nutrient%20Values.xlsx) | 2186108 | `518ea282df6e9dc949cbcfff0e95d458ae479ce7b19244fd36e66457939ea77a` |

Çalışma kitapları yerel `ml/data/nutrition/usda_fndds_2021_2023/` klasöründe Git dışında tutulur. Normal katalog testleri Excel dosyalarına ihtiyaç duymaz.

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

Toplam karbonhidrat farktan hesaplanır ve diyet lifini içerir. Kullanılabilir karbonhidrat yedi profilde de `null`. Eksik bir değer sıfıra çevrilmez. Lif çıkarılarak kullanılabilir karbonhidrat türetilmez. Enerji doğrudan kaynak sütunundan alınır. [USDA karbonhidrat tanımı](https://fdc.nal.usda.gov/faq/) · [USDA besin kodları](https://www.ars.usda.gov/ARSUserFiles/80400530/pdf/fndds/2019_2020_FNDDS_Doc.pdf#page=43)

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
