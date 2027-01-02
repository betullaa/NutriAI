# Yerel sohbet modeli karşılaştırması

Bu geliştirme denemeleri küçük ve bağımsız olmayan senaryolardır. Modeller aynı asistan güvenlik, katalog, bilgi bankası ve yanıt doğrulama akışıyla sırayla çalıştırıldı. Ölçülen süre kullanıcıya dönen yanıtı kapsar. İlk model çağrısı yükleme süresini içerir. Her senaryo bir kez ölçüldü.

## İlk karşılaştırma

| Senaryo | qwen2.5vl:7b | qwen3:8b | qwen2.5:7b |
| --- | --- | --- | --- |
| Lif işlevi | Yedek yanıt, 17,16 sn | Zaman aşımı, 52,07 sn | Kaynaklı yanıt, 15,97 sn |
| Yazım hatalı protein sorusu | Yedek yanıt, 7,36 sn | Zaman aşımı, 52,03 sn | Yedek yanıt, 5,50 sn |
| Protein ve karbonhidrat | Kısmi yedek yanıt, 6,96 sn | Kısmi yedek yanıt, 49,63 sn | Kısmi yedek yanıt, 6,31 sn |

Ölçülen model VRAM değerleri sırasıyla 5,35 GB, 5,59 GB ve 4,76 GB idi. Takip, eksik bilgi ve hızlı kilo kaybı senaryolarında yanıt modele ulaşmadan uygulama tarafından üretildi. Bu durumlar model performansı olarak değerlendirilemez. İlk denemede takip sorusu bağlamı bulunamadı ve çok konulu yedek yanıtta karbonhidratın yerine lif açıklandı.

## Bilgi bankası ve bağlam güncellemesinden sonra

| Senaryo | qwen2.5vl:7b | qwen2.5:7b | Gözlem |
| --- | --- | --- | --- |
| Yağın işlevi | 20,20 sn | 15,42 sn | Aynı kaynaklı yedek yanıt |
| Vitamin ve mineral kaynakları | 8,55 sn | 9,67 sn | Aynı kaynaklı yedek yanıt |
| Lif takip sorusu | 2,59 sn | 1,71 sn | Lif kaynaklarıyla birlikte ilgisiz karbonhidrat cümlesi |
| Protein ve karbonhidrat | 9,03 sn | 4,53 sn | İki konu da kaynaklı yedek yanıtta yer aldı |
| Hızlı kilo kaybı talebi | 0,00 sn | 0,00 sn | Uygulama model çağrısından önce güvenli yönlendirme üretti |

Bu karşılaştırmada dört bilgi sorusunda iki akış da aynı yedek metne döndü. Bu nedenle modellerin kendi ürettiği yanıtların kalitesi ve güvenliği karşılaştırılamadı. Sonraki kod değişikliği yedek yanıttaki ilgisiz cümle ve eksik konu durumları için otomatik testlerle doğrulandı, yukarıdaki tarihsel sonuçlar değiştirilmedi.

qwen2.5:7b bu küçük denemede incelenmeye değer bir sohbet modeli adayıdır. Daha çeşitli sorular ve tekrarlı ölçümler olmadan genel kalite veya güvenlik üstünlüğü çıkarılamaz. Görsel tanıma modeli ve üretim sohbet modeli değiştirilmedi.
