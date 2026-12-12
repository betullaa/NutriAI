# 5.1 Bağımsız değerlendirme protokolü

## Kapsam

- TurkishFoods-25 yerel test Arrow bölümü, 1.147 ID görseli.
- Food-5K yerel ZIP arşivinin evaluation bölümündeki 500 Non-Food üyesi. Arşiv özetinin eşleşmesi yerel arşiv sürekliliğini kanıtlar. EPFL’nin resmi arşiviyle bayt eşitliği kanıtı değildir.
- Bağımsız OOD yemek kohortu mevcut değil. Geliştirme OOD verileri bağımsız sonuçlara dahil edilmez.

5.1 aşamasında arşiv üyeleri, test Arrow satırları ve bağımsız etiketler açılmaz. 5.1’de çalıştırılan `protocol` komutu yalnızca mevcut deney manifestlerini doğrular ve değerlendirme yöntemini dondurur.

## İzolasyon sırası

1. Onaydan sonra `prepare`, sabit Arrow yolunu ve hazırlık raporunda kayıtlı Food-5K ZIP özetini kullanır. ZIP merkezi dizini mevcut güvenlik işlevleriyle doğrulanır. Yalnızca evaluation Non-Food üyelerinin baytları okunur. İndirme ve arşivden dosya çıkarma yapılmaz.
2. Ham bayt SHA-256 ve uyumluluk RGB SHA-256, eğitimde kullanılan 8.507 kayıtla, dört geliştirme indeksiyle, incelenmiş Food-5K ve Wikimedia staging kayıtları ve geliştirme stres örnekleriyle karşılaştırılır. İki bağımsız kohort arasında ve kendi içlerinde de karşılaştırma yapılır.
3. EXIF yönü düzeltilmiş pHash ve dHash karşılaştırması, sırasıyla Hamming uzaklığı ≤10 ve ≤8 olan yakın kopya adaylarını kaydeder. Adaylar yalnızca inceleme işaretidir. Eşleşme sayıları ve referans parmak izi çıkarım öncesinde dondurulur.
4. Tam çakışma varsa koleksiyon durur. Yakın kopya adayı varsa onay yalnızca bütün adaylar model çıktısı görülmeden incelendiğinde ve doğrulanmış çakışma kalmadığında verilir. `--reviewed-audit` değeri, incelenen kohort manifestinin SHA-256 özetidir. Gerçek yakın kopya bulunursa kohort hakkında yeni bir karar gerekir. Betik kendi kendine örnek çıkarmaz veya eşik değiştirmez.
5. Koleksiyon ayrı `ml/outputs/nutriai-independent-v1` dizininde tutulur. Her motor için tek yapılandırma ve her kayıt için atomik bir başarı dosyası kullanılır. Hata dosyaları tekrar denenebilir. Kesinti sonrasında geçerli kayıtlar kullanılır. Farklı model kimliği, cihaz veya ön işleme yapılandırmasıyla sonuçlar aynı koleksiyona karıştırılmaz. Tek koleksiyon kilidi eşzamanlı model çalıştırmalarını engeller.

## Sabit metrikler

| Ölçüt | Kapsam ve payda |
|---|---|
| Top-1 ve Top-3 doğruluk | MobileNet, tüm 1.147 ID örneği |
| Macro F1 | MobileNet ID, 25 sabit sınıfın eşit ağırlıklı ortalaması |
| NLL, Brier ve ECE | MobileNet ID, aynı kayıtlar, T=1 ve 4C.1 sabit sıcaklığı. NLL doğal log kullanır. Brier sınıflar üzerindeki toplam karesel hata ortalamasıdır. ECE 15 eşit genişlikte aralık kullanır |
| ID doğru yemek tanıma | Doğru yemek etiketi / tüm ID örnekleri, reddedilenler dahil |
| Kabul doğruluğu | Doğru yemek etiketi / yemek tahmini verilen örnekler |
| Kapsama, belirsizlik, yanlış tahmin | İlgili sonuç / raporlanan grubun tamamı. Birleşik sonuçta payda 1.647. Sözlükle doğrulanamayanlarla bilinen yanlışlar ayrı verilir. Muhafazakâr birleşik ölçüt ikisini de içerir |
| Non-Food doğru tespit ve yanlış kabul | Sırasıyla `not_food` ve `predicted` / tüm 500 Non-Food örneği |
| İşlem süresi | Her model ve veri grubu için geçerli, tamamlanmış çağrıların ortalama, medyan ve p95 süresi. Ağ uçtan uca süresi ve başarısız deneme maliyeti bu ölçüme dahil değildir |

Top-3 ve kalibrasyon ölçümleri MobileNet’e özgüdür. MobileNet-only, Ollama-only, enerji eşiği kapalı legacy ve raw_90, aynı iki model kaydından değerlendirilir. Değerlendirme sözlükleri 4D.1 ile aynıdır. Dört sistemin de paydalarına aynı örnekler girer. Eksik veya bozuk başarı kayıtları varsa rapor oluşturulmaz.

## Onaydan sonra, proje kökünde

Her komut PowerShell’de tek satırdır. `--archive` verilmezse `Downloads/archive.zip` kullanılır. İşlem kesilirse aynı koleksiyon komutu aynı ayarlarla tekrar çalıştırılır.

```powershell
& .\ml\.venv\Scripts\python.exe -B .\ml\evaluate_independent_test.py prepare --approved
& .\ml\.venv\Scripts\python.exe -B .\ml\evaluate_independent_test.py collect --approved --model mobilenet
& .\ml\.venv\Scripts\python.exe -B .\ml\evaluate_independent_test.py collect --approved --model ollama
& .\ml\.venv\Scripts\python.exe -B .\ml\evaluate_independent_test.py evaluate --approved
```

Yakın adaylar varsa koleksiyon ve değerlendirme komutlarına yalnızca inceleme tamamlandıktan sonra `--reviewed-audit <manifest-SHA256>` eklenir. Ollama koleksiyon komutu mevcut yerel servise bağlanır. Betik servis başlatmaz veya model indirmez.
