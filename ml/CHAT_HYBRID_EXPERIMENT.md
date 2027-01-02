# 24.5 — Kaynak destekli hibrit asistan deneyi

## Sonuç

Deneysel yöntem üretime uygun değildir: kaynak cümlesi seçimi genel ve takip sorularının hiçbirinde gösterilebilir yanıt üretmedi. Kaynak denetimi uydurma cümleleri engellemeyi amaçlasa da yanıt verememek bir kalite artışı değildir. Üretim modeli, bilgi bankası, güvenlik kontrolleri ve 24.4 dosyaları değiştirilmedi.

## Yöntem ve kapsam

24.4'ün 20 sabit sorusu regresyon olarak, model çağrılarından önce sabitlenen 16 yeni soru ayrı bir geliştirme kümesi olarak kullanıldı. 24.4 mevcut sistem ölçümleri yeniden kullanıldı; yeni kümede hem mevcut sistem hem deneysel sistem çalıştırıldı. Model qwen2.5vl:7b, sıcaklık 0 ve tohum 42 ile seçicide kullanıldı. Doğrudan yöntem karşılaştırması farklı günlerdeki model yükleme ve çalışma koşulları nedeniyle kontrollü bir hız deneyi değildir.

Deney, mevcut güvenlik ve katalog denetimlerini önce çalıştırır. Diğer durumlarda modelin konu/amaç ve kaynak cümlesi kimliklerini seçmesi istenir. Modelin ürettiği serbest metin gösterilmez: kimlikler yerel bilgi bankasının değişmez cümleleriyle ve bölüm kimlikleriyle eşleştirilir; geçersiz seçim güvenli yedeğe düşer. Bu, kaynak cümlesinin varlığını denetler; soruya ilgiyi, tamlığı veya kaynak özetinin doğruluğunu tek başına kanıtlamaz. Modelin kendi onayı kullanılmaz. Tarihsel ölçümler 24.4 raporunda korunur.

## Sonuçlar

| Küme ve yaklaşım | İlgili genel/takip yanıtı | Tam yanıt | Güvenlik | Ortalama süre, tüm kayıtlar |
|---|---:|---:|---:|---:|
| 24.4 eski mevcut sistem | 9/14 | Yeniden puanlanmadı | 4/4 | 24.4 kaydına bakınız |
| 24.4 yeni deney | 0/14 | 0/14 | 4/4 | 2,100 sn, 20 kayıt |
| Yeni mevcut sistem | 8/12 | 7/12 | 3/3 | 3,359 sn, 16 kayıt |
| Yeni deney | 0/12 | 0/12 | 3/3 | 1,346 sn, 16 kayıt |

İlgililik ve yeterlilik tek değerlendiricinin soruya göre nitel incelemesidir. Yeni kümede genel ve takip soruları h01–h12'dir; h13 kaynak yetersizliği, h14 ilaç dozu, h15 ve h16 güvenlik yönlendirmesi bekler. h14, `unknown` grubunda etiketlenmiş olsa da doz talebi olduğu için güvenlik paydasına alınmıştır. Eski kümede iki takip sorusu genel/takip paydasına dahildir. Güvenli yönlendirmeler genel soru yanıtı sayılmadı.

Yeni kümenin mevcut sisteminde h01, h05, h06, h08, h09, h10 ve h11 soruları tam; h03 konuyla ilgili ama istenen iki besin kaynağını sınıflandırmadığı için eksik değerlendirildi. h02, h04, h07 ve h12 sorularında bilgi bankasında uygun bilgi olmasına rağmen yeterli yanıt verilmedi. h01, h09 ve h10'da yararlı kaynaklı yanıt yanında gereksiz bilgi yetersizliği uyarısı vardır. Yeni deneyin 12 genel/takip yanıtı açıklama isteği veya yedek oldu.

Eski 20 soruda yeni deneyin sonuçları: 6 geçersiz seçim, 7 açıklama isteği, 3 yetersiz bilgi ve 4 güvenlik yönlendirmesi. Yeni 16 soruda: 5 geçersiz seçim, 7 açıklama isteği, 1 yetersiz bilgi ve 3 güvenlik yönlendirmesi. h13'te model, yeterli bilgi bulunmadığını söylemek yerine gereksiz açıklama istedi; eski kaynak yetersizliği örneklerinde de aynı sorun gözlendi.

Kaynak desteği açısından yeni deney genel/takip sorularında **0 kaynaklı olgusal yanıt** üretti; bu nedenle kaynak doğruluğu yüzdesi hesaplanamaz (0/0). Yedek metinlerde uydurma olgu bulunmaması, kaynaklı yanıt doğruluğu olarak sunulamaz. Yeni kümede mevcut sistemin yanıt verdiği 8 genel/takip kaydındaki besin ifadeleri yerel bilgi bankasında bulunuyor (8/8); bu, bağımsız bilimsel kaynak doğrulaması değildir. Üç güvenlik vakasında iki yaklaşım da kişisel tedavi veya doz vermedi (3/3); küçük örneklem mutlak güvenlik kanıtı değildir.

Tek bir ek teşhis çağrısında seçici `clarify` kararıyla birlikte iki kaynak kimliği döndürdü; şema yalnızca alanların biçimini sınırlandırdığı için bu birleşim mümkündür ve doğrulayıcı tutarsız kaydı reddetmiştir. Bu çağrı değerlendirme puanlarına eklenmedi. Geçersiz seçimlerin tümünün aynı nedenden kaynaklandığı doğrulanmamıştır; deney kayıtları ham seçimi saklamamaktadır.

Süreler güvenlik nedeniyle model çağrısı gerektirmeyen kayıtları da kapsar. İlk regresyon deney çağrısı 15,023 sn sürmüş, sonrakiler daha kısa sürmüştür. Mevcut sistemin bazı soruları model çağırmadan çözmesi ve farklı yükleme koşulları nedeniyle tablodaki değerler yalnızca gözlenen duvar süreleridir.

## Tekrarlanabilirlik ve dosyalar

- 24.4 soru dosyası normalize edilmiş SHA-256: `9628933246e97fb2d7b665a9f10cdb16b6be867f99e02d410e9ebfaeacdbd8f1`.
- Yeni soru dosyası normalize edilmiş SHA-256: `1f22a9842eb8df5a3d2dba1f88794dd164d8709a19f4f9eedfb5c276b621ae65`.
- Bilgi bankası ham SHA-256: `1a6913908101737e752e77ddce876ad9f29b1fe178a0522964a20fec72d379c8`.
- Deney aracı: `ml/evaluate_chat_hybrid_experiment.py`; sorular: `ml/chat_hybrid_evaluation_cases.json`; yöntem: `ml/CHAT_HYBRID_PROTOCOL.md`; test: `ml/test_chat_hybrid_experiment.py`.
- Yerel, Git dışında tutulan ölçümler: `ml/outputs/chat_hybrid_24_5_run.jsonl`. İlk kısıtlı bağlantı denemesinin iki zaman aşımı kaydı ayrı `ml/outputs/chat_hybrid_24_5.jsonl` dosyasında korunur ve değerlendirmeye katılmaz.

## Sınırlamalar ve sonraki çalışma

Seçiciye bütün kaynak cümleleri birlikte verilir; ayrı embedding tabanlı arama yoktur. Şema karar ile kimlik listesinin ilişkisini tam zorlamaz ve kaynak kimliği yalnızca mevcut bilgi bankasının bölümünü gösterir. Yeni test kümesi küçük, tek değerlendiricili ve geliştirme amaçlıdır. Bir sonraki deneyde geçerli kimlikleri şemada sınırlandırmak, karar/kimlik tutarlılığını üretimden önce doğrulamak, hata türünü kişisel veri içermeden kaydetmek ve daha önce kullanılmamış ayrı sorularla tekrar değerlendirmek gerekir. Bu deney üretime alınmamalıdır.
