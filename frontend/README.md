# NutriAI Flutter istemcisi

Flutter istemcisi yemek analizi, besin profili ve porsiyon seçimi, manuel besin girişi, yerel öğün geçmişi, profil ve sohbet ekranlarını içerir. Kurulum ve çalıştırma için [Türkçe proje README'sine](../README.tr.md) veya [English README](../README.md) dosyasına bakın.

Profil ve öğünler `shared_preferences` ile yerel olarak saklanır; şifreleme garantisi veya çoklu sekme arasında eşzamanlı yazma garantisi yoktur. Tarayıcı verilerini temizlemek yerel kayıtları silebilir. Kullanıcı onayı olmadan öğün kaydedilmez ve doğrulanmamış manuel besin değerleri katalog verisi olarak sunulmaz.

İstemci şu anda backend'e `127.0.0.1:8000` üzerinden bağlanır. Bu adres Android cihazda cihazın kendisini gösterir; farklı bir makinedeki sunucuya bağlantı ayrıca yapılandırılıp test edilmelidir.

```powershell
flutter pub get
flutter run -d chrome --web-port 7358
flutter test --no-pub
dart analyze --fatal-infos
```
