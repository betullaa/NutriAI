# NutriAI Backend

Python 3.13+ ve FastAPI ile geliştirilmiş beslenme asistanı API.

> **Not:** Yemek tanıma, besin değeri hesaplama ve AI sohbet servisleri
> şu an iskelet (placeholder) olarak tanımlıdır. Gerçek AI entegrasyonu
> sonraki aşamada eklenecek.

## Kurulum

```bash
# 1. Sanal ortam oluşturun
python -m venv venv
venv\Scripts\activate

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Ortam değişkenlerini ayarlayın
copy .env.example .env
# .env dosyasını düzenleyip gerekli değerleri girin

# 4. Sunucuyu başlatın
uvicorn app.main:app --reload
```

API dokümanı: http://localhost:8000/docs

## Ortam Değişkenleri (.env)

**ÖNEMLİ:** `.env` dosyası hassas bilgiler (API anahtarları vb.) içerebilir.
Bu dosya, projenin **kök `.gitignore`** dosyası oluşturulup `.env` girişinin
mevcut olduğu doğrulanana kadar **oluşturulmamalıdır**. Aksi halde gizli
bilgiler yanlışlıkla Git geçmişine kaydedilebilir.

Adımlar:
1. Önce kök `.gitignore` dosyasında `.env` satırının bulunduğunu doğrulayın.
2. Ardından `copy .env.example .env` ile `.env` dosyasını oluşturun.
3. `.env` dosyasını düzenleyip gerekli değerleri girin.

## API Endpoint'leri

| Metod | Yol | Açıklama | Durum |
|-------|-----|----------|-------|
| GET | `/` | API durumu | ✅ Aktif |
| GET | `/health` | Sağlık kontrolü | ✅ Aktif |
| POST | `/api/food/analyze` | Yemek fotoğrafı analizi | 🔲 İskelet |
| POST | `/api/chat/send` | Beslenme asistanı sohbet | 🔲 İskelet |

## CORS Yapılandırması

CORS (Cross-Origin Resource Sharing) ayarı **yalnızca Flutter web istemcisi**
için gereklidir. Tarayıcı güvenlik politikaları gereği, farklı bir origin'den
(ör. `localhost:8080`) API'ye istek gönderilirken CORS başlıkları zorunludur.

**Şu an izin verilen origin'ler (geliştirme ortamı):**
- `http://localhost:8080` — Flutter web varsayılan portu
- `http://localhost:3000`, `http://localhost:5000` — Alternatif portlar
- Aynı adreslerin `127.0.0.1` varyantları

**Mobil ve Masaüstü İstemciler:**
Android, iOS, Windows, macOS ve Linux Flutter istemcileri tarayıcı ortamında
çalışmadıkları için tarayıcıların uyguladığı CORS kısıtlamalarına tabi
değildir.

**Güvenlik Notu:**
`allow_origins=["*"]` (tüm kaynaklara izin) kullanılmamıştır.
Yalnızca bilinen geliştirme origin'leri beyaz listeye alınmıştır.
Üretime geçişte bu liste yalnızca gerçek alan adınızı içerecek şekilde
güncellenmelidir.
