"""
Görsel işleme, doğrulama, bütünlük kontrolü ve güvenlik modülü.

Bu modül:
1. Görsel bütünlüğünü Pillow verify() fonksiyonu ve tam piksel yükleme (load) ile doğrular.
2. Decompression bomb (piksel bombası) saldırılarını ve aşırı büyük görselleri,
   global ayarları değiştirmeden yerel warnings.catch_warnings() ve 25 MP açık
   çözünürlük tavanı ile iki aşamada da kontrollü yakalar.
3. Bellek tüketimini sınırlar: 10 MB dosya sınırı korunur; img.load() çağrısının
   tam piksel rasterını (~75-100 MB) belleğe alacağı hesaba katılarak en güvenli
   işleme sırası uygulanır; JPEG için draft() kullanılır ve küçültme sonrası RGB
   dönüşümü ile ara bellek optimize edilir.
4. Gerçek format tespiti ve bildirilen MIME türü tutarlılık kontrolü yapar.
5. EXIF Orientation bilgisini küçültme öncesinde doğru açıya döndürür (ImageOps.exif_transpose).
"""

import io
import logging
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

# İzin verilen dosya, piksel ve format sınırları
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB dosya boyutu sınırı (korunan sınır)
MAX_ALLOWED_PIXELS = 25_000_000         # 25 Megapiksel (~5000x5000) bellek koruma tavanı
ALLOWED_PILLOW_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass
class ImageProcessingResult:
    """Görsel işleme sonucu."""

    processed_data: bytes | None = None
    error: str | None = None


def validate_and_process_image(
    image_data: bytes,
    expected_format: str,
    max_size: int = 1024,
) -> ImageProcessingResult:
    """
    Görseli bütünlük, güvenlik, bellek sınırları ve format açısından doğrular ve işler.

    Tasarım kuralları:
    - Global Image.MAX_IMAGE_PIXELS ve warnings.simplefilter() ayarları DEĞİŞTİRİLMEZ;
      uyarı filtrelemesi warnings.catch_warnings() ile yerel kapsamda tutulur.
    - 25 megapiksel sınırı fonksiyon içinde pikseller çözülmeden önce açıkça kontrol edilir.
    - DecompressionBombError ve DecompressionBombWarning istisnaları her iki aşamada
      da kontrollü yakalanır.
    - img.load() çağrısının tüm piksel raster verisini (~75-100 MB) belleğe açacağı
      hesaba katılır; 25 MP tavanı ve 10 MB dosya sınırı tekil istekte riski önemli
      ölçüde azaltır ancak eşzamanlı istekler altında mutlak bellek garantisi sağlamaz.
    - thumbnail() çağrısı ardından RGB dönüşümü yapılması, ikinci bir tam çözünürlüklü
      RGB raster kopyası oluşturulmasını önleyebilir; ancak toplam bellek kullanımı
      görsel biçimine ve işleme aşamasına bağlıdır.
    - verify() ve ikinci açılıştaki load() kontrolleri, gerçek format ve 10 MB dosya
      sınırı korunur.

    Args:
        image_data: Ham görsel verisi baytları
        expected_format: content_type'a karşılık gelen Pillow format adı ("JPEG", "PNG", "WEBP")
        max_size: Maksimum piksel boyutu (genişlik veya yükseklik, varsayılan 1024)

    Returns:
        ImageProcessingResult: Başarılıysa processed_data (JPEG baytları), hatalıysa anlaşılır error mesajı
    """
    # 1. Dosya boyutu kontrolü (10 MB savunma katmanı)
    if len(image_data) > MAX_FILE_SIZE_BYTES:
        return ImageProcessingResult(
            error="Görsel dosya boyutu 10 MB sınırını aşıyor."
        )

    # 2 & 3. Aşama 1: Dosyayı aç, format/çözünürlük doğrula ve yapısal bütünlüğü denetle
    # NOT: Image.open() yalnızca dosya başlığını (header) okur; pikselleri decode etmez.
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(image_data)) as img:
                actual_format = img.format

                # Gerçek format kontrolü (başlık seviyesinde erken ret)
                if actual_format not in ALLOWED_PILLOW_FORMATS:
                    return ImageProcessingResult(
                        error="Dosyanın gerçek formatı desteklenmiyor. "
                        "İzin verilen formatlar: JPEG, PNG, WebP."
                    )

                # Bildirilen tür ile format tutarlılığı
                if actual_format != expected_format:
                    return ImageProcessingResult(
                        error=f"Dosya türü tutarsızlığı: dosya {expected_format} "
                        f"olarak bildirildi ancak gerçek format {actual_format}. "
                        f"Lütfen doğru formatta bir dosya yükleyin."
                    )

                # Fonksiyon içi açık piksel sınırı kontrolü (25 Megapiksel)
                # GÜVENLİ İŞLEME ADIMI: Bu kontrol pikseller belleğe açılmadan önce
                # başlık üzerinden yapılır. Aşırı büyük görseller img.load() öncesinde
                # elenerek tekil görselin aşırı bellek tüketme riski azaltılır.
                width, height = img.size
                if width * height > MAX_ALLOWED_PIXELS:
                    return ImageProcessingResult(
                        error="Görsel çözünürlüğü çok yüksek (maksimum 25 megapiksel desteklenir). "
                        "Lütfen daha düşük çözünürlüklü bir fotoğraf yükleyin."
                    )

                # Pillow yapısal bütünlük kontrolü (dosya belirteçleri ve veri akışı)
                # NOT: verify() dosyanın yapısal bütünlüğünü doğrular ancak çağrı sonrasında
                # görsel nesnesi kapatılır/tekrar kullanılamaz; işleme için yeniden açılmalıdır.
                img.verify()

        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            logger.warning("Aşama 1: Decompression bomb veya aşırı piksel uyarısı/hatası yakalandı.")
            return ImageProcessingResult(
                error="Görsel piksel boyutları güvenlik sınırını aşıyor (aşırı büyük görsel)."
            )
        except UnidentifiedImageError:
            return ImageProcessingResult(
                error="Yüklenen dosya geçerli bir görsel değil veya formatı tanınamadı."
            )
        except (OSError, SyntaxError, ValueError):
            logger.warning("Bozuk veya geçersiz görsel dosyası tespit edildi.")
            return ImageProcessingResult(
                error="Görsel dosyası bozuk veya okunamıyor. Lütfen geçerli bir görsel yükleyin."
            )
        except Exception:
            logger.exception("Görsel bütünlüğü doğrulanırken beklenmeyen hata")
            return ImageProcessingResult(
                error="Görsel doğrulanırken bir hata oluştu. Lütfen farklı bir dosya deneyin."
            )

    # 4. Aşama 2: verify() sonrası görseli yeniden aç, pikselleri yükle ve güvenli sırayla işle
    #
    # GERÇEK BELLEK DAVRANIŞI VE SINIRLAR:
    # - img.load() çağrıldığında Pillow tüm piksel raster verisini belleğe açar.
    #   25 MP'lik bir görsel için bu işlem tekil istekte ~75-100 MB RAM tahsis edebilir.
    # - thumbnail() fonksiyonu bu ilk raster açılışını engellemez; çünkü Pillow
    #   piksel matrisini küçültmek için önce açmak zorundadır.
    # - 25 MP tavanı ve 10 MB dosya sınırı aşırı büyük görsellerin riskini azaltır;
    #   ancak eşzamanlı gelen çok sayıda istek toplam bellek tüketimini artırabilir.
    #   Bu nedenle sunucu seviyesinde eşzamanlılık ve kaynak limitleri ayrıca ele alınmalıdır.
    # - thumbnail() fonksiyonunun sağladığı optimizasyon: Görsel küçültüldükten sonra
    #   RGB dönüşümü yapılması ikinci bir tam çözünürlüklü RGB kopyasının
    #   oluşturulmasını önleyebilir; ancak toplam bellek kullanımı görsel biçimine,
    #   renk moduna ve işleme aşamasına bağlıdır.
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(image_data)) as img:
                # JPEG formatı için libjpeg DCT downsampling optimizasyonu (destekleniyorsa)
                # Kod çözme sırasında doğrudan alt örnekleme yaparak piksel yükleme belleğini azaltır
                if actual_format == "JPEG":
                    img.draft("RGB", (max_size, max_size))

                # Piksel verisini tam çözerek sıkıştırma bloklarının bütünlüğünü doğrula
                # Bozuk/kesik veri blokları varsa burada OSError/ValueError fırlatılır
                img.load()

                # EXIF yönlendirme düzeltmesi (akıllı telefon dikey/yatay çekim açısı)
                # in_place=True ile yönlendirme gerekmeyen görsellerde gereksiz bellek kopyası önlenir.
                # Bozuk EXIF etiketleri durumunda genel except Exception kullanılmaz;
                # belirli ayrıştırma hataları kontrollü yakalanıp loglanır ve orijinal açıyla devam edilir.
                try:
                    ImageOps.exif_transpose(img, in_place=True)
                except (ValueError, SyntaxError, OSError, KeyError, AttributeError, IndexError) as exc:
                    logger.warning(
                        "EXIF yönlendirme verisi okunamadı veya ayrıştırılamadı (%s). "
                        "Görsel orijinal açısıyla işlenmeye devam ediyor.",
                        exc,
                    )

                # Hedef maksimum boyuta küçült (en fazla 1024x1024)
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

                # Küçültülmüş görsel üzerinde RGB dönüşümü yap (ikinci bir tam çözünürlüklü kopya önlenir)
                if img.mode in ("RGBA", "LA"):
                    # Saydam pikselleri beyaz arka planla doldur (JPEG saydamlık desteklemez)
                    background = Image.new("RGB", img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[-1])
                    processed_image = background
                elif img.mode != "RGB":
                    processed_image = img.convert("RGB")
                else:
                    processed_image = img

                buffer = io.BytesIO()
                processed_image.save(buffer, format="JPEG", quality=85, optimize=True)
                result_bytes = buffer.getvalue()

                # Kaynak temizliği (Pillow nesnelerinin yaşam döngüsü yönetimi)
                if processed_image is not img:
                    processed_image.close()
                img.close()

                return ImageProcessingResult(processed_data=result_bytes)

        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            logger.warning("Aşama 2: Görsel işlenirken DecompressionBomb hatası/uyarısı yakalandı.")
            return ImageProcessingResult(
                error="Görsel piksel boyutları güvenlik sınırını aşıyor."
            )
        except (OSError, SyntaxError, ValueError):
            logger.warning("Görsel pikselleri işlenirken veri bozulması yakalandı.")
            return ImageProcessingResult(
                error="Görsel verisi işlenirken bozuk veri tespit edildi. Lütfen dosyayı kontrol edin."
            )
        except Exception:
            logger.exception("Görsel işlenirken beklenmeyen hata")
            return ImageProcessingResult(
                error="Görsel işlenirken bir hata oluştu. Lütfen farklı bir dosya deneyin."
            )
