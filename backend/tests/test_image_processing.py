"""
NutriAI Backend - Görsel İşleme ve EXIF Yönlendirme Testleri.

Bu test modülü:
1. EXIF başlığı bulunmayan standart JPEG görselleri,
2. Orientation = 1 (zaten düz / normal) olan görselleri,
3. Orientation = 6 (akıllı telefon dikey çekimi - 90° saat yönü),
4. Orientation = 3 (baş aşağı ters çekim - 180°),
5. Orientation = 8 (saat tersi çekim - 270° saat yönü),
6. max_size küçültme ve thumbnail davranışını,
7. Bozuk veya geçersiz EXIF verisi durumundaki dayanıklılığı

asimetrik renkli kadranlar ve piksel örneklemeleriyle doğrular.
"""

import io
import logging
from PIL import Image

from app.utils.image_processing import validate_and_process_image, ImageProcessingResult

# Asimetrik test renkleri
COLOR_RED = (255, 0, 0)       # Sol-Üst
COLOR_GREEN = (0, 255, 0)     # Sağ-Üst
COLOR_BLUE = (0, 0, 255)      # Sol-Alt
COLOR_YELLOW = (255, 255, 0)  # Sağ-Alt


def create_asymmetric_jpeg(
    width: int = 200,
    height: int = 100,
    orientation: int | None = None,
) -> bytes:
    """
    4 farklı belirgin renk kadranına sahip sentetik bir JPEG görseli üretir.

    Orijinal Yönelim (Orientation=1 veya EXIF'siz):
    +-------------------+-------------------+
    |   Kırmızı (Red)   |   Yeşil (Green)   |
    |     Sol-Üst       |     Sağ-Üst       |
    +-------------------+-------------------+
    |    Mavi (Blue)    |    Sarı (Yellow)  |
    |     Sol-Alt       |     Sağ-Alt       |
    +-------------------+-------------------+
    """
    img = Image.new("RGB", (width, height))
    half_w = width // 2
    half_h = height // 2

    for x in range(width):
        for y in range(height):
            if x < half_w and y < half_h:
                color = COLOR_RED
            elif x >= half_w and y < half_h:
                color = COLOR_GREEN
            elif x < half_w and y >= half_h:
                color = COLOR_BLUE
            else:
                color = COLOR_YELLOW
            img.putpixel((x, y), color)

    buffer = io.BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[0x0112] = orientation  # 0x0112 = EXIF Orientation etiketi
        img.save(buffer, format="JPEG", exif=exif, quality=95)
    else:
        img.save(buffer, format="JPEG", quality=95)

    return buffer.getvalue()


def is_color_close(
    actual: tuple[int, ...],
    expected: tuple[int, int, int],
    tolerance: int = 35,
) -> bool:
    """JPEG sıkıştırma kayıplarını tolere ederek piksel renk uyumunu denetler."""
    return all(abs(a - e) <= tolerance for a, e in zip(actual[:3], expected))


def get_quadrant_colors(image_bytes: bytes) -> dict:
    """
    JPEG görselinin 4 kadran merkezinden piksel renklerini ve görsel boyutunu döndürür.
    Sınır çizgilerindeki JPEG DCT artefaktlarından kaçınmak için kadran merkezleri örneklenir.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        w, h = img.size
        return {
            "size": (w, h),
            "top_left": img.getpixel((w // 4, h // 4)),
            "top_right": img.getpixel((3 * w // 4, h // 4)),
            "bottom_left": img.getpixel((w // 4, 3 * h // 4)),
            "bottom_right": img.getpixel((3 * w // 4, 3 * h // 4)),
        }


def test_jpeg_without_exif():
    """EXIF başlığı bulunmayan standart bir JPEG'in yönünün ve renklerinin korunduğunu doğrular."""
    raw_data = create_asymmetric_jpeg(width=200, height=100, orientation=None)

    result = validate_and_process_image(raw_data, expected_format="JPEG", max_size=1024)

    assert isinstance(result, ImageProcessingResult)
    assert result.error is None
    assert result.processed_data is not None

    sample = get_quadrant_colors(result.processed_data)
    w, h = sample["size"]

    # En/boy yatay kalmalıdır (w > h)
    assert w > h

    # Renk kadranları orijinal yerlerinde kalmalıdır
    assert is_color_close(sample["top_left"], COLOR_RED)
    assert is_color_close(sample["top_right"], COLOR_GREEN)
    assert is_color_close(sample["bottom_left"], COLOR_BLUE)
    assert is_color_close(sample["bottom_right"], COLOR_YELLOW)


def test_jpeg_orientation_1_normal():
    """Orientation = 1 (zaten düz / normal) olan görselin dönmeden işlendiğini doğrular."""
    raw_data = create_asymmetric_jpeg(width=200, height=100, orientation=1)

    result = validate_and_process_image(raw_data, expected_format="JPEG", max_size=1024)

    assert result.error is None
    assert result.processed_data is not None

    sample = get_quadrant_colors(result.processed_data)
    w, h = sample["size"]

    # Boyut yatay kalmalıdır
    assert w > h

    # Kadran renkleri değişmemelidir
    assert is_color_close(sample["top_left"], COLOR_RED)
    assert is_color_close(sample["top_right"], COLOR_GREEN)
    assert is_color_close(sample["bottom_left"], COLOR_BLUE)
    assert is_color_close(sample["bottom_right"], COLOR_YELLOW)


def test_jpeg_orientation_6_rotate_90_clockwise():
    """
    Orientation = 6 (akıllı telefon dikey çekimi) olan görselin
    90° saat yönünde döndürülerek dik konuma getirildiğini doğrular.
    """
    # 200 genişlik, 100 yükseklik ile yatay kaydedilmiş görsel
    raw_data = create_asymmetric_jpeg(width=200, height=100, orientation=6)

    result = validate_and_process_image(raw_data, expected_format="JPEG", max_size=1024)

    assert result.error is None
    assert result.processed_data is not None

    sample = get_quadrant_colors(result.processed_data)
    w, h = sample["size"]

    # 1. Boyut doğrulaması: Yatay görsel dikey konuma gelmelidir (h > w)
    assert h > w

    # 2. Asimetrik piksel doğrulaması (90° saat yönü dönüşü):
    # - Orijinal Sol-Alt (Mavi) -> Sol-Üst konuma gelmelidir.
    # - Orijinal Sol-Üst (Kırmızı) -> Sağ-Üst konuma gelmelidir.
    # - Orijinal Sağ-Alt (Sarı) -> Sol-Alt konuma gelmelidir.
    # - Orijinal Sağ-Üst (Yeşil) -> Sağ-Alt konuma gelmelidir.
    assert is_color_close(sample["top_left"], COLOR_BLUE)
    assert is_color_close(sample["top_right"], COLOR_RED)
    assert is_color_close(sample["bottom_left"], COLOR_YELLOW)
    assert is_color_close(sample["bottom_right"], COLOR_GREEN)


def test_jpeg_orientation_3_rotate_180():
    """
    Orientation = 3 (baş aşağı ters çekim) olan görselin
    180° döndürülerek düzeltildiğini doğrular.
    (Not: 180° dönüşte en/boy oranı değişmez; dönüş yalnızca renk kadranlarıyla ispatlanır).
    """
    raw_data = create_asymmetric_jpeg(width=200, height=100, orientation=3)

    result = validate_and_process_image(raw_data, expected_format="JPEG", max_size=1024)

    assert result.error is None
    assert result.processed_data is not None

    sample = get_quadrant_colors(result.processed_data)
    w, h = sample["size"]

    # Boyut oranı yatay kalır (w > h)
    assert w > h

    # 180° dönüş piksel doğrulaması:
    # - Orijinal Sağ-Alt (Sarı) -> Sol-Üst konuma gelmelidir.
    # - Orijinal Sol-Alt (Mavi) -> Sağ-Üst konuma gelmelidir.
    # - Orijinal Sağ-Üst (Yeşil) -> Sol-Alt konuma gelmelidir.
    # - Orijinal Sol-Üst (Kırmızı) -> Sağ-Alt konuma gelmelidir.
    assert is_color_close(sample["top_left"], COLOR_YELLOW)
    assert is_color_close(sample["top_right"], COLOR_BLUE)
    assert is_color_close(sample["bottom_left"], COLOR_GREEN)
    assert is_color_close(sample["bottom_right"], COLOR_RED)


def test_jpeg_orientation_8_rotate_270():
    """
    Orientation = 8 (saat tersi 90° / saat yönü 270°) olan görselin
    düzeltilerek dik konuma getirildiğini doğrular.
    """
    raw_data = create_asymmetric_jpeg(width=200, height=100, orientation=8)

    result = validate_and_process_image(raw_data, expected_format="JPEG", max_size=1024)

    assert result.error is None
    assert result.processed_data is not None

    sample = get_quadrant_colors(result.processed_data)
    w, h = sample["size"]

    # 1. Boyut doğrulaması: Çıktı dikey olmalıdır (h > w)
    assert h > w

    # 2. 270° dönüş piksel doğrulaması:
    # - Orijinal Sağ-Üst (Yeşil) -> Sol-Üst konuma gelmelidir.
    # - Orijinal Sağ-Alt (Sarı) -> Sağ-Üst konuma gelmelidir.
    # - Orijinal Sol-Üst (Kırmızı) -> Sol-Alt konuma gelmelidir.
    # - Orijinal Sol-Alt (Mavi) -> Sağ-Alt konuma gelmelidir.
    assert is_color_close(sample["top_left"], COLOR_GREEN)
    assert is_color_close(sample["top_right"], COLOR_YELLOW)
    assert is_color_close(sample["bottom_left"], COLOR_RED)
    assert is_color_close(sample["bottom_right"], COLOR_BLUE)


def test_max_size_downsampling_with_orientation():
    """Büyük çözünürlüklü ve yönlendirme içeren bir görselin max_size sınırına küçültüldüğünü doğrular."""
    # 2400 genişlik, 1200 yükseklik (2:1 yatay görsel)
    # Orientation 6 ile dikey (1:2) hale gelecek: 1200 x 2400
    raw_data = create_asymmetric_jpeg(width=2400, height=1200, orientation=6)

    # max_size = 500 olarak çalıştır
    result = validate_and_process_image(raw_data, expected_format="JPEG", max_size=500)

    assert result.error is None
    assert result.processed_data is not None

    with Image.open(io.BytesIO(result.processed_data)) as img:
        w, h = img.size
        # Dikey olmalı
        assert h > w
        # Uzun kenar max_size (500) sınırını aşmamalı
        assert max(w, h) <= 500
        # 1200x2400 (1:2) oranı korunarak 250x500 olmalı
        assert h == 500
        assert w == 250


def test_corrupted_exif_resilience():
    """
    Bozuk EXIF başlığı taşıyan bir görselde uygulamanın çökmediğini,
    Pillow'un hata durumuna göre kontrollü davrandığını doğrular.
    """
    valid_jpeg = create_asymmetric_jpeg(width=200, height=100, orientation=None)

    # JPEG verisine kasıtlı olarak bozuk bir APP1 (EXIF) belirteci ekle
    # 0xFFE1 (APP1) + geçersiz uzunluk ve bozuk veri baytları
    corrupted_data = valid_jpeg[:2] + b"\xff\xe1\x00\x08corrupt" + valid_jpeg[2:]

    result = validate_and_process_image(corrupted_data, expected_format="JPEG", max_size=1024)

    # Fonksiyon kesinlikle unhandled exception fırlatmamalı, ImageProcessingResult dönmelidir
    assert isinstance(result, ImageProcessingResult)

    # Pillow'un gerçek davranışına göre:
    # Ya Aşama 1'de bozuk başlık nedeniyle kontrollü hata döner:
    # ya da Aşama 2'deki try/except EXIF bloğu bozukluğu tolere edip orijinal görseli başarıyla işler.
    if result.error is not None:
        assert isinstance(result.error, str)
        assert result.processed_data is None
    else:
        assert result.processed_data is not None
        with Image.open(io.BytesIO(result.processed_data)) as img:
            assert img.format == "JPEG"


def test_reject_file_exceeding_10mb(monkeypatch):
    """
    10 MB sınırını 1 bayt aşan dosyanın Pillow açılmadan reddedildiğini doğrular.
    Image.open çağrılırsa test başarısız yapılır.
    """
    def fail_if_image_opened(*args, **kwargs):
        raise AssertionError("10 MB sınırını aşan dosya için Image.open çağrılmamalıydı!")

    monkeypatch.setattr("app.utils.image_processing.Image.open", fail_if_image_opened)

    # 10 MB = 10 * 1024 * 1024 bayt. 1 bayt fazlası: 10485761 bayt.
    oversized_data = b"x" * (10 * 1024 * 1024 + 1)

    result = validate_and_process_image(oversized_data, expected_format="JPEG")

    assert isinstance(result, ImageProcessingResult)
    assert result.error == "Görsel dosya boyutu 10 MB sınırını aşıyor."
    assert result.processed_data is None


def test_reject_image_exceeding_25mp():
    """
    25 Megapiksel çözünürlük tavanını aşan görselin reddedildiğini doğrular.
    Bellek tasarrufu için geçerli küçük bir JPEG'in SOF0 başlığı yamalanarak
    Pillow'un 25 MP üzeri boyut okuması sağlanır.
    """
    valid_jpeg = create_asymmetric_jpeg(width=50, height=50, orientation=None)

    # JPEG SOF0 (Start Of Frame 0) işaretleyicisini bul (\xff\xc0)
    sof_idx = valid_jpeg.find(b"\xff\xc0")
    assert sof_idx != -1, "SOF0 belirteci bulunamadı."

    # SOF0 yapısı:
    # sof_idx + 0..1: Marker (\xff\xc0)
    # sof_idx + 2..3: Length
    # sof_idx + 4: Data precision
    # sof_idx + 5..6: Height (2 bayt big-endian) -> 5001 piksel
    # sof_idx + 7..8: Width  (2 bayt big-endian) -> 5000 piksel
    # Toplam: 5001 * 5000 = 25.005.000 piksel (> 25.000.000 piksel)
    patched_jpeg = (
        valid_jpeg[: sof_idx + 5]
        + (5001).to_bytes(2, "big")
        + (5000).to_bytes(2, "big")
        + valid_jpeg[sof_idx + 9 :]
    )

    result = validate_and_process_image(patched_jpeg, expected_format="JPEG")

    assert isinstance(result, ImageProcessingResult)
    assert result.error == (
        "Görsel çözünürlüğü çok yüksek (maksimum 25 megapiksel desteklenir). "
        "Lütfen daha düşük çözünürlüklü bir fotoğraf yükleyin."
    )
    assert result.processed_data is None


def test_format_mismatch_png_as_jpeg():
    """Gerçek formatı PNG olan bir dosyanın JPEG olarak bildirildiğinde reddedildiğini doğrular."""
    # Sentetik küçük bir PNG üret
    img = Image.new("RGB", (20, 20), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_data = buf.getvalue()

    # expected_format="JPEG" olarak gönder
    result = validate_and_process_image(png_data, expected_format="JPEG")

    assert isinstance(result, ImageProcessingResult)
    assert result.error == (
        "Dosya türü tutarsızlığı: dosya JPEG olarak bildirildi ancak gerçek format PNG. "
        "Lütfen doğru formatta bir dosya yükleyin."
    )
    assert result.processed_data is None


def test_unsupported_format_gif_rejected():
    """İzin verilmeyen formatların (örn. GIF) bildirilen tür ne olursa olsun reddedildiğini doğrular."""
    img = Image.new("RGB", (20, 20), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="GIF")
    gif_data = buf.getvalue()

    result = validate_and_process_image(gif_data, expected_format="JPEG")

    assert isinstance(result, ImageProcessingResult)
    assert result.error == (
        "Dosyanın gerçek formatı desteklenmiyor. İzin verilen formatlar: JPEG, PNG, WebP."
    )
    assert result.processed_data is None


def test_invalid_random_bytes_unidentified():
    """Görsel olmayan rastgele metin baytlarının kontrollü hata ile reddedildiğini doğrular."""
    random_bytes = b"Bu bir gorsel degil, rastgele duz metin dosyasidir."

    result = validate_and_process_image(random_bytes, expected_format="JPEG")

    assert isinstance(result, ImageProcessingResult)
    assert result.error == "Yüklenen dosya geçerli bir görsel değil veya formatı tanınamadı."
    assert result.processed_data is None


def test_corrupted_jpeg_stream():
    """Başlığı JPEG olan ancak gövde blokları bozuk/kesik olan dosyanın kontrollü reddedildiğini doğrular."""
    # JPEG başlangıç belirteci (SOI) ardından bozuk veri
    corrupted_stream = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00bozuk_kesik_veri"

    result = validate_and_process_image(corrupted_stream, expected_format="JPEG")

    assert isinstance(result, ImageProcessingResult)
    # Pillow UnidentifiedImageError veya OSError/SyntaxError döner; her ikisi de kontrollü hata mesajına dönüşür
    assert result.error in (
        "Yüklenen dosya geçerli bir görsel değil veya formatı tanınamadı.",
        "Görsel dosyası bozuk veya okunamıyor. Lütfen geçerli bir görsel yükleyin.",
    )
    assert result.processed_data is None


def test_exif_transpose_error_logged_and_tolerated(monkeypatch, caplog):
    """
    ImageOps.exif_transpose fonksiyonunda beklenmedik bir istisna (ValueError vb.)
    oluştuğunda fonksiyonun çökmediğini, warning logu düşüldüğünü ve görselin
    orijinal açısıyla başarıyla işlendiğini doğrular.
    """
    def mock_exif_transpose(img, in_place=True):
        raise ValueError("Simüle edilmiş bozuk veya geçersiz EXIF etiketi")

    # ImageOps.exif_transpose çağrısını monkeypatch ile kontrollü hata fırlatacak şekilde ayarla
    monkeypatch.setattr("app.utils.image_processing.ImageOps.exif_transpose", mock_exif_transpose)

    valid_jpeg = create_asymmetric_jpeg(width=200, height=100, orientation=None)

    with caplog.at_level(logging.WARNING):
        result = validate_and_process_image(valid_jpeg, expected_format="JPEG", max_size=1024)

    assert isinstance(result, ImageProcessingResult)
    assert result.error is None
    assert result.processed_data is not None

    # Çıktının geçerli bir JPEG olduğunu teyit et
    with Image.open(io.BytesIO(result.processed_data)) as out_img:
        assert out_img.format == "JPEG"

    # Loglarda beklenen warning mesajının yer aldığını doğrula
    assert "EXIF yönlendirme verisi okunamadı veya ayrıştırılamadı" in caplog.text
