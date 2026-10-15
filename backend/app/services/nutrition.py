"""
Besin Değeri Servisi (İskelet)

Bu modül şu an placeholder fonksiyonlar içerir.
Gerçek besin değeri hesaplama özelliği YOKTUR — tüm değerler None döner.
Gerçek besin veritabanı veya AI entegrasyonu sonraki aşamada eklenecek.
"""


def get_nutrition_info(food_name: str) -> dict:
    """
    Yemek adına göre tahmini besin değerlerini döndürür.

    Args:
        food_name: Tanınan yemek adı

    Returns:
        Besin değerleri (şu an tümü None — analiz yapılmıyor)

    TODO: Besin veritabanı veya AI servisi entegre edilecek.
    """
    return {
        "calories": None,
        "protein": None,
        "carbs": None,
        "fat": None,
        "fiber": None,
    }
