"""
NutriAI Backend - Servis Katmanı Birim Testleri.

Bu test modülü:
1. app.services.food_recognition.recognize_food iskelet yanıt sözleşmesini,
2. app.services.nutrition.get_nutrition_info None makro değerleri sözleşmesini,
3. app.models.schemas.FoodAnalysisResponse Pydantic model entegrasyonunu

doğrular.
"""

import asyncio

from app.models.schemas import FoodAnalysisResponse
from app.services.food_recognition import recognize_food
from app.services.nutrition import get_nutrition_info


def test_recognize_food_placeholder_contract():
    """
    Asenkron recognize_food() fonksiyonunun iskelet yanıt sözleşmesini doğrular.
    is_placeholder=True, confidence=0.0 ve açıklayıcı durum mesajları beklenir.
    """
    dummy_bytes = b"sample_jpeg_image_data"

    result = asyncio.run(recognize_food(dummy_bytes))

    assert isinstance(result, dict)
    assert result["is_placeholder"] is True
    assert result["confidence"] == 0.0
    assert isinstance(result["food_name"], str) and len(result["food_name"].strip()) > 0
    assert isinstance(result["message"], str) and len(result["message"].strip()) > 0

    # Görsel tanıma yapılmadığını açıkça belirten mevcut davranış kontrolü
    assert "Tanımlanamadı" in result["food_name"]
    assert "AI" in result["message"]


def test_nutrition_info_returns_none_macros():
    """
    get_nutrition_info() fonksiyonunun mevcut uygulamada kalori ve tüm makro
    besin değerlerini None olarak döndürdüğünü doğrular.
    """
    result = get_nutrition_info("Elma")

    assert isinstance(result, dict)
    assert "calories" in result
    assert "protein" in result
    assert "carbs" in result
    assert "fat" in result
    assert "fiber" in result

    assert result["calories"] is None
    assert result["protein"] is None
    assert result["carbs"] is None
    assert result["fat"] is None
    assert result["fiber"] is None


def test_nutrition_info_schema_integration():
    """
    FoodAnalysisResponse Pydantic modelinin servis çıktılarıyla hatasız
    başlatıldığını ve besin değerlerinin None olarak korunduğunu doğrular.
    """
    # 1. Yemek tanıma servisinden iskelet sonucu al
    recognition_data = asyncio.run(recognize_food(b"sample_bytes"))

    # 2. Besin değeri servisinden makro sözlüğünü al
    nutrition_data = get_nutrition_info(recognition_data["food_name"])

    # 3. routers/food.py dosyasındaki gerçek entegrasyon kalıbıyla modeli oluştur
    response = FoodAnalysisResponse(
        is_placeholder=recognition_data["is_placeholder"],
        food_name=recognition_data["food_name"],
        confidence=recognition_data["confidence"],
        message=recognition_data["message"],
        **nutrition_data,
    )

    # 4. Pydantic model alanları ve tiplerinin doğrulanması
    assert isinstance(response, FoodAnalysisResponse)
    assert response.is_placeholder is True
    assert response.food_name == recognition_data["food_name"]
    assert response.confidence == 0.0
    assert response.message == recognition_data["message"]

    # Besin değerlerinin tümü None kalmalıdır
    assert response.calories is None
    assert response.protein is None
    assert response.carbs is None
    assert response.fat is None
    assert response.fiber is None

    # Model serileştirmesinde (dict/JSON) None alanlarının teyidi
    dumped = response.model_dump()
    assert dumped["calories"] is None
    assert dumped["protein"] is None
    assert dumped["carbs"] is None
    assert dumped["fat"] is None
    assert dumped["fiber"] is None
