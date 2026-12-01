from typing import Literal, Optional

from pydantic import BaseModel, Field


class TopPrediction(BaseModel):
    """Modelin en olası gördüğü sınıf tahmini ve ham güven skoru."""

    rank: int = Field(description="Tahmin sırası (1, 2, 3...)")
    class_name: str = Field(description="25 sınıftan biri olan sınıf kodu (örn. 'lahmacun')")
    display_name: str = Field(description="Kullanıcı dostu Türkçe yemek adı (örn. 'Lahmacun')")
    confidence: float = Field(
        description="Ham Softmax tepe olasılığı (MSP, 0.0 - 1.0). Kalibre edilmiş kesin olasılık değildir."
    )


class FoodAnalysisResponse(BaseModel):
    """Yemek analiz sonucu yanıt modeli."""
    status: Optional[
        Literal["predicted", "not_food", "uncertain", "error"]
    ] = Field(
        default=None,
        description=(
            "predicted: yemek tahmini üretildi; "
            "not_food: model yemek olmadığını bildirdi; "
            "uncertain: tanıma belirsiz; "
            "error: servis veya yanıt biçimi hatası. "
            "None: durum henüz belirtilmedi."
        ),
    )
    source: Optional[Literal["mobilenet", "ollama", "hybrid"]] = Field(
        default=None,
        description=(
            "Sonucu üreten model kaynağı: "
            "'mobilenet' (25 sınıflı yerel MobileNetV3-Small), "
            "'ollama' (yerel Ollama VLM), "
            "'hybrid' (hibrit karar katmanı) veya "
            "None (servis hatası ya da kaynak belirtilmedi)."
        ),
    )
    confidence_measured: bool = Field(
        default=False,
        description=(
            "True ise confidence alanı ham model puanının (örn. kalibre edilmemiş "
            "Softmax tepe olasılığı) mevcut olduğunu belirtir; kalibre edilmiş "
            "kesin doğruluk olasılığı veya güvenilirlik garantisi değildir. "
            "False ise ölçülmüş bir güven puanı mevcut değildir."
        ),
    )

    is_placeholder: bool = Field(
        default=False,
        description="True ise sonuçlar gerçek AI analizi değil, iskelet yanıttır."
    )
    food_name: str = Field(description="En olası sınıf kodu (örn. 'lahmacun')")
    display_name: Optional[str] = Field(
        default=None,
        description="Kullanıcı dostu Türkçe yemek adı (örn. 'Lahmacun')"
    )
    confidence: float = Field(
        description="Modelin en olası sınıfa atadığı ham Softmax olasılığı (MSP). Kalibre edilmiş kesin doğruluk olasılığı değildir."
    )
    energy_score: Optional[float] = Field(
        default=None,
        description="LogSumExp Enerji Skoru (T=1). OOD ve belirsizlik analizi içindir; henüz otomatik reddetme eşiği uygulanmamaktadır."
    )
    top3_predictions: list[TopPrediction] = Field(
        default_factory=list,
        description="En yüksek olasılıklı ilk 3 tahminin sıralı listesi."
    )
    calories: Optional[float] = Field(
        default=None,
        description="Tahmini kalori (kcal). Görsel model doğrudan besin değeri hesaplamaz.",
    )
    protein: Optional[float] = Field(
        default=None,
        description="Protein (g). Görsel model doğrudan besin değeri hesaplamaz.",
    )
    carbs: Optional[float] = Field(
        default=None,
        description="Karbonhidrat (g). Görsel model doğrudan besin değeri hesaplamaz.",
    )
    fat: Optional[float] = Field(
        default=None,
        description="Yağ (g). Görsel model doğrudan besin değeri hesaplamaz.",
    )
    fiber: Optional[float] = Field(
        default=None,
        description="Lif (g). Görsel model doğrudan besin değeri hesaplamaz.",
    )
    message: str = Field(
        default="",
        description="Kullanıcıya gösterilecek durum veya güvenilirlik mesajı.",
    )


class ChatMessage(BaseModel):
    """Tekil sohbet mesajı."""

    role: Literal["user", "assistant"] = Field(
        description="Mesaj sahibi: 'user' veya 'assistant'."
    )
    content: str


class ChatRequest(BaseModel):
    """Sohbet isteği."""

    message: str
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Sohbet yanıtı."""

    reply: str
