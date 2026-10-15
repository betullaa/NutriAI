from typing import Literal, Optional

from pydantic import BaseModel, Field


class FoodAnalysisResponse(BaseModel):
    """Yemek analiz sonucu yanıt modeli."""

    is_placeholder: bool = Field(
        description="True ise sonuçlar gerçek AI analizi değil, iskelet yanıttır."
    )
    food_name: str
    confidence: float
    calories: Optional[float] = Field(
        default=None,
        description="Tahmini kalori (kcal). None ise analiz henüz yapılmadı.",
    )
    protein: Optional[float] = Field(
        default=None,
        description="Protein (g). None ise analiz henüz yapılmadı.",
    )
    carbs: Optional[float] = Field(
        default=None,
        description="Karbonhidrat (g). None ise analiz henüz yapılmadı.",
    )
    fat: Optional[float] = Field(
        default=None,
        description="Yağ (g). None ise analiz henüz yapılmadı.",
    )
    fiber: Optional[float] = Field(
        default=None,
        description="Lif (g). None ise analiz henüz yapılmadı.",
    )
    message: str = Field(
        default="",
        description="Kullanıcıya gösterilecek durum mesajı.",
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
