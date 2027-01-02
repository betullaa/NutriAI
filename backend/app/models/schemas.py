from typing import Generic, Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.chat_limits import CHAT_HISTORY_CONTENT_MAX, CHAT_HISTORY_MAX, CHAT_MESSAGE_MAX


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
    unverified_ollama_candidate: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description=(
            "Belirsiz hibrit sonuçta Ollama'nın doğrulanmamış tekil yemek adı. "
            "Katalog eşleşmesi veya ölçülmüş güven puanı içermez."
        ),
    )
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
        description="Ham logitlerin LogSumExp enerji skoru (T=1). Hibrit model kararında kullanılabilir."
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
    content: str = Field(max_length=CHAT_HISTORY_CONTENT_MAX)


class ChatRequest(BaseModel):
    """Sohbet isteği."""

    message: str = Field(max_length=CHAT_MESSAGE_MAX)
    history: list[ChatMessage] = Field(default_factory=list, max_length=CHAT_HISTORY_MAX)


class ChatResponse(BaseModel):
    """Sohbet yanıtı."""

    reply: str


class NutritionCalculationRequest(BaseModel):
    """Onaylanmış profil ve yenilebilir porsiyon gramajı."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(strict=True, min_length=1, pattern=r"\S")
    portion_g: float = Field(strict=True, ge=0.01, le=10000, allow_inf_nan=False)
    confirmed: Literal[True]

    @field_validator("confirmed", mode="before")
    @classmethod
    def require_confirmation(cls, value: object) -> bool:
        if value is not True:
            raise ValueError("Besin profili için açık kullanıcı onayı gerekli.")
        return True


class NutritionValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


NutritionErrorCode = TypeVar("NutritionErrorCode", bound=str)


class NutritionServiceErrorDetail(BaseModel, Generic[NutritionErrorCode]):
    code: NutritionErrorCode
    message: str


NutritionErrorDetail = TypeVar("NutritionErrorDetail")


class NutritionErrorResponse(BaseModel, Generic[NutritionErrorDetail]):
    detail: NutritionErrorDetail


class NutritionValues(BaseModel):
    energy_kcal: float
    protein_g: float
    carbs_total_g: float
    carbs_available_g: float | None
    fat_g: float
    fiber_g: float


class NutritionSource(BaseModel):
    source_id: str
    source_record_id: str
    fndds_food_code: str | None = None
    fdc_id: int | None
    original_food_description: str
    source_release: str
    source_url: str
    license: str
    attribution: str
    method: str


class NutritionProfileDetails(BaseModel):
    profile_id: str
    preparation: str
    edible_basis: Literal["ready_to_eat_edible_portion"]
    source_verification: Literal["verified"]
    match_scope: Literal["general_reference", "specific_variant"]
    requires_user_confirmation: Literal[True]
    limitations: str
    source: NutritionSource


class CatalogNutritionProfile(NutritionProfileDetails):
    name_tr: str
    name_en: str
    basis_g: Literal[100]
    nutrients: NutritionValues = Field(description="100 g yenilebilir ürün referansı.")


class NutritionCatalogFood(BaseModel):
    food_id: str
    model_class: str | None
    name_tr: str
    name_en: str
    aliases: list[str]
    nutrition_available: bool
    profiles: list[CatalogNutritionProfile]


class NutrientDefinition(BaseModel):
    unit: Literal["kcal", "g"]
    name_tr: str
    source_name: str | None = None
    fdc_nutrient_id: int | None = None
    definition_tr: str | None = None


class NutritionCatalogResponse(BaseModel):
    schema_version: str
    catalog_version: str
    reference_basis_g: Literal[100]
    nutrient_definitions: dict[str, NutrientDefinition]
    foods: list[NutritionCatalogFood]


class NutritionCalculationResponse(NutritionProfileDetails):
    food_id: str
    food_name_tr: str
    food_name_en: str
    profile_name_tr: str
    profile_name_en: str
    portion_g: float
    reference_basis_g: Literal[100]
    nutrients: NutritionValues = Field(description="Girilen porsiyon için tahmini besin değerleri.")
    reference_nutrients: NutritionValues
    catalog_version: str
    estimate_note: str = (
        "Değerler kaynak profilinden hesaplanan tahminlerdir. "
        "Gramaj kullanıcı girdisidir ve fotoğraftan ölçülmez."
    )
