import math
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

FoodAnalysisMode = Literal["hybrid", "mobilenet_only", "ollama_only"]


class Settings(BaseSettings):
    """
    Uygulama ayarları — değerler Pydantic Settings ile .env dosyasından okunur.
    """

    app_name: str = "NutriAI API"

    # Güvenlik gereği varsayılan False'tur (üretim güvenliği).
    # Yerel geliştirmede .env dosyasına DEBUG=True yazılarak veya
    # ortam değişkeni tanımlanarak açılabilir.
    debug: bool = False

    # Yemek analizi çalışma modu:
    # - 'hybrid': Sıralı Ollama + MobileNet karar uzlaştırma motoru (varsayılan).
    # - 'mobilenet_only': Yalnızca 25 sınıflı MobileNet (kontrollü karşılaştırma / geri dönüş).
    # - 'ollama_only': Yalnızca yerel Ollama VLM (kontrollü karşılaştırma).
    food_analysis_mode: FoodAnalysisMode = "hybrid"

    # OOD LogSumExp enerji eşiği kancası (Aşama 4 kalibrasyonuna kadar varsayılan None).
    # Üretimde keyfi eşik kullanılmaz; tanımlandığında sonlu bir reel sayı olmalıdır
    # (matematiksel olarak negatif LogSumExp değerleri de geçerlidir).
    hybrid_ood_energy_threshold: Optional[float] = Field(
        default=None,
        allow_inf_nan=False,
    )

    @field_validator("hybrid_ood_energy_threshold", mode="before")
    @classmethod
    def _validate_finite_threshold(cls, value: object) -> Optional[float]:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError(
                "hybrid_ood_energy_threshold boolean olamaz; sonlu bir sayı veya None olmalıdır."
            )
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "hybrid_ood_energy_threshold geçerli bir sayı olmalıdır."
            ) from exc
        if not math.isfinite(numeric):
            raise ValueError(
                "hybrid_ood_energy_threshold sonlu bir sayı olmalıdır (NaN/Infinity kabul edilmez)."
            )
        return numeric

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
