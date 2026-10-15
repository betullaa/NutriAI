from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Uygulama ayarları — değerler Pydantic Settings ile .env dosyasından okunur.

    Şu an temel ayarlar tanımlıdır.
    AI servisi entegrasyonu yapıldığında ilgili API anahtarları
    buraya eklenir (.env dosyasından okunacak şekilde).
    """

    app_name: str = "NutriAI API"

    # Güvenlik gereği varsayılan False'tur (üretim güvenliği).
    # Yerel geliştirmede .env dosyasına DEBUG=True yazılarak veya
    # ortam değişkeni tanımlanarak açılabilir.
    debug: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
