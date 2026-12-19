from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    app_name: str = "NEXUS AI"
    app_version: str = "0.1.0"
    environment: str = "development"

    # Gemini configuration

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.8-flash"

    # PostgreSQL configuration

    db_host: str = "127.0.0.1"
    db_port: int = 5432
    db_name: str = "nexus_ai"
    db_user: str = "nexus_app"
    db_password: SecretStr | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()