"""Настройки сервиса из .env (pydantic-settings)."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # БД
    database_url: str = "postgresql+psycopg2://avatar:avatar@db:5432/avatars"

    # Безопасность
    api_key: str = "change_me"

    # Хранилище
    storage_dir: str = "storage"

    # Пайплайн (из этапа а)
    device: str = "cuda"
    low_vram: bool = True
    work_size: int = 768

    # CORS
    cors_origins: str = "*"


@lru_cache
def get_settings() -> Settings:
    return Settings()