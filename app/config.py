from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "local"
    log_level: str = "INFO"

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    llm_timeout_seconds: float = 30.0
    llm_max_transport_retries: int = 3
    llm_backoff_base_seconds: float = 0.5
    llm_max_repair_retries: int = 2

    database_url: str = "postgresql://postgres:postgres@localhost:5432/ecommerce"
    readonly_database_url: str = (
        "postgresql://llm_readonly:llm_readonly_pass@localhost:5432/ecommerce"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
