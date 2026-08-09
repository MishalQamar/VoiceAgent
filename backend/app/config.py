from functools import lru_cache

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    openai_api_key: str

    openai_realtime_url: str = (
        "wss://api.openai.com/v1/realtime"
    )

    asr_model: str = "gpt-4o-transcribe"
    asr_sample_rate: int = 24_000
    asr_language: str = "en"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
