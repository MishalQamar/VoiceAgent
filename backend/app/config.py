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

    llm_model: str = "gpt-4.1-mini"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 120

    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "coral"
    tts_response_format: str = "wav"

    tts_instructions: str = (
        "Speak naturally in a warm, conversational tone. "
        "Do not sound like you are reading a document."
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
