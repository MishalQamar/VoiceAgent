from time import perf_counter

from openai import AsyncOpenAI

from app.config import Settings
from app.voice.tts import (
    TTSProvider,
    TTSResult,
)


class OpenAITTS(TTSProvider):
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key,
        )

    async def synthesize(
        self,
        text: str,
    ) -> TTSResult:
        cleaned_text = text.strip()

        if not cleaned_text:
            raise ValueError(
                "TTS cannot synthesize empty text."
            )

        started_at = perf_counter()

        response = await self.client.audio.speech.create(
            model=self.settings.tts_model,
            voice=self.settings.tts_voice,
            input=cleaned_text,
            instructions=self.settings.tts_instructions,
            response_format=self.settings.tts_response_format,
        )

        synthesis_ms = (
            perf_counter() - started_at
        ) * 1000

        return TTSResult(
            audio=response.content,
            media_type="audio/wav",
            voice=self.settings.tts_voice,
            synthesis_ms=round(
                synthesis_ms,
                2,
            ),
        )
