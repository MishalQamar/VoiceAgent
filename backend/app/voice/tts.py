from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TTSResult:
    audio: bytes
    media_type: str
    voice: str
    synthesis_ms: float


class TTSProvider(ABC):
    @abstractmethod
    async def synthesize(
        self,
        text: str,
    ) -> TTSResult:
        """Synthesize text into playable audio."""
