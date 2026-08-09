from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ASREventType(StrEnum):
    SESSION_READY = "session.ready"
    SPEECH_STARTED = "speech.started"
    SPEECH_STOPPED = "speech.stopped"
    TRANSCRIPT_DELTA = "transcript.delta"
    TRANSCRIPT_COMPLETED = "transcript.completed"
    ERROR = "error"
    OTHER = "other"


@dataclass(slots=True)
class ASREvent:
    type: ASREventType

    text: str | None = None

    item_id: str | None = None

    audio_start_ms: int | None = None

    audio_end_ms: int | None = None

    raw_event: dict[str, Any] | None = None


class ASRProvider(ABC):
    @abstractmethod
    async def connect(self) -> None:
        """Open and configure the ASR connection."""

    @abstractmethod
    async def send_audio(
        self,
        audio_bytes: bytes,
    ) -> None:
        """Send one PCM16 audio chunk."""

    @abstractmethod
    async def receive_event(self) -> ASREvent:
        """Wait for and return one ASR event."""

    @abstractmethod
    async def close(self) -> None:
        """Close the ASR connection."""