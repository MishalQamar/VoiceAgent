from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum


class ChatRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class ChatMessage:
    role: ChatRole
    content: str


class LLMEventType(str, Enum):
    TEXT_DELTA = "text_delta"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass(frozen=True)
class LLMEvent:
    type: LLMEventType
    text: str = ""


class LLMProvider(ABC):
    @abstractmethod
    def stream_response(
        self,
        messages: list[ChatMessage],
    ) -> AsyncIterator[LLMEvent]:
        raise NotImplementedError