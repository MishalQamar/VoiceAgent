from langchain.chat_models import init_chat_model

from app.config import Settings
from app.voice.llm import (
    ChatMessage,
    LLMEvent,
    LLMEventType,
    LLMProvider,
)


class LangChainLLM(LLMProvider):
    def __init__(self, settings: Settings):
        self.settings = settings

        self.model = init_chat_model(
            model=self.settings.llm_model,
            model_provider="openai",
            api_key=self.settings.openai_api_key,
            temperature=(
                self.settings.llm_temperature
            ),
            max_tokens=self.settings.llm_max_tokens,
        )

    async def stream_response(
        self,
        messages: list[ChatMessage],
    ):
        model_messages = [
            {
                "role": message.role.value,
                "content": message.content,
            }
            for message in messages
        ]

        response_parts: list[str] = []

        try:
            async for chunk in self.model.astream(
                model_messages
            ):
                text = chunk.text

                if not text:
                    continue

                response_parts.append(text)

                yield LLMEvent(
                    type=LLMEventType.TEXT_DELTA,
                    text=text,
                )

            complete_response = "".join(
                response_parts
            )

            yield LLMEvent(
                type=LLMEventType.COMPLETED,
                text=complete_response,
            )

        except Exception as error:
            yield LLMEvent(
                type=LLMEventType.ERROR,
                text=f"LLM request failed: {error}",
            )