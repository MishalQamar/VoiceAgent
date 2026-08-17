from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.language_models.chat_models import (
    BaseChatModel,
)
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.prompts import (
    VOICE_AGENT_SYSTEM_PROMPT,
)
from app.agent.state import VoiceAgentState
from app.agent.tools import VOICE_AGENT_TOOLS


MAX_USER_TEXT_CHARACTERS = 4_000


class VoiceAgentEventType(str, Enum):
    TEXT_DELTA = "text_delta"
    TOOL_USED = "tool_used"


@dataclass(frozen=True)
class VoiceAgentEvent:
    type: VoiceAgentEventType
    text: str = ""
    tool_name: str | None = None


class VoiceAgentGraph:
    def __init__(
        self,
        model: BaseChatModel,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        self.model = model.bind_tools(
            VOICE_AGENT_TOOLS
        )

        self.checkpointer = (
            checkpointer or InMemorySaver()
        )

        graph_builder = StateGraph(
            VoiceAgentState
        )

        graph_builder.add_node(
            "agent",
            self._call_model,
        )

        graph_builder.add_node(
            "tools",
            ToolNode(VOICE_AGENT_TOOLS),
        )

        graph_builder.add_edge(
            START,
            "agent",
        )

        graph_builder.add_conditional_edges(
            "agent",
            tools_condition,
        )

        graph_builder.add_edge(
            "tools",
            "agent",
        )

        self.graph = graph_builder.compile(
            checkpointer=self.checkpointer,
        )

    async def _call_model(
        self,
        state: VoiceAgentState,
    ) -> dict:
        model_messages = [
            SystemMessage(
                content=VOICE_AGENT_SYSTEM_PROMPT
            ),
            *state["messages"],
        ]

        response = await self.model.ainvoke(
            model_messages
        )

        return {
            "messages": [response],
        }

    async def stream(
        self,
        *,
        user_text: str,
        thread_id: str,
        callbacks: list[BaseCallbackHandler] | None = None,
    ) -> AsyncIterator[VoiceAgentEvent]:
        cleaned_text = self._validate_user_text(
            user_text
        )

        cleaned_thread_id = thread_id.strip()

        if not cleaned_thread_id:
            raise ValueError(
                "thread_id cannot be empty."
            )

        if len(cleaned_thread_id) > 255:
            raise ValueError(
                "thread_id cannot exceed 255 characters."
            )

        config = {
            "configurable": {
                "thread_id": cleaned_thread_id,
            },
            "callbacks": callbacks or [],
        }

        async for stream_part in self.graph.astream(
            {
                "messages": [
                    HumanMessage(
                        content=cleaned_text
                    )
                ]
            },
            config=config,
            stream_mode="messages",
            version="v2",
        ):
            if stream_part["type"] != "messages":
                continue

            message_chunk, metadata = (
                stream_part["data"]
            )

            graph_node = metadata.get(
                "langgraph_node"
            )

            if (
                graph_node == "tools"
                and isinstance(
                    message_chunk,
                    ToolMessage,
                )
            ):
                yield VoiceAgentEvent(
                    type=(
                        VoiceAgentEventType
                        .TOOL_USED
                    ),
                    tool_name=(
                        message_chunk.name
                        or "unknown_tool"
                    ),
                )

                continue

            if graph_node != "agent":
                continue

            text = self._extract_text(
                message_chunk.content
            )

            if text:
                yield VoiceAgentEvent(
                    type=(
                        VoiceAgentEventType
                        .TEXT_DELTA
                    ),
                    text=text,
                )

    @staticmethod
    def _validate_user_text(
        user_text: str,
    ) -> str:
        cleaned_text = user_text.strip()

        if not cleaned_text:
            raise ValueError(
                "User text cannot be empty."
            )

        if (
            len(cleaned_text)
            > MAX_USER_TEXT_CHARACTERS
        ):
            raise ValueError(
                "User text is too long."
            )

        return cleaned_text

    @staticmethod
    def _extract_text(
        content: object,
    ) -> str:
        if isinstance(content, str):
            return content

        if not isinstance(content, list):
            return ""

        text_parts: list[str] = []

        for block in content:
            if not isinstance(block, dict):
                continue

            if block.get("type") != "text":
                continue

            text = block.get("text")

            if isinstance(text, str):
                text_parts.append(text)

        return "".join(text_parts)
