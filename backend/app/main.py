from contextlib import asynccontextmanager
import logging
from uuid import uuid4

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import (
    CORSMiddleware,
)
from langchain.chat_models import init_chat_model
from starlette.websockets import (
    WebSocketState,
)

from app.agent.graph import VoiceAgentGraph
from app.config import get_settings
from app.voice.openai_realtime_asr import (
    OpenAIRealtimeASR,
)
from app.voice.openai_tts import OpenAITTS
from app.voice.session import VoiceSession


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    chat_model = init_chat_model(
        model=settings.llm_model,
        model_provider="openai",
        api_key=settings.openai_api_key,
        temperature=0.2,
        max_tokens=250,
    )

    app.state.voice_agent = VoiceAgentGraph(
        model=chat_model,
    )

    yield


app = FastAPI(
    title="Voice Agent API",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
    }


@app.websocket("/ws/voice")
async def voice_websocket(
    websocket: WebSocket,
):
    await websocket.accept()

    logger.info(
        "Browser voice WebSocket connected"
    )

    settings = get_settings()

    asr = OpenAIRealtimeASR(
        settings=settings,
    )

    tts = OpenAITTS(
        settings=settings,
    )

    conversation_id = str(uuid4())

    session = VoiceSession(
        browser_socket=websocket,
        asr=asr,
        agent=websocket.app.state.voice_agent,
        tts=tts,
        settings=settings,
        conversation_id=conversation_id,
    )

    try:
        await session.run()

    except Exception as error:
        logger.exception(
            "Voice session failed"
        )

        if (
            websocket.application_state
            == WebSocketState.CONNECTED
        ):
            await websocket.send_json(
                {
                    "type": "session.error",
                    "message": str(error),
                }
            )

    finally:
        if (
            websocket.application_state
            == WebSocketState.CONNECTED
        ):
            await websocket.close()

        logger.info(
            "Browser voice WebSocket closed"
        )
