import logging

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import (
    CORSMiddleware,
)
from starlette.websockets import (
    WebSocketState,
)

from app.config import get_settings
from app.voice.langchain_llm import LangChainLLM
from app.voice.openai_realtime_asr import (
    OpenAIRealtimeASR,
)
from app.voice.openai_tts import OpenAITTS
from app.voice.session import VoiceSession


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


app = FastAPI(
    title="Voice Agent API",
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

    llm = LangChainLLM(
        settings=settings,
    )

    tts = OpenAITTS(
        settings=settings,
    )

    session = VoiceSession(
        browser_socket=websocket,
        asr=asr,
        llm=llm,
        tts=tts,
        settings=settings,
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
