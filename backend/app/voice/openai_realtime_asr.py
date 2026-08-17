import asyncio
import base64
import json
from typing import Any
from urllib.parse import urlencode

from websockets.asyncio.client import (
    ClientConnection,
    connect,
)

from app.config import Settings
from app.voice.asr import (
    ASREvent,
    ASREventType,
    ASRProvider,
)


class OpenAIRealtimeASR(ASRProvider):
    def __init__(self, settings: Settings):
        self.settings = settings

        self.connection: (
            ClientConnection | None
        ) = None

    async def connect(self) -> None:
        query_string = urlencode(
            {
                "intent": "transcription",
            }
        )

        websocket_url = (
            f"{self.settings.openai_realtime_url}"
            f"?{query_string}"
        )

        self.connection = await connect(
            websocket_url,
            additional_headers={
                "Authorization": (
                    "Bearer "
                    f"{self.settings.openai_api_key}"
                ),
            },
            open_timeout=10,
            ping_interval=20,
            ping_timeout=20,
            compression=None,
        )

        await self._send_session_configuration()

        # Wait until OpenAI confirms that it accepted
        # our transcription configuration.
        try:
            async with asyncio.timeout(10):
                while True:
                    provider_event = (
                        await self._receive_raw_event()
                    )

                    event_type = provider_event.get(
                        "type"
                    )

                    if event_type == "session.updated":
                        return

                    if event_type == "error":
                        raise RuntimeError(
                            self._extract_error_message(
                                provider_event
                            )
                        )

        except Exception:
            await self.close()
            raise

    async def _send_session_configuration(
        self,
    ) -> None:
        connection = self._require_connection()

        configuration = {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": (
                                self.settings
                                .asr_sample_rate
                            ),
                        },
                        "noise_reduction": {
                            "type": "far_field",
                        },
                        "transcription": {
                            "model": (
                                self.settings
                                .asr_model
                            ),
                            "language": (
                                self.settings
                                .asr_language
                            ),
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 500,
                        },
                    }
                },
            },
        }

        await connection.send(
            json.dumps(
                configuration,
                separators=(",", ":"),
            )
        )

    async def send_audio(
        self,
        audio_bytes: bytes,
    ) -> None:
        connection = self._require_connection()

        encoded_audio = base64.b64encode(
            audio_bytes
        ).decode("ascii")

        event = {
            "type": "input_audio_buffer.append",
            "audio": encoded_audio,
        }

        await connection.send(
            json.dumps(
                event,
                separators=(",", ":"),
            )
        )

    async def receive_event(self) -> ASREvent:
        provider_event = (
            await self._receive_raw_event()
        )

        provider_event_type = provider_event.get(
            "type"
        )

        if (
            provider_event_type
            == "input_audio_buffer.speech_started"
        ):
            return ASREvent(
                type=ASREventType.SPEECH_STARTED,
                item_id=provider_event.get(
                    "item_id"
                ),
                audio_start_ms=provider_event.get(
                    "audio_start_ms"
                ),
                raw_event=provider_event,
            )

        if (
            provider_event_type
            == "input_audio_buffer.speech_stopped"
        ):
            return ASREvent(
                type=ASREventType.SPEECH_STOPPED,
                item_id=provider_event.get(
                    "item_id"
                ),
                audio_end_ms=provider_event.get(
                    "audio_end_ms"
                ),
                raw_event=provider_event,
            )

        if (
            provider_event_type
            == (
                "conversation.item."
                "input_audio_transcription.delta"
            )
        ):
            return ASREvent(
                type=ASREventType.TRANSCRIPT_DELTA,
                text=provider_event.get(
                    "delta",
                    "",
                ),
                item_id=provider_event.get(
                    "item_id"
                ),
                raw_event=provider_event,
            )

        if (
            provider_event_type
            == (
                "conversation.item."
                "input_audio_transcription."
                "completed"
            )
        ):
            return ASREvent(
                type=(
                    ASREventType
                    .TRANSCRIPT_COMPLETED
                ),
                text=provider_event.get(
                    "transcript",
                    "",
                ),
                item_id=provider_event.get(
                    "item_id"
                ),
                raw_event=provider_event,
            )

        if provider_event_type == "error":
            return ASREvent(
                type=ASREventType.ERROR,
                text=self._extract_error_message(
                    provider_event
                ),
                raw_event=provider_event,
            )

        return ASREvent(
            type=ASREventType.OTHER,
            raw_event=provider_event,
        )

    async def _receive_raw_event(
        self,
    ) -> dict[str, Any]:
        connection = self._require_connection()

        raw_message = await connection.recv()

        if isinstance(raw_message, bytes):
            raw_message = raw_message.decode(
                "utf-8"
            )

        parsed_message = json.loads(raw_message)

        if not isinstance(parsed_message, dict):
            raise RuntimeError(
                "OpenAI sent an unexpected event."
            )

        return parsed_message

    def _extract_error_message(
        self,
        event: dict[str, Any],
    ) -> str:
        error = event.get("error")

        if isinstance(error, dict):
            message = error.get("message")

            if isinstance(message, str):
                return message

        return "Unknown realtime ASR error"

    def _require_connection(
        self,
    ) -> ClientConnection:
        if self.connection is None:
            raise RuntimeError(
                "ASR is not connected."
            )

        return self.connection

    async def close(self) -> None:
        if self.connection is None:
            return

        await self.connection.close()
        self.connection = None
