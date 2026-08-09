import asyncio
import json
import logging
from time import perf_counter
from typing import Any

from fastapi import WebSocket

from app.config import Settings
from app.voice.asr import (
    ASREvent,
    ASREventType,
    ASRProvider,
)


logger = logging.getLogger(__name__)


class VoiceSession:
    def __init__(
        self,
        browser_socket: WebSocket,
        asr: ASRProvider,
        settings: Settings,
    ):
        self.browser_socket = browser_socket
        self.asr = asr
        self.settings = settings

        self.audio_streaming = False

        self.audio_chunk_count = 0
        self.audio_bytes_received = 0

        self.started_at = perf_counter()

        self.browser_send_lock = asyncio.Lock()

        self.items_with_first_delta: set[str] = set()

    async def run(self) -> None:
        try:
            connection_started_at = perf_counter()

            await self.asr.connect()

            asr_connection_ms = round(
                (
                    perf_counter()
                    - connection_started_at
                )
                * 1000,
                2,
            )

            await self._send_to_browser(
                {
                    "type": "session.ready",
                    "asr": {
                        "provider": "openai",
                        "model": (
                            self.settings.asr_model
                        ),
                        "sampleRate": (
                            self.settings
                            .asr_sample_rate
                        ),
                        "connectionTimeMs": (
                            asr_connection_ms
                        ),
                    },
                }
            )

            browser_task = asyncio.create_task(
                self._receive_browser_messages(),
                name="browser-to-asr",
            )

            asr_task = asyncio.create_task(
                self._receive_asr_events(),
                name="asr-to-browser",
            )

            done_tasks, pending_tasks = (
                await asyncio.wait(
                    {
                        browser_task,
                        asr_task,
                    },
                    return_when=(
                        asyncio.FIRST_COMPLETED
                    ),
                )
            )

            # If one side stops, cancel the other side.
            for task in pending_tasks:
                task.cancel()

            await asyncio.gather(
                *pending_tasks,
                return_exceptions=True,
            )

            # Re-raise unexpected errors from whichever
            # task ended first.
            for task in done_tasks:
                exception = task.exception()

                if exception is not None:
                    raise exception

        finally:
            await self.asr.close()

    async def _receive_browser_messages(
        self,
    ) -> None:
        while True:
            message = (
                await self.browser_socket.receive()
            )

            message_type = message.get("type")

            if (
                message_type
                == "websocket.disconnect"
            ):
                logger.info(
                    "Browser disconnected from "
                    "voice session"
                )

                return

            audio_bytes = message.get("bytes")

            if audio_bytes is not None:
                await self._handle_audio_chunk(
                    audio_bytes
                )

                continue

            text_message = message.get("text")

            if text_message is not None:
                await self._handle_control_message(
                    text_message
                )

    async def _handle_control_message(
        self,
        text_message: str,
    ) -> None:
        try:
            control_message = json.loads(
                text_message
            )
        except json.JSONDecodeError:
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "Control messages must "
                        "contain valid JSON."
                    ),
                }
            )

            return

        if not isinstance(control_message, dict):
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "Control message must "
                        "be a JSON object."
                    ),
                }
            )

            return

        control_type = control_message.get(
            "type"
        )

        if control_type == "client.hello":
            await self._send_to_browser(
                {
                    "type": "client.hello.received",
                }
            )

            return

        if control_type == "audio.start":
            await self._handle_audio_start(
                control_message
            )

            return

        if control_type == "audio.stop":
            self.audio_streaming = False

            await self._send_to_browser(
                {
                    "type": "audio.stopped",
                    "audioChunkCount": (
                        self.audio_chunk_count
                    ),
                    "audioBytesReceived": (
                        self.audio_bytes_received
                    ),
                }
            )

            return

        await self._send_to_browser(
            {
                "type": "protocol.warning",
                "message": (
                    "Unknown control message: "
                    f"{control_type}"
                ),
            }
        )

    async def _handle_audio_start(
        self,
        control_message: dict[str, Any],
    ) -> None:
        audio_format = control_message.get(
            "audioFormat"
        )

        if not isinstance(audio_format, dict):
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "audio.start requires "
                        "audioFormat."
                    ),
                }
            )

            return

        received_encoding = audio_format.get(
            "encoding"
        )

        received_sample_rate = audio_format.get(
            "sampleRate"
        )

        received_channels = audio_format.get(
            "channels"
        )

        if received_encoding != "pcm_s16le":
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "Expected pcm_s16le audio."
                    ),
                }
            )

            return

        if (
            received_sample_rate
            != self.settings.asr_sample_rate
        ):
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "Expected "
                        f"{self.settings.asr_sample_rate}"
                        " Hz audio."
                    ),
                }
            )

            return

        if received_channels != 1:
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "Expected mono audio."
                    ),
                }
            )

            return

        self.audio_streaming = True

        await self._send_to_browser(
            {
                "type": "audio.started",
                "audioFormat": {
                    "encoding": "pcm_s16le",
                    "sampleRate": (
                        self.settings
                        .asr_sample_rate
                    ),
                    "channels": 1,
                },
            }
        )

    async def _handle_audio_chunk(
        self,
        audio_bytes: bytes,
    ) -> None:
        if not self.audio_streaming:
            return

        expected_chunk_bytes = 960

        if len(audio_bytes) != expected_chunk_bytes:
            await self._send_to_browser(
                {
                    "type": "protocol.error",
                    "message": (
                        "Expected a 960-byte "
                        "audio chunk but received "
                        f"{len(audio_bytes)} bytes."
                    ),
                }
            )

            return

        self.audio_chunk_count += 1
        self.audio_bytes_received += len(
            audio_bytes
        )

        await self.asr.send_audio(audio_bytes)

        # Send one transport report per second.
        if self.audio_chunk_count % 50 == 0:
            await self._send_to_browser(
                {
                    "type": "audio.received",
                    "audioChunkCount": (
                        self.audio_chunk_count
                    ),
                    "audioBytesReceived": (
                        self.audio_bytes_received
                    ),
                    "latestChunkBytes": len(
                        audio_bytes
                    ),
                    "sessionElapsedMs": (
                        self._elapsed_ms()
                    ),
                }
            )

    async def _receive_asr_events(
        self,
    ) -> None:
        while True:
            event = await self.asr.receive_event()

            if (
                event.type
                == ASREventType.SPEECH_STARTED
            ):
                await self._handle_speech_started(
                    event
                )

                continue

            if (
                event.type
                == ASREventType.SPEECH_STOPPED
            ):
                await self._handle_speech_stopped(
                    event
                )

                continue

            if (
                event.type
                == ASREventType.TRANSCRIPT_DELTA
            ):
                await self._handle_transcript_delta(
                    event
                )

                continue

            if (
                event.type
                == ASREventType
                .TRANSCRIPT_COMPLETED
            ):
                await (
                    self
                    ._handle_transcript_completed(
                        event
                    )
                )

                continue

            if event.type == ASREventType.ERROR:
                await self._send_to_browser(
                    {
                        "type": "asr.error",
                        "message": event.text,
                    }
                )

                raise RuntimeError(
                    event.text
                    or "Unknown ASR error"
                )

    async def _handle_speech_started(
        self,
        event: ASREvent,
    ) -> None:
        await self._send_to_browser(
            {
                "type": "vad.speech_started",
                "itemId": event.item_id,
                "audioStartMs": (
                    event.audio_start_ms
                ),
                "sessionElapsedMs": (
                    self._elapsed_ms()
                ),
            }
        )

    async def _handle_speech_stopped(
        self,
        event: ASREvent,
    ) -> None:
        await self._send_to_browser(
            {
                "type": "vad.speech_stopped",
                "itemId": event.item_id,
                "audioEndMs": event.audio_end_ms,
                "sessionElapsedMs": (
                    self._elapsed_ms()
                ),
            }
        )

    async def _handle_transcript_delta(
        self,
        event: ASREvent,
    ) -> None:
        is_first_delta = False

        if (
            event.item_id
            and event.item_id
            not in self.items_with_first_delta
        ):
            self.items_with_first_delta.add(
                event.item_id
            )

            is_first_delta = True

        await self._send_to_browser(
            {
                "type": "transcript.delta",
                "itemId": event.item_id,
                "delta": event.text or "",
                "isFirstDelta": is_first_delta,
                "sessionElapsedMs": (
                    self._elapsed_ms()
                ),
            }
        )

    async def _handle_transcript_completed(
        self,
        event: ASREvent,
    ) -> None:
        await self._send_to_browser(
            {
                "type": "transcript.completed",
                "itemId": event.item_id,
                "transcript": event.text or "",
                "sessionElapsedMs": (
                    self._elapsed_ms()
                ),
            }
        )

    async def _send_to_browser(
        self,
        message: dict[str, Any],
    ) -> None:
        async with self.browser_send_lock:
            await self.browser_socket.send_json(
                message
            )

    def _elapsed_ms(self) -> float:
        return round(
            (
                perf_counter()
                - self.started_at
            )
            * 1000,
            2,
        )
