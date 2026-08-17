import asyncio
import json
import logging
from dataclasses import dataclass
from time import perf_counter, perf_counter_ns
from typing import Any

from fastapi import WebSocket

from app.agent.graph import (
    VoiceAgentEventType,
    VoiceAgentGraph,
)
from app.config import Settings
from app.latency_callbacks import ToolLatencyCallback
from app.metrics import TurnMetrics
from app.voice.asr import (
    ASREvent,
    ASREventType,
    ASRProvider,
)
from app.voice.sentence_buffer import (
    SentenceBuffer,
)
from app.voice.tts import (
    TTSProvider,
    TTSResult,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMRequest:
    turn_id: str | None
    transcript: str


@dataclass(frozen=True)
class TTSRequest:
    turn_id: str | None
    sequence: int
    text: str


class VoiceSession:
    def __init__(
        self,
        *,
        browser_socket: WebSocket,
        asr: ASRProvider,
        agent: VoiceAgentGraph,
        tts: TTSProvider,
        settings: Settings,
        conversation_id: str,
    ) -> None:
        self.browser_socket = browser_socket
        self.asr = asr
        self.agent = agent
        self.tts = tts
        self.settings = settings
        self.conversation_id = conversation_id

        self.llm_requests: asyncio.Queue[
            LLMRequest
        ] = asyncio.Queue()

        self.tts_requests: asyncio.Queue[
            TTSRequest
        ] = asyncio.Queue()

        self.active_llm_task: asyncio.Task[
            None
        ] | None = None
        self.active_llm_turn_id: str | None = None

        self.active_tts_task: asyncio.Task[
            None
        ] | None = None
        self.active_tts_turn_id: str | None = None

        self.cancelled_turn_ids: set[str] = set()

        self.turn_metrics: dict[
            str,
            TurnMetrics,
        ] = {}

        self.audio_streaming = False

        self.audio_chunk_count = 0
        self.audio_bytes_received = 0

        self.started_at = perf_counter()

        self.browser_send_lock = asyncio.Lock()

        self.items_with_first_delta: set[str] = set()

    def _metrics_for(
        self,
        turn_id: str,
    ) -> TurnMetrics:
        metrics = self.turn_metrics.get(turn_id)

        if metrics is None:
            metrics = TurnMetrics(turn_id=turn_id)
            self.turn_metrics[turn_id] = metrics

        return metrics

    def _is_turn_cancelled(
        self,
        turn_id: str | None,
    ) -> bool:
        return (
            turn_id is not None
            and turn_id in self.cancelled_turn_ids
        )

    def _cancel_active_response(self) -> set[str]:
        interrupted_turn_ids: set[str] = set()

        if self.active_llm_turn_id is not None:
            interrupted_turn_ids.add(
                self.active_llm_turn_id
            )

        if self.active_tts_turn_id is not None:
            interrupted_turn_ids.add(
                self.active_tts_turn_id
            )

        if not interrupted_turn_ids:
            return set()

        self.cancelled_turn_ids.update(
            interrupted_turn_ids
        )

        llm_task = self.active_llm_task

        if (
            llm_task is not None
            and not llm_task.done()
        ):
            llm_task.cancel()

        tts_task = self.active_tts_task

        if (
            tts_task is not None
            and not tts_task.done()
        ):
            tts_task.cancel()

        return interrupted_turn_ids

    def _cancel_response_turn(
        self,
        turn_id: str,
    ) -> None:
        self.cancelled_turn_ids.add(turn_id)

        llm_task = self.active_llm_task

        if (
            self.active_llm_turn_id == turn_id
            and llm_task is not None
            and not llm_task.done()
        ):
            llm_task.cancel()

        tts_task = self.active_tts_task

        if (
            self.active_tts_turn_id == turn_id
            and tts_task is not None
            and not tts_task.done()
        ):
            tts_task.cancel()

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
                    "conversationId": (
                        self.conversation_id
                    ),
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

            llm_task = asyncio.create_task(
                self._process_llm_requests(),
                name="llm-worker",
            )

            tts_task = asyncio.create_task(
                self._process_tts_requests(),
                name="tts-worker",
            )

            tasks = {
                browser_task,
                asr_task,
                llm_task,
                tts_task,
            }

            done_tasks, pending_tasks = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_COMPLETED,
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
                task.result()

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

        if (
            control_type
            == "metrics.client_audio_started"
        ):
            await self._handle_client_audio_started(
                control_message
            )

            return

        if control_type == "assistant.cancel":
            turn_id = control_message.get("turnId")

            if not isinstance(turn_id, str) or not turn_id:
                await self._send_to_browser(
                    {
                        "type": "protocol.error",
                        "message": (
                            "assistant.cancel requires "
                            "a non-empty turnId."
                        ),
                    }
                )

                return

            self._cancel_response_turn(turn_id)

            metrics = self.turn_metrics.get(turn_id)

            if metrics is not None:
                metrics.cancel()

                await self._send_to_browser(
                    {
                        "type": "turn.metrics",
                        "metrics": metrics.as_dict(),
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

    async def _handle_client_audio_started(
        self,
        message: dict[str, Any],
    ) -> None:
        turn_id = str(message.get("turnId") or "")

        if not turn_id:
            return

        metrics = self._metrics_for(turn_id)

        client_measurements = {
            "decode": message.get("decodeMs"),
            "queue_wait": message.get("queueWaitMs"),
            "audio_pipeline": message.get(
                "audioPipelineMs"
            ),
            "browser_ttfa": message.get(
                "browserTtfaMs"
            ),
            "output_latency": message.get(
                "estimatedOutputLatencyMs"
            ),
        }

        for measurement, value in (
            client_measurements.items()
        ):
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                metrics.set_client_ms(
                    measurement,
                    value,
                )

        await self._send_to_browser(
            {
                "type": "turn.metrics",
                "metrics": metrics.as_dict(),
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
                "interrupted": False,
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
        turn_id = event.item_id

        if turn_id:
            metrics = self._metrics_for(turn_id)
            metrics.mark("speech_stopped")

        await self._send_to_browser(
            {
                "type": "vad.speech_stopped",
                "itemId": turn_id,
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
        turn_id = event.item_id
        transcript = (event.text or "").strip()
        asr_finalization_ms: float | None = None

        if turn_id:
            metrics = self._metrics_for(turn_id)
            metrics.mark("transcript_completed")

            asr_finalization_ms = (
                metrics.duration_ms(
                    "speech_stopped",
                    "transcript_completed",
                )
            )

        await self._send_to_browser(
            {
                "type": "transcript.completed",
                "itemId": turn_id,
                "transcript": transcript,
                "asrFinalizationMs": (
                    asr_finalization_ms
                ),
                "sessionElapsedMs": (
                    self._elapsed_ms()
                ),
            }
        )

        if not transcript or not turn_id:
            return

        await self.llm_requests.put(
            LLMRequest(
                turn_id=turn_id,
                transcript=transcript,
            )
        )

    async def _process_llm_requests(self) -> None:
        while True:
            request = await self.llm_requests.get()

            try:
                if self._is_turn_cancelled(
                    request.turn_id
                ):
                    continue

                llm_task = asyncio.create_task(
                    self._run_llm_request(request),
                    name=(
                        f"llm-turn-{request.turn_id}"
                    ),
                )

                self.active_llm_task = llm_task
                self.active_llm_turn_id = (
                    request.turn_id
                )

                try:
                    await llm_task

                except asyncio.CancelledError:
                    current_worker = (
                        asyncio.current_task()
                    )

                    if (
                        current_worker is not None
                        and current_worker.cancelling()
                    ):
                        raise

                    # Barge-in cancelled only the temporary
                    # turn task; keep this worker alive.

            finally:
                self.active_llm_task = None
                self.active_llm_turn_id = None
                self.llm_requests.task_done()

    async def _process_tts_requests(
        self,
    ) -> None:
        while True:
            request = await self.tts_requests.get()

            tts_task: asyncio.Task[None] | None = None

            try:
                if self._is_turn_cancelled(
                    request.turn_id
                ):
                    continue

                tts_task = asyncio.create_task(
                    self._run_tts_request(request),
                    name=(
                        f"tts-turn-{request.turn_id}"
                        f"-sentence-{request.sequence}"
                    ),
                )

                self.active_tts_task = tts_task
                self.active_tts_turn_id = (
                    request.turn_id
                )

                try:
                    await tts_task

                except asyncio.CancelledError:
                    current_worker = (
                        asyncio.current_task()
                    )

                    if (
                        current_worker is not None
                        and current_worker.cancelling()
                    ):
                        # The whole session is shutting down.
                        raise

                    # Only this temporary TTS request was
                    # cancelled; keep the worker alive.

            finally:
                if self.active_tts_task is tts_task:
                    self.active_tts_task = None
                    self.active_tts_turn_id = None

                self.tts_requests.task_done()

    async def _run_tts_request(
        self,
        request: TTSRequest,
    ) -> None:
        if self._is_turn_cancelled(request.turn_id):
            return

        metrics = (
            self._metrics_for(request.turn_id)
            if request.turn_id is not None
            else None
        )
        is_first_audio = request.sequence == 0

        if metrics is not None and is_first_audio:
            metrics.mark("first_tts_started")

        synthesis_started_at = perf_counter_ns()

        try:
            result = await self.tts.synthesize(
                request.text
            )

        except asyncio.CancelledError:
            if metrics is not None:
                metrics.cancel()

            raise

        except Exception as error:
            if self._is_turn_cancelled(
                request.turn_id
            ):
                return

            async with self.browser_send_lock:
                await self.browser_socket.send_json(
                    {
                        "type": "tts.error",
                        "turnId": request.turn_id,
                        "sequence": request.sequence,
                        "message": str(error),
                        "sessionElapsedMs": self._elapsed_ms(),
                    }
                )

            return

        synthesis_ms = (
            perf_counter_ns() - synthesis_started_at
        ) / 1_000_000

        if metrics is not None:
            metrics.add_ms(
                "tts_total",
                synthesis_ms,
            )

            if is_first_audio:
                metrics.mark("first_tts_completed")

        if self._is_turn_cancelled(
            request.turn_id
        ):
            return

        await self._send_tts_audio_to_browser(
            request=request,
            result=result,
        )

    async def _run_llm_request(
        self,
        request: LLMRequest,
    ) -> None:
        if self._is_turn_cancelled(request.turn_id):
            return

        metrics = (
            self._metrics_for(request.turn_id)
            if request.turn_id is not None
            else None
        )

        if metrics is not None:
            metrics.mark("llm_started")

        tool_callback = (
            ToolLatencyCallback(metrics)
            if metrics is not None
            else None
        )

        sentence_buffer = SentenceBuffer()
        full_response_parts: list[str] = []
        sentence_sequence = 0

        async with self.browser_send_lock:
            await self.browser_socket.send_json(
                {
                    "type": "llm.started",
                    "turnId": request.turn_id,
                    "conversationId": (
                        self.conversation_id
                    ),
                    "sessionElapsedMs": self._elapsed_ms(),
                }
            )

        try:
            async for agent_event in self.agent.stream(
                user_text=request.transcript,
                thread_id=self.conversation_id,
                callbacks=(
                    [tool_callback]
                    if tool_callback is not None
                    else None
                ),
            ):
                if self._is_turn_cancelled(
                    request.turn_id
                ):
                    sentence_buffer.clear()
                    return

                if (
                    agent_event.type
                    == VoiceAgentEventType.TOOL_USED
                ):
                    async with self.browser_send_lock:
                        await self.browser_socket.send_json(
                            {
                                "type": "tool.used",
                                "turnId": request.turn_id,
                                "toolName": (
                                    agent_event.tool_name
                                    or "unknown_tool"
                                ),
                                "sessionElapsedMs": self._elapsed_ms(),
                            }
                        )

                    continue

                text_delta = agent_event.text

                if not text_delta:
                    continue

                if metrics is not None:
                    metrics.mark("llm_first_token")

                full_response_parts.append(
                    text_delta
                )

                async with self.browser_send_lock:
                    await self.browser_socket.send_json(
                        {
                            "type": "llm.delta",
                            "turnId": request.turn_id,
                            "text": text_delta,
                            "sessionElapsedMs": self._elapsed_ms(),
                        }
                    )

                completed_sentences = (
                    sentence_buffer.add(text_delta)
                )

                for sentence in completed_sentences:
                    if self._is_turn_cancelled(
                        request.turn_id
                    ):
                        sentence_buffer.clear()
                        return

                    if metrics is not None:
                        metrics.mark(
                            "first_sentence_ready"
                        )

                    await self.tts_requests.put(
                        TTSRequest(
                            turn_id=request.turn_id,
                            sequence=sentence_sequence,
                            text=sentence,
                        )
                    )

                    sentence_sequence += 1

            if self._is_turn_cancelled(
                request.turn_id
            ):
                sentence_buffer.clear()
                return

            final_fragment = sentence_buffer.flush()

            if final_fragment:
                if metrics is not None:
                    metrics.mark(
                        "first_sentence_ready"
                    )

                await self.tts_requests.put(
                    TTSRequest(
                        turn_id=request.turn_id,
                        sequence=sentence_sequence,
                        text=final_fragment,
                    )
                )

            full_response = "".join(
                full_response_parts
            ).strip()

            if metrics is not None:
                metrics.mark("llm_completed")

            async with self.browser_send_lock:
                await self.browser_socket.send_json(
                    {
                        "type": "llm.completed",
                        "turnId": request.turn_id,
                        "text": full_response,
                        "sessionElapsedMs": self._elapsed_ms(),
                    }
                )

        except asyncio.CancelledError:
            sentence_buffer.clear()

            if metrics is not None:
                metrics.cancel()

            raise

        except Exception as error:
            sentence_buffer.clear()

            if self._is_turn_cancelled(
                request.turn_id
            ):
                return

            async with self.browser_send_lock:
                await self.browser_socket.send_json(
                    {
                        "type": "llm.error",
                        "turnId": request.turn_id,
                        "message": str(error),
                        "sessionElapsedMs": self._elapsed_ms(),
                    }
                )

    async def _send_tts_audio_to_browser(
        self,
        request: TTSRequest,
        result: TTSResult,
    ) -> None:
        if self._is_turn_cancelled(request.turn_id):
            return

        metadata = {
            "type": "tts.audio",
            "turnId": request.turn_id,
            "sequence": request.sequence,
            "mediaType": result.media_type,
            "voice": result.voice,
            "synthesisMs": result.synthesis_ms,
            "byteLength": len(result.audio),
            "sessionElapsedMs": self._elapsed_ms(),
        }

        async with self.browser_send_lock:
            await self.browser_socket.send_json(
                metadata
            )

            await self.browser_socket.send_bytes(
                result.audio
            )

        if (
            request.sequence == 0
            and request.turn_id is not None
        ):
            metrics = self._metrics_for(
                request.turn_id
            )
            metrics.mark("first_audio_sent")

            await self._send_to_browser(
                {
                    "type": "turn.metrics.backend",
                    "metrics": metrics.as_dict(),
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
