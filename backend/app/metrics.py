from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import time


@dataclass(slots=True)
class TurnMetrics:
    turn_id: str

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    marks_ns: dict[str, int] = field(
        default_factory=dict
    )

    accumulated_ms: dict[str, float] = field(
        default_factory=dict
    )

    client_ms: dict[str, float] = field(
        default_factory=dict
    )

    status: str = "running"

    def mark(self, event: str) -> None:
        """
        Save an event's first timestamp.

        Calling mark() twice with the same event will not
        replace the original timestamp.
        """
        if event not in self.marks_ns:
            self.marks_ns[event] = time.perf_counter_ns()

    def duration_ms(
        self,
        start_event: str,
        end_event: str,
    ) -> float | None:
        start = self.marks_ns.get(start_event)
        end = self.marks_ns.get(end_event)

        if start is None or end is None:
            return None

        return round(
            (end - start) / 1_000_000,
            2,
        )

    def add_ms(
        self,
        measurement: str,
        milliseconds: float,
    ) -> None:
        """
        Add durations that may happen multiple times.

        Tool calls and TTS synthesis may run more than once
        during one turn.
        """
        if not math.isfinite(milliseconds):
            return

        milliseconds = max(0.0, milliseconds)

        current = self.accumulated_ms.get(
            measurement,
            0.0,
        )

        self.accumulated_ms[measurement] = round(
            current + milliseconds,
            2,
        )

    def set_client_ms(
        self,
        measurement: str,
        milliseconds: float | int | None,
    ) -> None:
        if milliseconds is None:
            return

        value = float(milliseconds)

        if not math.isfinite(value):
            return

        self.client_ms[measurement] = round(
            max(0.0, value),
            2,
        )

    def complete(self) -> None:
        self.status = "completed"
        self.mark("turn_completed")

    def cancel(self) -> None:
        self.status = "cancelled"
        self.mark("turn_cancelled")

    def as_dict(self) -> dict[str, object]:
        return {
            "turnId": self.turn_id,
            "createdAt": self.created_at.isoformat(),
            "status": self.status,
            # ASR
            "asrFinalizationMs": self.duration_ms(
                "speech_stopped",
                "transcript_completed",
            ),
            # LLM
            "llmTtftMs": self.duration_ms(
                "llm_started",
                "llm_first_token",
            ),
            "llmToFirstSentenceMs": self.duration_ms(
                "llm_started",
                "first_sentence_ready",
            ),
            "sentenceBufferMs": self.duration_ms(
                "llm_first_token",
                "first_sentence_ready",
            ),
            "llmTotalMs": self.duration_ms(
                "llm_started",
                "llm_completed",
            ),
            # Tools
            "toolTotalMs": self.accumulated_ms.get(
                "tool_total",
                0.0,
            ),
            # TTS
            "ttsFirstChunkMs": self.duration_ms(
                "first_tts_started",
                "first_tts_completed",
            ),
            "ttsTotalMs": self.accumulated_ms.get(
                "tts_total",
                0.0,
            ),
            # Backend response
            "transcriptToAudioSentMs": self.duration_ms(
                "transcript_completed",
                "first_audio_sent",
            ),
            "speechStoppedToAudioSentMs": self.duration_ms(
                "speech_stopped",
                "first_audio_sent",
            ),
            # Browser
            "clientDecodeMs": self.client_ms.get(
                "decode",
            ),
            "clientQueueWaitMs": self.client_ms.get(
                "queue_wait",
            ),
            "clientAudioPipelineMs": self.client_ms.get(
                "audio_pipeline",
            ),
            "browserTtfaMs": self.client_ms.get(
                "browser_ttfa",
            ),
            "estimatedOutputLatencyMs": self.client_ms.get(
                "output_latency",
            ),
        }
