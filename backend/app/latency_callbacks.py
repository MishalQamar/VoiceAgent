from __future__ import annotations

from typing import Any
from uuid import UUID
import time

from langchain_core.callbacks import AsyncCallbackHandler

from app.metrics import TurnMetrics


class ToolLatencyCallback(AsyncCallbackHandler):
    def __init__(
        self,
        metrics: TurnMetrics,
    ) -> None:
        self.metrics = metrics
        self.tool_starts: dict[str, int] = {}

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self.tool_starts[str(run_id)] = (
            time.perf_counter_ns()
        )

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish_tool(run_id)

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish_tool(run_id)

    def _finish_tool(
        self,
        run_id: UUID,
    ) -> None:
        started_at = self.tool_starts.pop(
            str(run_id),
            None,
        )

        if started_at is None:
            return

        elapsed_ms = (
            time.perf_counter_ns() - started_at
        ) / 1_000_000

        self.metrics.add_ms(
            "tool_total",
            elapsed_ms,
        )
