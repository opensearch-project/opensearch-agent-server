# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.

"""Server-side limits on a single agent run.

The operator sets these through :class:`~server.config.ServerConfig`; callers
cannot raise them:

* ``max_run_timeout_seconds``: wall-clock time for one run. A larger request
  ``timeout`` is lowered to it (:func:`resolve_run_timeout`).
* ``max_tool_calls_per_run``: tool calls one run may make. The
  :class:`ToolCallLimiter` hook cancels the calls past the limit and stops the
  agent's event loop, so the run ends with an error instead of looping on tools
  until the timeout.

The limiter counts the tool calls of the agent it is attached to. A tool that
runs its own sub-agent (for example the ART specialized agents) counts as one
call; the sub-agent's own calls are bounded by the run timeout only.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry

from server.constants import (
    DEFAULT_MAX_RUN_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOOL_CALLS_PER_RUN,
)

if TYPE_CHECKING:
    from server.config import ServerConfig

RUN_TIMEOUT_ERROR_CODE = "RUN_TIMEOUT"
"""AG-UI ``RUN_ERROR`` code for a run stopped at ``max_run_timeout_seconds``."""

TOOL_CALL_LIMIT_ERROR_CODE = "TOOL_CALL_LIMIT_EXCEEDED"
"""AG-UI ``RUN_ERROR`` code for a run stopped at ``max_tool_calls_per_run``."""

_INVALID_TIMEOUT_MESSAGE = "'timeout' must be a positive number of seconds."


@dataclass(frozen=True)
class RunLimits:
    """Per-run limits enforced by :class:`~server.agent_orchestrator.AgentOrchestrator`."""

    max_run_timeout_seconds: float = DEFAULT_MAX_RUN_TIMEOUT_SECONDS
    max_tool_calls_per_run: int = DEFAULT_MAX_TOOL_CALLS_PER_RUN

    @classmethod
    def from_config(cls, config: ServerConfig) -> RunLimits:
        """Build the limits from a validated server config."""
        return cls(
            max_run_timeout_seconds=config.max_run_timeout_seconds,
            max_tool_calls_per_run=config.max_tool_calls_per_run,
        )


class ToolCallLimitExceededError(RuntimeError):
    """Raised when a run stopped because it reached ``max_tool_calls_per_run``."""

    def __init__(self, limit: int) -> None:
        super().__init__(tool_call_limit_message(limit))
        self.limit = limit


def tool_call_limit_message(limit: int) -> str:
    """User-facing message for a run stopped at the tool-call limit."""
    return f"Run stopped: reached the limit of {limit} tool calls per run."


def run_timeout_message(timeout: float) -> str:
    """User-facing message for a run stopped at the run time limit."""
    return f"Run stopped: exceeded the maximum run time of {timeout:g}s."


def resolve_run_timeout(requested: Any, max_timeout: float) -> float:
    """Return the timeout to use for a run.

    Args:
        requested: The caller's timeout in seconds, or ``None`` when the caller
            did not send one.
        max_timeout: The operator's ``max_run_timeout_seconds``.

    Returns:
        ``max_timeout`` when ``requested`` is ``None``; otherwise ``requested``
        lowered to ``max_timeout`` if it is larger.

    Raises:
        ValueError: If ``requested`` is not a finite number greater than zero.
            Booleans and numeric strings are rejected.
    """
    if requested is None:
        return float(max_timeout)
    if isinstance(requested, bool) or not isinstance(requested, int | float):
        raise ValueError(_INVALID_TIMEOUT_MESSAGE)
    # math.isfinite() overflows on huge ints, which are finite anyway.
    if isinstance(requested, float) and not math.isfinite(requested):
        raise ValueError(_INVALID_TIMEOUT_MESSAGE)
    if requested <= 0:
        raise ValueError(_INVALID_TIMEOUT_MESSAGE)
    return float(min(requested, max_timeout))


class ToolCallLimiter(HookProvider):
    """Strands hook that stops a run after ``max_calls`` tool calls.

    Each ``BeforeToolCallEvent`` counts as one call. The call that goes past
    the limit, and any later call, is cancelled (the model gets an error tool
    result) and ``request_state["stop_event_loop"]`` is set, so Strands ends
    the run after the current batch of tool calls instead of asking the model
    again. Use one instance per run.
    """

    def __init__(self, max_calls: int) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        self.max_calls = max_calls
        self._calls = 0
        self._exceeded = False
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        """Tool calls requested so far, including cancelled ones."""
        return self._calls

    @property
    def exceeded(self) -> bool:
        """Whether the run asked for more than ``max_calls`` tool calls."""
        return self._exceeded

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        """Register the before-tool-call callback."""
        registry.add_callback(BeforeToolCallEvent, self._before_tool_call)

    def _before_tool_call(self, event: BeforeToolCallEvent) -> None:
        with self._lock:
            self._calls += 1
            over_limit = self._calls > self.max_calls
            if over_limit:
                self._exceeded = True
        if not over_limit:
            return
        event.cancel_tool = tool_call_limit_message(self.max_calls)
        request_state = event.invocation_state.setdefault("request_state", {})
        request_state["stop_event_loop"] = True
