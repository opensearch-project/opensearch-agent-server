# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.

"""Tests for the server-side run limits (run time and tool calls per run).

The orchestrator and route tests drive a real Strands ``Agent`` (and, for
``run``, the real ``ag_ui_strands`` wrapper) with a scripted model that keeps
asking for a tool, so they exercise the actual hook and event-loop behavior.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ag_ui.core import EventType, RunAgentInput, UserMessage
from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent, HookRegistry
from strands.models.model import Model

import server.run_routes as run_routes
from server.agent_orchestrator import AgentOrchestrator
from server.config import ServerConfig
from server.run_limits import (
    RUN_TIMEOUT_ERROR_CODE,
    TOOL_CALL_LIMIT_ERROR_CODE,
    RunLimits,
    ToolCallLimiter,
    ToolCallLimitExceededError,
    resolve_run_timeout,
)
from server.validators import ValidatedRunAgentInput

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _ScriptedToolModel(Model):
    """Model that asks for the ``ping`` tool ``tool_turns`` times, then answers.

    ``tool_turns=None`` asks for the tool forever, like an agent stuck in a loop.
    """

    def __init__(
        self, tool_turns: int | None = None, delay: float = 0.0, tools_per_turn: int = 1
    ) -> None:
        self.tool_turns = tool_turns
        self.delay = delay
        self.tools_per_turn = tools_per_turn
        self.calls = 0

    def update_config(self, **model_config: Any) -> None:
        pass

    def get_config(self) -> dict:
        return {}

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        yield {"messageStart": {"role": "assistant"}}
        if self.tool_turns is None or self.calls <= self.tool_turns:
            for i in range(self.tools_per_turn):
                tool_use_id = f"tool-{self.calls}-{i}"
                start = {"toolUse": {"toolUseId": tool_use_id, "name": "ping"}}
                yield {"contentBlockStart": {"start": start}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockDelta": {"delta": {"text": "done"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}


class _PingTool:
    """A ``ping`` tool that counts how many times it actually ran."""

    def __init__(self) -> None:
        self.runs = 0

        @tool(name="ping")
        def ping() -> str:
            """Return pong."""
            self.runs += 1
            return "pong"

        self.tool = ping


def _orchestrator(limits: RunLimits, model: Model, ping: _PingTool):
    router = MagicMock()
    router.route.return_value = SimpleNamespace(name="default")
    orch = AgentOrchestrator(router, limits=limits)
    orch.register_agent_factory(
        name="default",
        factory=lambda: Agent(model=model, tools=[ping.tool], callback_handler=None),
    )
    return orch


def _run_input() -> RunAgentInput:
    return RunAgentInput(
        thread_id="thread-1",
        run_id="run-1",
        state={},
        messages=[UserMessage(id="m1", role="user", content="hi")],
        tools=[],
        context=[],
        forwarded_props={},
    )


async def _collect(orch: AgentOrchestrator) -> list:
    return [e async for e in orch.run(_run_input(), agent_name="default")]


def _before_tool_event() -> SimpleNamespace:
    return SimpleNamespace(cancel_tool=False, invocation_state={})


# ---------------------------------------------------------------------------
# resolve_run_timeout
# ---------------------------------------------------------------------------


class TestResolveRunTimeout:
    def test_missing_timeout_uses_max(self):
        assert resolve_run_timeout(None, 600.0) == 600.0

    def test_timeout_above_max_is_clamped(self):
        assert resolve_run_timeout(86_400, 600.0) == 600.0

    def test_timeout_below_max_is_kept(self):
        assert resolve_run_timeout(30, 600.0) == 30.0

    def test_fractional_timeout_is_kept(self):
        assert resolve_run_timeout(0.5, 600.0) == 0.5

    def test_huge_integer_timeout_is_clamped(self):
        # Larger than any float; math.isfinite() would raise OverflowError.
        assert resolve_run_timeout(10**400, 600.0) == 600.0

    @pytest.mark.parametrize(
        "bad", [0, -1, -0.5, "600", True, False, math.nan, math.inf, [], {}]
    )
    def test_invalid_timeout_rejected(self, bad):
        with pytest.raises(ValueError, match="positive number"):
            resolve_run_timeout(bad, 600.0)


# ---------------------------------------------------------------------------
# ToolCallLimiter
# ---------------------------------------------------------------------------


class TestToolCallLimiter:
    def test_rejects_limit_below_one(self):
        with pytest.raises(ValueError):
            ToolCallLimiter(0)

    def test_registers_before_tool_call_callback(self):
        registry = HookRegistry()
        registry.add_hook(ToolCallLimiter(3))
        assert len(registry._registered_callbacks[BeforeToolCallEvent]) == 1

    def test_calls_up_to_limit_are_allowed(self):
        limiter = ToolCallLimiter(2)
        events = [_before_tool_event(), _before_tool_event()]
        for event in events:
            limiter._before_tool_call(event)
        assert limiter.calls == 2
        assert not limiter.exceeded
        assert all(e.cancel_tool is False for e in events)
        assert all(e.invocation_state == {} for e in events)

    def test_call_past_limit_is_cancelled_and_stops_loop(self):
        limiter = ToolCallLimiter(1)
        limiter._before_tool_call(_before_tool_event())
        over = _before_tool_event()
        limiter._before_tool_call(over)
        assert limiter.exceeded
        assert "limit of 1 tool calls" in over.cancel_tool
        assert over.invocation_state["request_state"]["stop_event_loop"] is True


# ---------------------------------------------------------------------------
# Defaults and config wiring
# ---------------------------------------------------------------------------


class TestRunLimitsDefaults:
    def test_defaults(self):
        limits = RunLimits()
        assert limits.max_run_timeout_seconds == 600.0
        assert limits.max_tool_calls_per_run == 50

    def test_orchestrator_uses_defaults_without_limits(self):
        assert AgentOrchestrator(MagicMock())._limits == RunLimits()

    def test_from_config(self):
        config = ServerConfig(max_run_timeout_seconds=42, max_tool_calls_per_run=7)
        assert RunLimits.from_config(config) == RunLimits(42.0, 7)


# ---------------------------------------------------------------------------
# AgentOrchestrator.invoke (POST /invoke)
# ---------------------------------------------------------------------------


class TestInvokeLimits:
    @pytest.mark.asyncio
    async def test_tool_call_limit_stops_run(self):
        model, ping = _ScriptedToolModel(), _PingTool()
        orch = _orchestrator(RunLimits(30, 3), model, ping)

        with pytest.raises(ToolCallLimitExceededError, match="limit of 3 tool calls"):
            await orch.invoke(prompt="hi", agent_name="default")

        assert ping.runs == 3
        # Three allowed tool turns plus the turn whose call was cancelled; the
        # model is not asked again after the stop.
        assert model.calls == 4

    @pytest.mark.asyncio
    async def test_limit_crossed_inside_one_tool_batch(self):
        # Two tool calls per model turn and a limit of 3: the second turn's
        # second call is cancelled and the run stops after that batch.
        model, ping = _ScriptedToolModel(tools_per_turn=2), _PingTool()
        orch = _orchestrator(RunLimits(30, 3), model, ping)

        with pytest.raises(ToolCallLimitExceededError):
            await orch.invoke(prompt="hi", agent_name="default")

        assert ping.runs == 3
        assert model.calls == 2

    @pytest.mark.asyncio
    async def test_run_under_limit_returns_answer(self):
        model, ping = _ScriptedToolModel(tool_turns=3), _PingTool()
        orch = _orchestrator(RunLimits(30, 3), model, ping)

        result = await orch.invoke(prompt="hi", agent_name="default")

        assert "done" in result
        assert ping.runs == 3

    @pytest.mark.asyncio
    async def test_requested_timeout_is_clamped_to_max(self):
        release = threading.Event()
        orch = AgentOrchestrator(MagicMock(), limits=RunLimits(0.05, 50))

        def factory():
            agent = MagicMock()
            agent.accepts_invoke_context = False
            agent.side_effect = lambda prompt: release.wait(30)
            return agent

        orch.register_agent_factory(name="default", factory=factory)
        try:
            # The message names the effective timeout, not the requested 600s.
            with pytest.raises(TimeoutError, match="within 0.05s"):
                await orch.invoke(prompt="slow", agent_name="default", timeout=600)
        finally:
            release.set()

    @pytest.mark.asyncio
    async def test_timeout_for_agent_without_cancel(self):
        """Invoke-only agents have no cancel(); a timeout must still be a TimeoutError."""

        release = threading.Event()

        class _SlowInvokeOnlyAgent:
            accepts_invoke_context = True

            def __call__(self, prompt, context=None, auth_token=None):
                release.wait(30)
                return "late"

        orch = AgentOrchestrator(MagicMock(), limits=RunLimits(0.05, 50))
        orch.register_agent_factory(name="default", factory=_SlowInvokeOnlyAgent)
        try:
            with pytest.raises(TimeoutError):
                await orch.invoke(prompt="slow", agent_name="default")
        finally:
            release.set()

    @pytest.mark.asyncio
    async def test_agent_timeout_error_keeps_its_own_message(self):
        orch = AgentOrchestrator(MagicMock(), limits=RunLimits(30, 50))

        def factory():
            agent = MagicMock()
            agent.accepts_invoke_context = False
            agent.side_effect = TimeoutError("upstream read timed out")
            return agent

        orch.register_agent_factory(name="default", factory=factory)
        with pytest.raises(TimeoutError, match="upstream read timed out"):
            await orch.invoke(prompt="hi", agent_name="default")

    @pytest.mark.asyncio
    async def test_invalid_timeout_rejected(self):
        model, ping = _ScriptedToolModel(tool_turns=0), _PingTool()
        orch = _orchestrator(RunLimits(), model, ping)
        with pytest.raises(ValueError):
            await orch.invoke(prompt="hi", agent_name="default", timeout=0)
        assert model.calls == 0


# ---------------------------------------------------------------------------
# AgentOrchestrator.run (POST /runs, AG-UI streaming)
# ---------------------------------------------------------------------------


class TestRunLimits:
    @pytest.mark.asyncio
    async def test_tool_call_limit_ends_stream_with_error_event(self):
        model, ping = _ScriptedToolModel(), _PingTool()
        orch = _orchestrator(RunLimits(30, 3), model, ping)

        events = await _collect(orch)

        types = [e.type for e in events]
        assert types[-1] == EventType.RUN_ERROR
        assert EventType.RUN_FINISHED not in types
        assert events[-1].code == TOOL_CALL_LIMIT_ERROR_CODE
        assert "limit of 3 tool calls" in events[-1].message
        assert ping.runs == 3
        assert model.calls == 4

    @pytest.mark.asyncio
    async def test_run_under_limit_finishes_normally(self):
        model, ping = _ScriptedToolModel(tool_turns=2), _PingTool()
        orch = _orchestrator(RunLimits(30, 3), model, ping)

        events = await _collect(orch)

        types = [e.type for e in events]
        assert types[-1] == EventType.RUN_FINISHED
        assert EventType.RUN_ERROR not in types
        assert ping.runs == 2

    @pytest.mark.asyncio
    async def test_run_timeout_ends_stream_with_error_event(self):
        # The model call would take 30s; the 0.5s run deadline must cut it.
        model, ping = _ScriptedToolModel(tool_turns=0, delay=30), _PingTool()
        orch = _orchestrator(RunLimits(0.5, 50), model, ping)

        start = time.monotonic()
        events = await _collect(orch)
        elapsed = time.monotonic() - start

        assert events[-1].type == EventType.RUN_ERROR
        assert events[-1].code == RUN_TIMEOUT_ERROR_CODE
        assert "0.5s" in events[-1].message
        assert EventType.RUN_FINISHED not in [e.type for e in events]
        assert elapsed < 10
        assert model.calls == 1
        assert ping.runs == 0

    @pytest.mark.asyncio
    async def test_external_cancel_is_not_reported_as_run_timeout(self):
        # /runs/{id}/cancel and client disconnects cancel the consuming task.
        model, ping = _ScriptedToolModel(tool_turns=0, delay=30), _PingTool()
        orch = _orchestrator(RunLimits(60, 50), model, ping)
        seen: list = []

        async def consume():
            async for event in orch.run(_run_input(), agent_name="default"):
                seen.append(event)

        task = asyncio.create_task(consume())
        while model.calls == 0:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert EventType.RUN_ERROR not in [e.type for e in seen]

    @pytest.mark.asyncio
    async def test_agent_timeout_before_deadline_is_not_reported_as_run_timeout(
        self,
    ):
        orch = AgentOrchestrator(MagicMock(), limits=RunLimits(30, 50))
        orch.register_agent_factory(name="default", factory=MagicMock)

        async def raising_run(_input):
            raise TimeoutError("inner")
            yield  # pragma: no cover

        with patch("server.agent_orchestrator.AGUIStrandsAgent") as mock_agui:
            mock_agui.return_value.run = raising_run
            mock_agui.return_value._agents_by_thread = {}
            with pytest.raises(TimeoutError, match="inner"):
                await _collect(orch)


# ---------------------------------------------------------------------------
# POST /runs route (route -> event processor -> orchestrator)
# ---------------------------------------------------------------------------


def _route_request() -> SimpleNamespace:
    config = ServerConfig(auth_enabled=False)
    return SimpleNamespace(
        headers={"accept": "text/event-stream"},
        state=SimpleNamespace(),
        client=SimpleNamespace(host="127.0.0.1"),
        app=SimpleNamespace(state=SimpleNamespace(config=config)),
        url=SimpleNamespace(path="/runs"),
    )


class TestRunsRouteLimits:
    @pytest.mark.asyncio
    async def test_tool_call_limit_reaches_sse_stream(self):
        model, ping = _ScriptedToolModel(), _PingTool()
        orch = _orchestrator(RunLimits(30, 2), model, ping)
        input_data = ValidatedRunAgentInput.model_validate(
            {
                "threadId": "thread-r",
                "runId": "run-r",
                "state": {},
                "messages": [{"id": "m1", "role": "user", "content": "hi"}],
            }
        )

        with patch.object(
            run_routes, "require_authenticated_if_auth_enabled", lambda r: None
        ):
            response = run_routes.create_run_route(
                orchestrator=orch,
                persistence=None,
                input_data=input_data,
                request=_route_request(),
            )
            body = "".join([chunk async for chunk in response.body_iterator])

        assert TOOL_CALL_LIMIT_ERROR_CODE in body
        assert '"type":"RUN_FINISHED"' not in body
        assert ping.runs == 2
