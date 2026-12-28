# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.

"""Agent Orchestrator — routes requests to AG-UI Strands agent wrappers.

A fresh ``ag_ui_strands.StrandsAgent`` is created per request to isolate
credentials across concurrent tenants; its MCP client is stopped once the run
finishes.  Authentication is handled by :class:`~utils.obo_context.OboAuth`
instances stored on each agent's httpx client — the orchestrator calls
``set_token()`` before each run to inject fresh credentials.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from ag_ui.core import EventType, RunAgentInput
from ag_ui_strands import StrandsAgent as AGUIStrandsAgent
from ag_ui_strands.config import StrandsAgentConfig
from strands import Agent as StrandsAgentCore
from strands.hooks import HookRegistry

from agents.context_management import apply_context_management
from orchestrator.router import PageContextRouter
from server.run_limits import (
    RUN_TIMEOUT_ERROR_CODE,
    TOOL_CALL_LIMIT_ERROR_CODE,
    RunLimits,
    ToolCallLimiter,
    ToolCallLimitExceededError,
    resolve_run_timeout,
    run_timeout_message,
    tool_call_limit_message,
)
from server.utils import create_error_event
from utils.logging_helpers import (
    get_logger,
    log_debug_event,
    log_info_event,
    log_warning_event,
)

logger = get_logger(__name__)

# A factory callable that returns a pre-configured Strands Agent.
# Headers are no longer passed to the factory — OboAuth handles auth.
AgentFactory = Callable[[], StrandsAgentCore]


class _ContextManagedThreadAgents(dict):
    """Per-thread agent cache that re-applies context management on insert.

    ``ag_ui_strands`` (0.1.1) rebuilds each per-thread ``Agent`` with ``conversation_manager``,
    ``hooks``, and ``plugins`` dropped; intercepting the wrapper's insert re-applies the
    summarizing manager and the ``ContextOffloader`` plugin, fresh per thread (see
    ``agents.context_management``, #138).
    """

    def __setitem__(self, thread_id: str, agent: StrandsAgentCore) -> None:
        apply_context_management(agent)
        super().__setitem__(thread_id, agent)


def _extract_app_id_from_context(context: list) -> str | None:
    """Extract appId from the AG-UI context array.

    OpenSearch Dashboards sends page context as a Context entry with a JSON
    value containing ``appId`` (e.g. "discover", "explore", "home").
    This function finds the first entry whose value contains an appId.

    Args:
        context: List of AG-UI Context objects (description + value).

    Returns:
        The appId string, or None if not found.
    """
    for ctx in context:
        try:
            value = ctx.value if isinstance(ctx.value, dict) else json.loads(ctx.value)
            if isinstance(value, dict) and "appId" in value:
                app_id = value["appId"]
                log_debug_event(
                    logger,
                    f"Extracted appId='{app_id}' from AG-UI context",
                    "orchestrator.context_app_id",
                    app_id=app_id,
                )
                return app_id
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    return None


def _extract_page_context(input_data: RunAgentInput) -> str | None:
    """Extract page_context from RunAgentInput.

    Strategy:
      1. Check forwardedProps.page_context (direct override, useful for curl testing)
      2. Check AG-UI context array for page context with appId (sent by Dashboard)

    Args:
        input_data: AG-UI RunAgentInput.

    Returns:
        page_context string or None.
    """
    page_context = None
    if hasattr(input_data, "forwarded_props") and input_data.forwarded_props:
        page_context = input_data.forwarded_props.get("page_context")

    if not page_context and hasattr(input_data, "context") and input_data.context:
        page_context = _extract_app_id_from_context(input_data.context)

    return page_context


def _extract_bearer_token(headers: dict[str, str] | None) -> str | None:
    """Extract the Bearer token from an Authorization header dict.

    Args:
        headers: HTTP headers dict (may contain "authorization" key).

    Returns:
        The raw JWT token string, or None.
    """
    if not headers:
        return None
    auth = headers.get("authorization") or headers.get("Authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:]
    return auth  # non-Bearer value — pass through as-is


class AgentOrchestrator:
    """Routes AG-UI requests to the appropriate ``ag_ui_strands.StrandsAgent``.

    Instead of holding pre-created agents, the orchestrator stores *factory*
    functions.  Each factory returns a ``StrandsAgentCore`` with an httpx
    client configured with :class:`~utils.obo_context.OboAuth`.

    Before each ``run()`` the orchestrator calls ``OboAuth.set_token()`` on
    the agent's auth instance.  The token is stored behind a
    ``threading.Lock``, so it is visible to the MCP client's background
    thread where httpx requests are actually executed.

    Every run, streaming or not, is bound by the operator's
    :class:`~server.run_limits.RunLimits` (run time and tool calls).
    """

    def __init__(
        self, router: PageContextRouter, limits: RunLimits | None = None
    ) -> None:
        self._agent_factories: dict[str, dict[str, Any]] = {}
        self._router = router
        self._limits = limits if limits is not None else RunLimits()

    def register_agent_factory(
        self,
        name: str,
        factory: AgentFactory,
        description: str = "",
        config: StrandsAgentConfig | None = None,
    ) -> None:
        """Register an agent factory for on-demand agent creation.

        Args:
            name: Unique agent name (must match registry name).
            factory: Callable that returns a pre-configured Strands Agent.
            description: Human-readable description.
            config: Optional tool-behavior configuration.
        """
        self._agent_factories[name] = {
            "factory": factory,
            "description": description,
            "config": config,
        }
        log_info_event(
            logger,
            f"Registered agent factory '{name}' in orchestrator",
            "orchestrator.agent_factory_registered",
            agent_name=name,
        )

    async def run(
        self,
        input_data: RunAgentInput,
        agent_name: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> AsyncIterator[Any]:
        """Yield AG-UI events for *input_data*.

        If *agent_name* is ``None`` the orchestrator extracts ``page_context``
        from *input_data* and uses :class:`PageContextRouter` to resolve the
        target agent.

        Before yielding events the OBO token from *headers* is set on the
        agent's :class:`~utils.obo_context.OboAuth` instance via
        ``set_token()``.  The token is stored behind a ``threading.Lock`` so
        it is accessible from the MCP client's background thread where httpx
        requests are executed.

        Args:
            input_data: AG-UI ``RunAgentInput``.
            agent_name: Explicit agent name (skips routing).
            headers: Optional HTTP headers forwarded from the Dashboards
                request (e.g. ``Authorization: Bearer <obo-token>``).

        Yields:
            AG-UI protocol events.
        """
        if agent_name is None:
            page_context = _extract_page_context(input_data)
            registration = self._router.route(page_context)
            agent_name = registration.name
            log_debug_event(
                logger,
                f"Routed page_context='{page_context}' -> agent='{agent_name}'",
                "orchestrator.routed",
                page_context=page_context,
                agent_name=agent_name,
            )

        factory_info = self._agent_factories.get(agent_name)
        if factory_info is None:
            raise RuntimeError(
                f"No agent factory registered with name '{agent_name}'. "
                f"Available: {list(self._agent_factories)}"
            )

        # Per-request agent creation ensures credential isolation across concurrent tenants
        strands_agent = factory_info["factory"]()
        # ag_ui_strands drops the template agent's hooks when it builds the
        # per-thread agent, so the limiter goes through its ``hooks`` argument.
        limiter = ToolCallLimiter(self._limits.max_tool_calls_per_run)
        agui_agent = AGUIStrandsAgent(
            agent=strands_agent,
            name=agent_name,
            description=factory_info["description"],
            config=factory_info["config"],
            hooks=[limiter],
        )
        # AGUIStrandsAgent rebuilds each per-thread Agent with conversation_manager/hooks
        # dropped, so re-apply context management as those per-thread agents are inserted (#138).
        agui_agent._agents_by_thread = _ContextManagedThreadAgents(
            agui_agent._agents_by_thread
        )

        token = _extract_bearer_token(headers)
        obo_auth = getattr(strands_agent, "_obo_auth", None)
        if obo_auth is not None:
            obo_auth.set_token(token)

        timeout = self._limits.max_run_timeout_seconds
        deadline = asyncio.get_running_loop().time() + timeout
        events = agui_agent.run(input_data)
        try:
            while True:
                try:
                    async with asyncio.timeout_at(deadline) as run_deadline:
                        event = await anext(events)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    # A TimeoutError raised by the agent itself is not ours to
                    # translate; only the run deadline is a RUN_TIMEOUT.
                    if not run_deadline.expired():
                        raise
                    log_warning_event(
                        logger,
                        f"Run for agent '{agent_name}' stopped after {timeout}s",
                        "orchestrator.run_timeout",
                        agent_name=agent_name,
                        timeout=timeout,
                    )
                    yield create_error_event(
                        message=run_timeout_message(timeout),
                        code=RUN_TIMEOUT_ERROR_CODE,
                    )
                    break
                if limiter.exceeded and event.type == EventType.RUN_FINISHED:
                    # The limiter stopped the event loop, so ag_ui_strands ends
                    # the run normally; report it as the error it is.
                    log_warning_event(
                        logger,
                        f"Run for agent '{agent_name}' stopped at "
                        f"{limiter.max_calls} tool calls",
                        "orchestrator.tool_call_limit_exceeded",
                        agent_name=agent_name,
                        max_tool_calls=limiter.max_calls,
                        requested_tool_calls=limiter.calls,
                    )
                    yield create_error_event(
                        message=tool_call_limit_message(limiter.max_calls),
                        code=TOOL_CALL_LIMIT_ERROR_CODE,
                    )
                    continue
                yield event
        finally:
            try:
                await events.aclose()
            finally:
                mcp_client = getattr(strands_agent, "_mcp_client", None)
                if mcp_client is not None:
                    try:
                        mcp_client.stop()
                    except Exception:
                        pass

    async def invoke(
        self,
        prompt: str | list[dict],
        agent_name: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        context: dict[str, Any] | None = None,
    ) -> str:
        """Invoke an agent synchronously and return the final response.

        Unlike :meth:`run` which streams AG-UI events, this calls the Strands
        Agent directly and returns the complete text response.

        Args:
            prompt: String query or message list for the Strands Agent.
            agent_name: Explicit agent name. If ``None``, uses the default agent.
            headers: Optional HTTP headers forwarded from the request.
            timeout: Maximum seconds to wait for the agent to complete. ``None``
                uses ``max_run_timeout_seconds``; a larger value is lowered to it.
            context: Optional structured input forwarded verbatim to agents that
                declare ``accepts_invoke_context`` (e.g. DSL generation, which
                reads ``index_name`` from it). Ordinary Strands agents ignore it.

        Returns:
            The agent's final response as a string.

        Raises:
            RuntimeError: If no agent factory is registered with the given name.
            TimeoutError: If the agent does not complete within the timeout.
            ToolCallLimitExceededError: If the run asked for more than
                ``max_tool_calls_per_run`` tool calls.
            ValueError: If ``timeout`` is not a positive number.
        """
        requested_timeout = timeout
        timeout = resolve_run_timeout(timeout, self._limits.max_run_timeout_seconds)

        if agent_name is None:
            agent_name = self._router.route(None).name

        factory_info = self._agent_factories.get(agent_name)
        if factory_info is None:
            raise RuntimeError(
                f"No agent factory registered with name '{agent_name}'. "
                f"Available: {list(self._agent_factories)}"
            )

        agent = factory_info["factory"]()

        # Only Strands agents have a hook registry; other invoke-only agents
        # (e.g. agentic_search) make a fixed number of model calls.
        limiter = ToolCallLimiter(self._limits.max_tool_calls_per_run)
        hooks = getattr(agent, "hooks", None)
        if isinstance(hooks, HookRegistry):
            hooks.add_hook(limiter)

        token = _extract_bearer_token(headers)
        obo_auth = getattr(agent, "_obo_auth", None)
        if obo_auth is not None:
            obo_auth.set_token(token)

        log_info_event(
            logger,
            f"Invoking agent '{agent_name}' (non-streaming, timeout={timeout}s)",
            "orchestrator.invoke",
            agent_name=agent_name,
            timeout=timeout,
            requested_timeout=requested_timeout,
        )

        # Context-aware agents (e.g. DSL generation) opt in to receive the
        # structured `context` and the forwarded bearer token. Ordinary Strands
        # agents take only the prompt, so `context` never reaches them.
        if getattr(agent, "accepts_invoke_context", False):
            call = lambda: agent(prompt, context=context or {}, auth_token=token)  # noqa: E731
        else:
            call = lambda: agent(prompt)  # noqa: E731

        try:
            async with asyncio.timeout(timeout) as invoke_deadline:
                result = await asyncio.to_thread(call)
            if limiter.exceeded:
                log_warning_event(
                    logger,
                    f"Invoke of agent '{agent_name}' stopped at "
                    f"{limiter.max_calls} tool calls",
                    "orchestrator.tool_call_limit_exceeded",
                    agent_name=agent_name,
                    max_tool_calls=limiter.max_calls,
                    requested_tool_calls=limiter.calls,
                )
                raise ToolCallLimitExceededError(limiter.max_calls)
            # Only a missing result is empty; falsey-but-valid values (0, False)
            # are still stringified.
            return str(result) if result is not None else ""
        except TimeoutError:
            # A TimeoutError raised by the agent itself keeps its own message.
            if not invoke_deadline.expired():
                raise
            # Invoke-only agents (e.g. agentic_search) have no cancel(); without
            # this check the timeout surfaced as a 500 AttributeError.
            cancel = getattr(agent, "cancel", None)
            if callable(cancel):
                cancel()
            raise TimeoutError(
                f"Agent '{agent_name}' did not complete within {timeout}s."
            )
        finally:
            mcp_client = getattr(agent, "_mcp_client", None)
            if mcp_client is not None:
                try:
                    mcp_client.stop()
                except Exception:
                    pass
