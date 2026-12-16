# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.

"""Per-request OBO token injection for httpx clients.

Provides concurrency-safe token propagation that works across async contexts
AND background threads (as used by the Strands MCP client).

The Strands SDK's MCPClient executes tool calls on a background thread via
``asyncio.run_coroutine_threadsafe()``.  Python's ``ContextVar`` does NOT
propagate across threads, so a pure-ContextVar approach would lose the token.

Instead we use a **thread-safe dict** keyed by ``OboAuth`` instance identity.
Each agent's httpx client gets its own ``OboAuth`` instance at creation time.
Before each run, the orchestrator calls ``auth_instance.set_token(jwt)`` which
stores the token in a ``threading.Lock``-protected dict.  When httpx fires a
request — even on the MCP background thread — ``OboAuth.async_auth_flow()``
reads from the same dict.

Concurrent users are safe because each request's ``set_token()`` call is
atomic and the agent run is sequential per-agent (the orchestrator awaits the
full event stream before starting the next run for the same agent).

Usage::

    # At agent creation time:
    auth = OboAuth()
    http_client = httpx.AsyncClient(auth=auth)

    # Before each agent run (in the request handler):
    auth.set_token("eyJhbG...")

    # Every outgoing httpx request — including those on the MCP background
    # thread — automatically gets the correct token.
"""

from __future__ import annotations

import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from utils.logging_helpers import get_logger, log_debug_event

logger = get_logger(__name__)

# Token visible to ``OboAuth()`` constructed while ``initial_obo_token`` is
# active.  Agent factories start the MCP client and discover tools at creation
# time, so the token must exist before the orchestrator can call
# ``set_token()``.  The constructor reads it synchronously on the calling
# thread and stores it in the lock-protected field, so the MCP background
# thread (which does not inherit ContextVars) still sees it.
_initial_token: ContextVar[str | None] = ContextVar("obo_initial_token", default=None)


@contextmanager
def initial_obo_token(token: str | None) -> Iterator[None]:
    """Scope *token* as the initial token of any ``OboAuth`` created inside."""
    reset_token = _initial_token.set(token)
    try:
        yield
    finally:
        _initial_token.reset(reset_token)


class OboAuth(httpx.Auth):
    """httpx Auth that injects an OBO token into every outgoing request.

    Thread-safe: the token is stored behind a lock so it can be read from
    the MCP client's background thread and written from the main async
    context.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token: str | None = _initial_token.get()

    def set_token(self, token: str | None) -> None:
        """Set the OBO token.  Called by the orchestrator before each run."""
        with self._lock:
            self._token = token
        log_debug_event(
            logger,
            f"OBO token set (present={token is not None})",
            "obo_auth.token_set",
        )

    def get_token(self) -> str | None:
        """Get the current OBO token (thread-safe)."""
        with self._lock:
            return self._token

    def sync_auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response, None]:
        token = self.get_token()
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        yield request

    async def async_auth_flow(self, request: httpx.Request):  # type: ignore[override]
        token = self.get_token()
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        yield request
