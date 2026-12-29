# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Reads that wait for news, so that a client need not ask again and again.

A client sends the ``ETag`` of its last answer as ``If-None-Match``, together
with ``?wait=1&timeout=SECONDS``.  It gets a new answer as soon as that would
differ, or 304 when the time is up.

Every answer is the whole current state, never a list of events.  So a client
that was away loses nothing, and neither does one whose gateway restarted.  A
change that nobody announced is found when the time is up.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator

from aiohttp import web

DEFAULT_WAIT_S = 30.0
MAX_WAIT_S = 60.0
MAX_READS = 8  # that wait at the same time, for each token
CLIENT_CHECK_S = 5.0

Read = Callable[[web.Request], Awaitable[web.Response]]


class WaitingReads:
    """Wake the waiting reads of one gateway when something has changed."""

    def __init__(self) -> None:
        self._news = asyncio.Event()
        self._ended = False
        self._reads: Counter[str] = Counter()

    def announce(self) -> None:
        """Say that an answer may have changed.  Call it from the event loop."""
        self._news.set()
        self._news = asyncio.Event()

    async def end(self, _app: web.Application) -> None:
        """Answer every waiting read, because a stopping server waits for them."""
        self._ended = True
        self.announce()

    def allow(self, read: Read) -> Read:
        """Let *read* wait.

        It runs again after each announcement, perhaps for a client that has
        just gone.  So it must not change anything, and it has to check the
        token itself.
        """

        async def waiting(request: web.Request) -> web.Response:
            seconds = _seconds(request)
            deadline = asyncio.get_running_loop().time() + seconds
            known = {tag.value for tag in request.if_none_match or ()}
            news = self._news  # Taken before the read: news during it counts.
            answer = await read(request)
            tag = hashlib.sha256(answer.body).hexdigest()
            if tag in known and seconds:
                with self._place(request):
                    while tag in known and await self._wait(news, request, deadline):
                        news = self._news
                        answer = await read(request)
                        tag = hashlib.sha256(answer.body).hexdigest()
            if tag in known:
                answer = web.Response(status=304)
            answer.etag = tag
            return answer

        return waiting

    @contextlib.contextmanager
    def _place(self, request: web.Request) -> Iterator[None]:
        """Count one waiting read of a client, or refuse it."""
        token = request.headers.get("Authorization", "")
        if self._reads[token] >= MAX_READS:
            raise web.HTTPTooManyRequests(
                text=f"only {MAX_READS} reads of one client can wait at the same time"
            )
        self._reads[token] += 1
        try:
            yield
        finally:
            self._reads[token] -= 1
            if not self._reads[token]:
                del self._reads[token]

    async def _wait(
        self, news: asyncio.Event, request: web.Request, deadline: float
    ) -> bool:
        """Return whether *news* came while the client was waiting."""
        clock = asyncio.get_running_loop().time
        while not news.is_set():
            left = deadline - clock()
            if left <= 0 or request.transport is None:
                return False
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(news.wait(), min(left, CLIENT_CHECK_S))
        return not self._ended and request.transport is not None


def _seconds(request: web.Request) -> float:
    """Return how long the client wants to wait.  The parameters are those of a job."""
    if request.query.get("wait", "").lower() not in ("1", "true", "yes"):
        return 0.0
    try:
        seconds = float(request.query.get("timeout", DEFAULT_WAIT_S))
    except ValueError:
        seconds = -1.0
    if not 0 <= seconds <= MAX_WAIT_S:
        raise web.HTTPBadRequest(
            text=f"'timeout' must be between 0 and {MAX_WAIT_S:g} seconds"
        )
    return seconds
