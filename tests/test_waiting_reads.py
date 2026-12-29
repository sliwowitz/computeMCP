# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""A read that waits is answered by the change itself, not by a timer.

The gateway loads real configuration files and serves real HTTP requests.
"""

from __future__ import annotations

import asyncio

import pytest
from aiohttp import ClientSession, web

from compute_mcp import waiting_reads
from test_client_revoke import REVIEWED, REVOKE, entry  # noqa: F401 - fixture
from test_target_enabled import (  # noqa: F401 - fixtures of the direct target
    ADMIN,
    TARGET,
    WORKER,
    api,
    gateway,
    post,
)

REQUESTS = "/v1/enroll-requests"
ASK = {"client_id": "ci", "targets": ["builder"]}


async def read(api, path, tag=None, headers=ADMIN, timeout=30):  # noqa: F811
    """Read *path*, and wait for news when *tag* names the last answer."""
    if tag is None:
        return await api.get(path, headers=headers)
    return await api.get(
        path, headers=headers | {"If-None-Match": tag},
        params={"wait": "1", "timeout": str(timeout)},
    )


async def held(api, path, headers=ADMIN):  # noqa: F811
    """Return a read that the gateway holds back, because nothing is new."""
    tag = (await read(api, path, headers=headers)).headers["ETag"]
    waiting = asyncio.create_task(read(api, path, tag, headers))
    await asyncio.sleep(0.1)
    assert not waiting.done()
    return waiting


async def pending(answer):
    return [row["client_id"] for row in (await answer.json())["pending"]]


async def test_an_access_request_answers_at_once(api):  # noqa: F811
    first, second = await held(api, REQUESTS), await held(api, REQUESTS)
    created = await post(api, "/v1/enroll", {}, ASK)
    async with asyncio.timeout(1):
        assert await pending(await first) == await pending(await second) == ["ci"]
    waiting = await held(api, REQUESTS)
    await post(api, f"{REQUESTS}/{created['request_id']}/deny", ADMIN)
    async with asyncio.timeout(1):
        assert await pending(await waiting) == []


async def test_nothing_new_is_a_short_answer_when_the_time_is_up(api):  # noqa: F811
    tag = (await read(api, REQUESTS)).headers["ETag"]
    answer = await read(api, REQUESTS, tag, timeout=0.1)
    assert answer.status == 304 and answer.headers["ETag"] == tag
    assert await answer.read() == b""


async def test_news_while_nobody_waits_is_not_lost(api):  # noqa: F811
    tag = (await read(api, REQUESTS)).headers["ETag"]
    await post(api, "/v1/enroll", {}, ASK)
    async with asyncio.timeout(1):
        assert await pending(await read(api, REQUESTS, tag)) == ["ci"]


async def test_other_news_does_not_end_the_wait(api):  # noqa: F811
    waiting = await held(api, REQUESTS)
    await post(api, f"{TARGET}/disable", ADMIN)
    await asyncio.sleep(0.1)
    assert not waiting.done()
    await post(api, "/v1/enroll", {}, ASK)
    async with asyncio.timeout(1):
        assert await pending(await waiting) == ["ci"]


@pytest.mark.parametrize(
    "field, value", [("state", "failed"), ("awaiting_factor", True)]
)
async def test_a_target_that_changes_answers_at_once(api, gateway, field, value):  # noqa: F811
    waiting = await held(api, "/v1/targets")
    setattr(gateway.runtimes["builder"], field, value)
    async with asyncio.timeout(1):
        assert (await (await waiting).json())["targets"][0][field] == value


async def test_a_revoked_client_stops_waiting(api):  # noqa: F811
    waiting = await held(api, "/v1/targets", WORKER)
    await post(api, REVOKE, ADMIN, REVIEWED)
    async with asyncio.timeout(1):
        assert (await waiting).status == 401


async def test_a_waiting_read_does_not_delay_the_end_of_the_gateway(api):  # noqa: F811
    waiting = await held(api, REQUESTS)
    async with asyncio.timeout(3):
        await api.server.close()
        assert (await waiting).status == 304


async def test_one_client_cannot_fill_the_gateway(api):  # noqa: F811
    limit = waiting_reads.MAX_READS
    waiting = [await held(api, "/v1/targets", WORKER) for _ in range(limit)]
    tag = (await read(api, "/v1/targets", headers=WORKER)).headers["ETag"]
    refused = await read(api, "/v1/targets", tag, WORKER)
    assert refused.status == 429 and "at the same time" in await refused.text()
    assert (await read(api, "/v1/targets", tag, WORKER, timeout=0)).status == 304
    others = await held(api, "/v1/targets")
    await post(api, f"{TARGET}/disable", ADMIN)
    async with asyncio.timeout(1):
        assert {(await one).status for one in [*waiting, others]} == {200}
    await held(api, "/v1/targets", WORKER)


async def test_a_client_that_has_gone_makes_room(gateway, monkeypatch):  # noqa: F811
    monkeypatch.setattr(waiting_reads, "CLIENT_CHECK_S", 0.05)
    # Unlike the test server, the real one does not cancel the handler.
    runner = web.AppRunner(gateway.create_app())
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        address = f"http://127.0.0.1:{runner.addresses[0][1]}"
        async with ClientSession(address) as client:
            waiting = await held(client, REQUESTS)
            assert gateway.waiting_reads._reads.total() == 1
            waiting.cancel()
            await asyncio.sleep(0.3)
            assert not gateway.waiting_reads._reads
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("timeout", ["-1", "61", "nan", "soon"])
async def test_a_wait_has_a_limit(api, timeout):  # noqa: F811
    answer = await read(api, REQUESTS, '"any"', timeout=timeout)
    assert answer.status == 400 and "between 0 and 60" in await answer.text()
