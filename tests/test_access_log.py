# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""The access log leaves out what programs read again and again, and nothing else."""

import logging
from dataclasses import replace

import pytest
from aiohttp import ClientSession, web

from compute_mcp.gateway import _access_log
from test_target_enabled import ADMIN, BUILDER, CLIENTS, gateway  # noqa: F401


@pytest.fixture
async def served(gateway, caplog):  # noqa: F811
    """Return a function that sends one request, and returns its status and log lines."""
    caplog.set_level(logging.INFO, "aiohttp.access")
    runner = web.AppRunner(gateway.create_app(), access_log_class=_access_log(gateway))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    async with ClientSession(f"http://127.0.0.1:{port}") as session:

        async def send(method, path, headers=ADMIN, **body):
            caplog.clear()
            async with session.request(method, path, headers=headers, **body) as reply:
                answer = await reply.json(content_type=None) if reply.ok else None
                return reply.status, answer, [r.getMessage() for r in caplog.records]

        yield send
    await runner.cleanup()


@pytest.fixture
def entry(tmp_path):
    path, tokens = tmp_path / "config.toml", tmp_path / "tokens.toml"
    server = "[server]\nallow_enrollment = true\n"
    path.write_text(f"config-version = 2\n{server}{CLIENTS}{BUILDER}")
    tokens.write_text("[tokens]\n")
    tokens.chmod(0o600)
    return path


ROUTINE = ["/v1/health", "/v1/targets", "/v1/targets?detail=minimal", "/v1/enroll-requests"]


@pytest.mark.parametrize("path", ROUTINE)
async def test_routine_reads_are_logged_on_request(served, gateway, path):  # noqa: F811
    status, _, lines = await served("GET", path)
    assert status == 200 and not lines
    server = replace(gateway.config.server, log_routine_reads=True)
    gateway.config = replace(gateway.config, server=server)
    status, _, (line,) = await served("GET", path)
    assert status == 200 and f'"GET {path} ' in line


@pytest.mark.parametrize("path", ["/v1/targets", "/v1/enroll-requests"])
async def test_a_refused_read_is_logged(served, path):
    status, _, (line,) = await served("GET", path, {"Authorization": "Bearer wrong"})
    assert status == 401 and " 401 " in line


async def test_a_failed_read_is_logged(served, gateway, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gateway, "list_targets", None)
    status, _, lines = await served("GET", "/v1/targets")
    assert status == 500 and " 500 " in lines[-1]


async def test_a_handshake_is_logged_when_it_gets_its_token(served):
    wanted = {"client_id": "ci", "targets": ["builder"]}
    _, request, (line,) = await served("POST", "/v1/enroll", json=wanted)
    assert '"POST /v1/enroll ' in line
    path, secret = f"/v1/enroll/{request['request_id']}", request["poll_secret"]
    poll = {"X-Enroll-Secret": secret}
    assert await served("GET", path, poll) == (200, {"status": "pending"}, [])
    approve = f"/v1/enroll-requests/{request['request_id']}/approve"
    _, _, lines = await served("POST", approve, json={"access": {"builder": {}}})
    assert len(lines) == 1
    _, answer, lines = await served("GET", path, poll)
    assert answer["status"] == "approved" and len(lines) == 1
