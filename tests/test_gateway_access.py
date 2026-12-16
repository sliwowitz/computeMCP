# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Exercise admin policy changes through the real HTTP gateway."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ServerDisconnectedError, web
from compute_mcp.auth import Client
from compute_mcp.config import append_client, append_token_hash, load_config
from compute_mcp.gateway import Gateway
from test_gateway import auth, make_client

OPERATOR = auth("local-operator")
WORKER = auth("worker-token")
TARGET = "/v1/targets/cpu"
REVOKE = "/v1/clients/worker/revoke"


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """Keep normal route and session lifecycles, replacing only SSH I/O."""
    entry = tmp_path / "config.toml"
    entry.write_text("""
[server]
allow_enrollment = true
[clients.operator]
token = "local-operator"
targets = ["*"]
[clients.other]
token = "other-admin"
targets = ["*"]
[targets.cpu]
transport = "direct"
auto_connect = true
""")
    append_token_hash(tmp_path / "tokens.toml", "worker", "worker-token")
    append_client(entry, "worker", ("cpu",))
    gw = Gateway(load_config(entry))
    monkeypatch.setattr("compute_mcp.tunnel.probe", AsyncMock(return_value=True))
    monkeypatch.setattr(gw.backend, "connection", AsyncMock(return_value=object()))

    async def open_pty(*args):
        return Mock(stdout=asyncio.StreamReader(), wait_closed=AsyncMock(), exit_status=None)

    monkeypatch.setattr(gw.backend, "create_session", open_pty)
    return gw


@pytest.fixture
async def api(gateway):
    client = await make_client(gateway)
    try:
        yield client
    finally:
        await client.close()


async def _clients(api):
    response = await api.get("/v1/clients", headers=OPERATOR)
    assert response.status == 200
    return {row["name"]: row for row in (await response.json())["clients"]}


async def _open_session(api, headers):
    response = await api.post("/v1/sessions", headers=headers, json={"target": "cpu"})
    assert response.status == 200, await response.text()
    return (await response.json())["session_id"]


async def _reload_setting(api, tmp_path, setting):
    entry = tmp_path / "config.toml"
    entry.write_text(entry.read_text().replace("[targets.cpu]", f"[targets.cpu]\n{setting}"))
    response = await api.post("/v1/reload", headers=OPERATOR)
    assert response.status == 200, await response.text()
    return (await response.json())["report"]


async def test_disable_persists_closes_sessions_and_blocks_dials(api, gateway, monkeypatch):
    sid = await _open_session(api, WORKER)
    response = await api.post(f"{TARGET}/disable", headers=OPERATOR)
    assert response.status == 200, await response.text()
    state = await response.json()
    assert state["enabled"] is False and state["state"] == "disconnected"
    assert (await api.get(f"/v1/sessions/{sid}", headers=WORKER)).status == 404
    saved = load_config(gateway.config.config_path)
    assert not saved.targets["cpu"].enabled and saved.targets["cpu"].auto_connect
    listing = await api.get("/v1/targets", headers=WORKER)
    assert (await listing.json())["targets"][0]["enabled"] is False

    restarted = Gateway(saved)
    automatic = AsyncMock()
    monkeypatch.setattr(restarted, "_safe_connect", automatic)
    await restarted.start()
    try:
        await asyncio.sleep(0)
        automatic.assert_not_called()
    finally:
        await restarted.stop()

    gateway.backend.connection.reset_mock()
    for path, body in (
        (f"{TARGET}/connect", None),
        (f"{TARGET}/refresh", None),
        (f"{TARGET}/stop", None),
        ("/v1/files/mkdir?target=cpu", {"path": "example"}),
        ("/v1/exec", {"target": "cpu", "command": "true"}),
        ("/v1/sessions", {"target": "cpu"}),
    ):
        response = await api.post(path, headers=WORKER, json=body)
        assert response.status == 403, (path, await response.text())
    gateway.backend.connection.assert_not_called()

    response = await api.post(f"{TARGET}/enable", headers=OPERATOR)
    assert response.status == 200
    state = await response.json()
    assert state["enabled"] is True and state["state"] == "disconnected"
    assert load_config(gateway.config.config_path).targets["cpu"].enabled
    assert (await api.post(f"{TARGET}/connect", headers=WORKER)).status == 200
    await _open_session(api, WORKER)


async def test_manual_disable_on_reload_disconnects_running_target(api, tmp_path):
    sid = await _open_session(api, WORKER)
    report = await _reload_setting(api, tmp_path, "enabled = false")
    assert report["changed"] == ["cpu"]
    state = await (await api.get(TARGET, headers=WORKER)).json()
    assert state["enabled"] is False and state["state"] == "disconnected"
    assert (await api.get(f"/v1/sessions/{sid}", headers=WORKER)).status == 404
    assert (await api.post(f"{TARGET}/connect", headers=WORKER)).status == 403


async def test_disable_interrupts_dedicated_exec_and_closes_connection(
    api, tmp_path, gateway, monkeypatch
):
    await _reload_setting(api, tmp_path, 'connect_mode = "dedicated"')
    assert (await api.post(f"{TARGET}/connect", headers=WORKER)).status == 200
    running = asyncio.Event()

    async def blocked_command(*args, **kwargs):
        running.set()
        await asyncio.Future()

    async def disable_when_running():
        await running.wait()
        assert (await api.post(f"{TARGET}/disable", headers=OPERATOR)).status == 200

    connection = object()
    monkeypatch.setattr(gateway.backend, "open_connection", AsyncMock(return_value=connection))
    monkeypatch.setattr(gateway.backend, "run", blocked_command)
    monkeypatch.setattr(gateway.backend, "close_connection", AsyncMock())
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        group.create_task(disable_when_running())
        with pytest.raises(ServerDisconnectedError):
            await api.post("/v1/exec", headers=WORKER, json={"target": "cpu", "command": "true"})
    gateway.backend.close_connection.assert_awaited_once_with(connection)


async def test_revoke_rejects_old_token_and_closes_only_its_sessions(api, gateway):
    await _open_session(api, WORKER)
    other = await _open_session(api, OPERATOR)
    clients = await _clients(api)
    assert clients["worker"]["can_revoke"] is True
    assert clients["operator"]["can_revoke"] is False
    body = {"token_fingerprint": clients["worker"]["token_fingerprint"]}
    response = await api.post(REVOKE, headers=OPERATOR, json=body)
    assert response.status == 200, await response.text()
    assert await response.json() == {"client": "worker", "revoked": True, "closed": 1}
    assert (await api.get("/v1/targets", headers=WORKER)).status == 401
    survivor = await api.get(f"/v1/sessions/{other}", headers=OPERATOR)
    assert survivor.status == 200 and not (await survivor.json())["closed"]
    assert "worker" not in await _clients(api)
    assert "worker" not in load_config(gateway.config.config_path).clients


@pytest.mark.parametrize("revoke", [False, True], ids=["disable", "revoke"])
async def test_session_open_in_flight_cannot_outlive_access(api, gateway, monkeypatch, revoke):
    opening, resume = asyncio.Event(), asyncio.Event()
    open_pty = gateway.backend.create_session

    async def delayed_pty(*args):
        opening.set()
        await resume.wait()
        return await open_pty(*args)

    monkeypatch.setattr(gateway.backend, "create_session", delayed_pty)
    worker = (await _clients(api))["worker"]
    path = REVOKE if revoke else f"{TARGET}/disable"
    body = {"token_fingerprint": worker["token_fingerprint"]} if revoke else {}
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        pending = group.create_task(
            api.post("/v1/sessions", headers=WORKER, json={"target": "cpu"})
        )
        await opening.wait()
        change = await api.post(path, headers=OPERATOR, json=body)
        assert change.status == 200, await change.text()
        resume.set()
    assert pending.result().status in (401, 403)
    assert not gateway.sessions.list("worker")


async def test_revoking_before_pickup_discards_approved_enrollment(api):
    request = {"client_id": "waiting", "targets": ["cpu"]}
    created = await (await api.post("/v1/enroll", json=request)).json()
    rid = created["request_id"]
    approved = await api.post(
        f"/v1/enroll-requests/{rid}/approve", headers=OPERATOR, json={"job_limits": {"cpu": 2}}
    )
    assert approved.status == 200
    client = (await _clients(api))["waiting"]
    assert client["job_limits"] == {"cpu": 2} and client["can_revoke"]
    response = await api.post(
        "/v1/clients/waiting/revoke",
        headers=OPERATOR,
        json={"token_fingerprint": client["token_fingerprint"]},
    )
    assert response.status == 200, await response.text()
    poll = await api.get(f"/v1/enroll/{rid}", headers={"X-Enroll-Secret": created["poll_secret"]})
    assert poll.status == 404
    assert (await api.post("/v1/enroll", json=request)).status == 200


async def test_remote_admin_can_switch_targets_and_revoke_without_operator_file(api, monkeypatch):
    headers = auth("other-admin")
    monkeypatch.setattr(web.Request, "remote", "192.0.2.1")
    for action, enabled in (("disable", False), ("enable", True)):
        response = await api.post(f"{TARGET}/{action}", headers=headers)
        assert response.status == 200, await response.text()
        assert (await response.json())["enabled"] is enabled
    worker = (await _clients(api))["worker"]
    body = {"token_fingerprint": worker["token_fingerprint"]}
    assert (await api.post(REVOKE, headers=headers, json=body)).status == 200
    assert "worker" not in await _clients(api)


@pytest.mark.parametrize(
    "headers,status", [({}, 401), (auth("invalid"), 401), (WORKER, 403), (OPERATOR, 403)]
)
async def test_policy_requires_admin(api, gateway, headers, status, monkeypatch):
    worker = (await _clients(api))["worker"]
    if headers == OPERATOR:
        # Simulate a wildcard token without the admin role.
        monkeypatch.setattr(Client, "is_admin", property(lambda client: False))
    for path in (f"{TARGET}/disable", f"{TARGET}/enable", REVOKE):
        response = await api.post(
            path, headers=headers, json={"token_fingerprint": worker["token_fingerprint"]}
        )
        assert response.status == status, (path, await response.text())
    assert gateway.config == load_config(gateway.config.config_path)
    assert gateway.config.targets["cpu"].enabled and "worker" in gateway.config.clients


@pytest.mark.parametrize("path", [f"{TARGET}/disable", REVOKE])
async def test_policy_rechecks_admin_after_reload(api, gateway, tmp_path, monkeypatch, path):
    worker = (await _clients(api))["worker"]
    body = {"token_fingerprint": worker["token_fingerprint"]}
    entry = tmp_path / "config.toml"
    entry.write_text(entry.read_text().replace('targets = ["*"]', 'targets = ["cpu"]', 1))
    owner, method = (
        (gateway, "_request_json") if path == REVOKE else (gateway._lock("cpu"), "acquire")
    )
    resume = getattr(owner, method)

    async def reload_before_resuming(*args):
        await gateway.reload()
        return await resume(*args)

    monkeypatch.setattr(owner, method, reload_before_resuming)
    response = await api.post(path, headers=OPERATOR, json=body)
    assert response.status == 403, await response.text()
    assert gateway.config == load_config(entry)
    assert gateway.config.targets["cpu"].enabled and "worker" in gateway.config.clients


async def test_revoke_refuses_unbound_stale_or_admin_credentials(api):
    clients = await _clients(api)
    for name in ("operator", "other"):
        response = await api.post(
            f"/v1/clients/{name}/revoke",
            headers=OPERATOR,
            json={"token_fingerprint": clients[name]["token_fingerprint"]},
        )
        assert response.status == 400
    for body in ({}, {"token_fingerprint": clients["operator"]["token_fingerprint"]}):
        assert (await api.post(REVOKE, headers=OPERATOR, json=body)).status == 400
    assert clients == await _clients(api)


@pytest.mark.parametrize("action", ["connect", "refresh", "stop"])
async def test_queued_lifecycle_action_rechecks_revoked_grant(api, gateway, action, monkeypatch):
    worker = (await _clients(api))["worker"]
    queued = asyncio.Event()
    lock = gateway._lock("cpu")

    def instrument(name):
        queued.set()
        return lock

    monkeypatch.setattr(gateway, "_lock", instrument)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        async with lock:
            pending = group.create_task(api.post(f"{TARGET}/{action}", headers=WORKER))
            await queued.wait()
            body = {"token_fingerprint": worker["token_fingerprint"]}
            assert (await api.post(REVOKE, headers=OPERATOR, json=body)).status == 200
    assert pending.result().status == 403


async def test_disable_keeps_closing_sessions_during_concurrent_revoke(api, gateway, monkeypatch):
    await _open_session(api, OPERATOR)
    await _open_session(api, WORKER)
    await _open_session(api, OPERATOR)
    worker = (await _clients(api))["worker"]
    close = gateway.sessions.close
    first = True

    async def close_and_revoke(*args, **kwargs):
        nonlocal first
        await close(*args, **kwargs)
        if first:
            first = False
            body = {"token_fingerprint": worker["token_fingerprint"]}
            assert (await api.post(REVOKE, headers=OPERATOR, json=body)).status == 200

    monkeypatch.setattr(gateway.sessions, "close", close_and_revoke)
    assert (await api.post(f"{TARGET}/disable", headers=OPERATOR)).status == 200
    assert gateway.sessions.count_for_target("cpu") == 0
