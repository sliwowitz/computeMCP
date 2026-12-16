# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Operator cutoffs must fence Slurm access without cancelling allocations."""

import asyncio

import pytest
from compute_mcp.config import append_client, append_token_hash, load_config
from compute_mcp.gateway import Gateway
from compute_mcp.revocation import token_fingerprint
from test_gateway_multijob import FakeProvisioner, _offline_route_opener, auth, make_client

ADMIN = auth("admin-token")
WORKER = auth("agent-token")
TARGET = "/v1/targets/build"


@pytest.fixture
async def cluster(tmp_path, monkeypatch):
    entry = tmp_path / "config.toml"
    entry.write_text("""
[clients.admin]
token = "admin-token"
targets = ["*"]
[targets.build]
ssh_targets = ["login"]
client_key = "/unused/key"
[targets.build.bundle]
source = "computemcp-container"
[targets.build.container]
runtime = "apptainer"
storage-root = "/scratch"
[targets.build.slurm.sbatch]
ntasks-per-node = 1
""")
    append_token_hash(tmp_path / "tokens.toml", "agent", "agent-token")
    append_client(entry, "agent", ("build",), job_limits={"build": 2})
    gw = Gateway(load_config(entry), state_root=tmp_path / "state", provisioner=FakeProvisioner())
    gw.route_opener = _offline_route_opener
    monkeypatch.setattr(gw, "_start_job_monitor", lambda: None)
    api = await make_client(gw)
    try:
        await gw.open_target("build")
        yield gw, api
    finally:
        await api.close()


async def test_disabled_target_leaves_jobs_intact_and_stops_polling(cluster):
    gw, api = cluster
    submitted = await api.post(f"{TARGET}/sbatch", headers=WORKER)
    assert submitted.status == 200, await submitted.text()
    job = await submitted.json()
    url = f"/v1/jobs/{job['job_id']}"
    assert (await api.post(f"{TARGET}/disable", headers=ADMIN)).status == 200
    before = gw.provisioner.query_calls
    assert gw._job_poll_interval() is None
    status = await api.get(f"{url}?wait=true", headers=WORKER)
    assert (await status.json())["state"] == job["state"]
    assert gw.provisioner.query_calls == before
    for action in ("open", "shared", "sbatch", "connect"):
        assert (await api.post(f"{TARGET}/{action}", headers=WORKER)).status == 403
    assert (await api.post(f"{url}/cancel", headers=ADMIN)).status == 403
    body = {"target": "build", "job_id": job["job_id"], "command": "true"}
    assert (await api.post("/v1/exec", headers=WORKER, json=body)).status == 403
    params = {"target": "build", "job_id": job["job_id"], "path": "file"}
    assert (await api.get("/v1/files/stat", headers=WORKER, params=params)).status == 403
    assert (await api.post(f"{TARGET}/enable", headers=ADMIN)).status == 200
    assert (await api.post(f"{TARGET}/open", headers=WORKER)).status == 200
    assert gw._job_poll_interval() is not None
    assert gw.provisioner.cancel_calls == 0
    assert gw.provisioner.submit_calls == gw.quota.counted("agent", "build") == 1


@pytest.mark.parametrize("cutoff", ["disable", "revoke"])
async def test_cutoff_while_waiting_for_quota_blocks_submission(cluster, monkeypatch, cutoff):
    gw, api = cluster
    waiting = asyncio.Event()
    reserve = gw.quota.reserve

    async def signal_wait(*args, **kwargs):
        waiting.set()
        return await reserve(*args, **kwargs)

    monkeypatch.setattr(gw.quota, "reserve", signal_wait)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        async with gw.quota._lock:
            submit = group.create_task(api.post(f"{TARGET}/sbatch", headers=WORKER))
            await waiting.wait()
            if cutoff == "disable":
                response = await api.post(f"{TARGET}/disable", headers=ADMIN)
            else:
                body = {"token_fingerprint": token_fingerprint(gw.config.clients["agent"])}
                response = await api.post("/v1/clients/agent/revoke", headers=ADMIN, json=body)
            assert response.status == 200, await response.text()
    assert submit.result().status == 403
    assert not list(gw.job_store.scan())
    assert gw.provisioner.submit_calls == gw.quota.counted("agent", "build") == 0


async def test_cutoff_blocks_replay_waiting_for_submit_lock(cluster, monkeypatch):
    gw, api = cluster
    body = {"request_id": "retry"}
    url = f"{TARGET}/sbatch"
    assert (await api.post(url, headers=WORKER, json=body)).status == 200
    waiting = asyncio.Event()
    submit = gw.jobs.submit

    async def signal_wait(*args, **kwargs):
        waiting.set()
        return await submit(*args, **kwargs)

    monkeypatch.setattr(gw.jobs, "submit", signal_wait)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        async with gw.jobs._submit_lock:
            replay = group.create_task(api.post(url, headers=WORKER, json=body))
            await waiting.wait()
            assert (await api.post(f"{TARGET}/disable", headers=ADMIN)).status == 200
    assert replay.result().status == 403
    assert gw.provisioner.submit_calls == 1
