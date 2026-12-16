# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Operator access controls use the reviewed identity and expose the gateway's JSON."""

import json

import pytest
from compute_mcp.control import build_parser
from test_control import _run_control

FINGERPRINT = "sha256:0123456789ab"


@pytest.mark.parametrize("action,enabled", [("enable", True), ("disable", False)])
async def test_switch_only_changes_access(monkeypatch, capsys, action, enabled):
    status = {"name": "build", "enabled": enabled, "state": "disconnected"}
    argv = [f"target-{action}", "--", "build"]
    calls, _ = await _run_control(monkeypatch, ["--json", "--timeout", "8", *argv], status)
    assert calls == [("POST", f"/v1/targets/build/{action}", None)]
    assert json.loads(capsys.readouterr().out) == status

    await _run_control(monkeypatch, argv, status)
    assert capsys.readouterr().out.strip() == f"build -> {action}d"


async def test_status_distinguishes_disabled_from_disconnected(monkeypatch, capsys):
    targets = [
        {"name": "long-development-build", "enabled": False, "state": "disconnected"},
        {"name": "test", "state": "disconnected"},
    ]
    await _run_control(monkeypatch, ["status"], {"targets": targets})
    header, disabled, enabled = capsys.readouterr().out.splitlines()
    assert header.split()[-1] == "ACCESS"
    assert disabled.split()[:2] == ["long-development-build", "disconnected"]
    assert disabled.split()[-1] == "disabled"
    assert enabled.split()[-1] == "enabled"


async def test_revoke_submits_reviewed_fingerprint_without_refetching(monkeypatch, capsys):
    response = {"client": "worker", "revoked": True, "closed": 2}
    argv = ["client-revoke", "--fingerprint", FINGERPRINT, "--", "worker"]
    calls, _ = await _run_control(monkeypatch, ["--json", *argv], response)
    assert calls == [("POST", "/v1/clients/worker/revoke", {"token_fingerprint": FINGERPRINT})]
    assert json.loads(capsys.readouterr().out) == response

    await _run_control(monkeypatch, argv, response)
    assert capsys.readouterr().out.strip() == "revoked worker; closed 2 session(s)"


def test_revoke_requires_fingerprint():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["client-revoke", "worker"])
    assert exc.value.code == 2
