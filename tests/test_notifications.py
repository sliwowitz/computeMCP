# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""The notifications command finds the gateway itself, and says what is missing."""

import sys
from types import SimpleNamespace

import pytest

from compute_mcp.notifications import main

CONFIG = """config-version = 2

[server]
listen = "0.0.0.0"
port = 2299

[clients.admin]
token = "admin-token"
admin = true
access = {}
"""


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPUTEMCP_GATEWAY", raising=False)
    monkeypatch.delenv("COMPUTEMCP_TOKEN", raising=False)
    path = tmp_path / "config.toml"
    path.write_text(CONFIG)
    path.with_name("operator.token").write_text("operator-token\n")
    return path


@pytest.fixture
def followed(monkeypatch):
    calls = []

    async def run(gateway, token, poll):
        calls.append((gateway, token, poll))

    module = SimpleNamespace(run=run)
    monkeypatch.setitem(sys.modules, "compute_mcp.desktop_approvals", module)
    return calls


def test_address_and_token_come_from_the_gateway_configuration(config, followed):
    main(["--config", str(config)])
    assert followed == [("http://127.0.0.1:2299", "operator-token", None)]


def test_a_desktop_without_the_configuration_names_both(tmp_path, followed):
    token = tmp_path / "token"
    token.write_text("remote-token\n")
    main(["--config", str(tmp_path / "none.toml"), "--gateway",
          "https://gateway.example.org/", "--operator-token-file", str(token),
          "--poll", "30"])
    assert followed == [("https://gateway.example.org", "remote-token", 30.0)]


@pytest.mark.parametrize("seconds", ["0", "-5", "nan", "soon"])
def test_a_poll_interval_is_no_busy_loop(config, followed, seconds):
    with pytest.raises(SystemExit) as exited:
        main(["--config", str(config), "--poll", seconds])
    assert exited.value.code == 2 and not followed


def test_an_unusable_configuration_is_reported(tmp_path, followed, capsys):
    with pytest.raises(SystemExit) as exited:
        main(["--config", str(tmp_path / "none.toml")])
    assert exited.value.code == 2 and not followed
    assert "computeMCP-notifications: " in capsys.readouterr().err


def test_without_the_extra_the_command_says_how_to_get_it(config, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "compute_mcp.desktop_approvals", raising=False)
    monkeypatch.setitem(sys.modules, "terok_clearance", None)
    with pytest.raises(SystemExit) as exited:
        main(["--config", str(config)])
    assert exited.value.code == 2
    assert "'notifications' extra" in capsys.readouterr().err
