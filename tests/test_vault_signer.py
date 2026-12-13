# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""The vault bridge derives sockets from gateway configuration, then execs Terok."""

from unittest.mock import Mock

import pytest
from compute_mcp.config import DEFAULT_CONFIG_DIR, DEFAULT_CONFIG_NAME
from compute_mcp.vault_signer import (
    DEFAULT_SOCKET_NAME,
    RUNTIME_DIRECTORY,
    SOCKET_SUFFIX,
    VAULT_SCOPE,
    main,
)

CLIENT_CONFIG = '[clients.test]\ntoken = "test-token"\ntargets = ["*"]\n'
DIRECT_TARGET = 'transport = "direct"\nhost_key_check = "off"\n'


@pytest.fixture
def exec_signer(monkeypatch):
    """Never launch services or touch the real host vault from a unit test."""
    execute = Mock()
    monkeypatch.setattr("compute_mcp.vault_signer.os.execvp", execute)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    return execute


def test_targets_include_graph_drives_one_signer(tmp_path, exec_signer):
    """Preserve target case and include unassigned targets without a catalog."""
    included = tmp_path / "systems.toml"
    included.write_text("[targets.GpuEU]\n" + DIRECT_TARGET)
    config = tmp_path / DEFAULT_CONFIG_NAME
    config.write_text(
        'include = ["systems.toml"]\n' + CLIENT_CONFIG + "[targets.builder]\n" + DIRECT_TARGET
    )
    directory = tmp_path / RUNTIME_DIRECTORY
    executable = str(tmp_path / "terok")

    main(["--config", str(config), "--socket-dir", str(directory), "--terok", executable])

    exec_signer.assert_called_once_with(
        executable,
        [
            executable,
            "ssh",
            "serve",
            "--fallback-scope",
            VAULT_SCOPE,
            "--listen",
            f"{VAULT_SCOPE}={directory / DEFAULT_SOCKET_NAME}",
            "--listen",
            f"{VAULT_SCOPE}.GpuEU={directory / ('GpuEU' + SOCKET_SUFFIX)}",
            "--listen",
            f"{VAULT_SCOPE}.builder={directory / ('builder' + SOCKET_SUFFIX)}",
        ],
    )
    assert not directory.exists()


def test_defaults_and_empty_target_set(tmp_path, monkeypatch, exec_signer):
    """A configured gateway with no targets still receives its default socket."""
    config_home = tmp_path / "config"
    config = config_home / DEFAULT_CONFIG_DIR / DEFAULT_CONFIG_NAME
    config.parent.mkdir(parents=True)
    config.write_text(CLIENT_CONFIG)
    runtime = tmp_path / "run"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))

    main([])

    directory = runtime / RUNTIME_DIRECTORY
    exec_signer.assert_called_once_with(
        "terok",
        [
            "terok",
            "ssh",
            "serve",
            "--fallback-scope",
            VAULT_SCOPE,
            "--listen",
            f"{VAULT_SCOPE}={directory / DEFAULT_SOCKET_NAME}",
        ],
    )


@pytest.mark.parametrize("target", ["default", "Gpu.EU", "x" * 64])
def test_target_scope_is_not_normalized_or_truncated(tmp_path, monkeypatch, exec_signer, target):
    """Use the loader's exact target name and keep the default socket distinct."""
    monkeypatch.setattr(
        "compute_mcp.vault_signer.load_config", lambda _: Mock(targets={target: None})
    )
    directory = tmp_path / RUNTIME_DIRECTORY

    main(["--socket-dir", str(directory)])

    command = exec_signer.call_args.args[1]
    assert command[-2:] == [
        "--listen",
        f"{VAULT_SCOPE}.{target}={directory / (target + SOCKET_SUFFIX)}",
    ]
    assert f"{VAULT_SCOPE}={directory / DEFAULT_SOCKET_NAME}" in command


@pytest.mark.parametrize("runtime", [None, "relative"])
def test_missing_or_relative_runtime_fails(tmp_path, monkeypatch, exec_signer, capsys, runtime):
    """Do not guess a shared temporary location for a secret-capable socket."""
    config = tmp_path / DEFAULT_CONFIG_NAME
    config.write_text(CLIENT_CONFIG)
    if runtime is not None:
        monkeypatch.setenv("XDG_RUNTIME_DIR", runtime)

    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config)])

    assert exc.value.code == 2
    assert "XDG_RUNTIME_DIR or supply --socket-dir" in capsys.readouterr().err
    exec_signer.assert_not_called()


@pytest.mark.parametrize(
    "contents",
    [
        None,
        "not valid TOML",
        CLIENT_CONFIG + '[targets.bad]\ntransport = "invalid"\n',
    ],
)
def test_bad_configuration_does_not_start_signer(tmp_path, exec_signer, capsys, contents):
    """Configuration errors retain the shared loader's diagnostics."""
    config = tmp_path / DEFAULT_CONFIG_NAME
    if contents is not None:
        config.write_text(contents)

    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config), "--socket-dir", str(tmp_path / RUNTIME_DIRECTORY)])

    assert exc.value.code == 2
    assert "computeMCP-vault-signer:" in capsys.readouterr().err
    exec_signer.assert_not_called()


def test_missing_terok_reports_error(tmp_path, exec_signer, capsys):
    """An absent executable produces a service diagnostic instead of a traceback."""
    config = tmp_path / DEFAULT_CONFIG_NAME
    config.write_text(CLIENT_CONFIG)
    exec_signer.side_effect = FileNotFoundError("terok executable missing")

    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config), "--socket-dir", str(tmp_path / RUNTIME_DIRECTORY)])

    assert exc.value.code == 2
    assert "terok executable missing" in capsys.readouterr().err
