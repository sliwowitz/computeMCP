# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Keep the shipped user service compatible with host SSH configuration."""

from configparser import ConfigParser
from pathlib import Path

UNIT_PATH = Path(__file__).resolve().parents[1] / "systemd/compute-mcp-gateway.service"
SIGNER_UNIT_PATH = UNIT_PATH.with_name("compute-mcp-vault-signer.service")
VAULT_DROPIN_PATH = UNIT_PATH.with_name(UNIT_PATH.name + ".d") / "vault.conf"


def test_user_service_preserves_ssh_config_ownership() -> None:
    """PrivateTmp's implied user namespace breaks OpenSSH ownership checks."""
    unit = ConfigParser(interpolation=None)
    unit.optionxform = str
    unit.read_string(UNIT_PATH.read_text())
    service = unit["Service"]

    assert not service.getboolean("PrivateTmp")
    assert service.getboolean("NoNewPrivileges")


def test_vault_signer_is_one_private_ready_service() -> None:
    """All namespace sockets share the gateway lifecycle and Terok's panic group."""
    from compute_mcp.vault_signer import RUNTIME_DIRECTORY

    unit = ConfigParser(interpolation=None)
    unit.optionxform = str
    unit.read_string(SIGNER_UNIT_PATH.read_text())
    assert unit["Unit"]["PartOf"] == UNIT_PATH.name
    assert unit["Unit"].getboolean("StopWhenUnneeded")
    service = unit["Service"]
    assert service["Type"] == "notify"
    assert service["Slice"] == "terok-vault.slice"
    assert service["RuntimeDirectory"] == RUNTIME_DIRECTORY
    assert service["RuntimeDirectoryMode"] == "0700"
    assert service["UMask"] == "0077"
    assert service["TimeoutStopSec"] == "5s"
    assert service.getboolean("NoNewPrivileges")
    assert service["ExecStart"] == (
        "%h/.local/bin/computeMCP-vault-signer --terok %h/.local/bin/terok "
        f"--socket-dir %t/{RUNTIME_DIRECTORY}"
    )


def test_gateway_waits_for_signer_readiness_when_opted_in() -> None:
    """The optional drop-in starts one signer, never a service per target."""
    unit = ConfigParser(interpolation=None)
    unit.optionxform = str
    unit.read_string(VAULT_DROPIN_PATH.read_text())
    assert unit["Unit"]["Requires"] == SIGNER_UNIT_PATH.name
    assert unit["Unit"]["After"] == SIGNER_UNIT_PATH.name
    assert unit["Service"]["TimeoutStopSec"] == "5s"
