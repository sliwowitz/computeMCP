# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Run one Terok vault signer for every configured computeMCP target.

This launcher reads only gateway configuration, then replaces itself with
Terok's generic SSH-agent service. Vault access and scope fallback stay in
Terok; the gateway continues consuming ordinary SSH-agent sockets.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import ConfigError, default_config_path, load_config

VAULT_SCOPE = "@computeMCP"
RUNTIME_DIRECTORY = "computeMCP-vault"
DEFAULT_SOCKET_NAME = ".default.sock"
SOCKET_SUFFIX = ".sock"


def main(argv: list[str] | None = None) -> None:
    """Replace this launcher with the configured multi-socket vault signer."""
    parser = argparse.ArgumentParser(
        prog="computeMCP-vault-signer",
        description="Serve Terok vault SSH keys for all configured targets.",
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--socket-dir", type=Path, help="override the private runtime directory")
    parser.add_argument("--terok", default="terok", help="Terok executable (default: terok)")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        directory = (args.socket_dir or _default_socket_directory()).expanduser().resolve()
        command = [
            args.terok,
            "ssh",
            "serve",
            "--fallback-scope",
            VAULT_SCOPE,
            "--listen",
            f"{VAULT_SCOPE}={directory / DEFAULT_SOCKET_NAME}",
        ]
        for target in sorted(config.targets):
            command.extend(
                [
                    "--listen",
                    f"{VAULT_SCOPE}.{target}={directory / (target + SOCKET_SUFFIX)}",
                ]
            )
        os.execvp(args.terok, command)
    except (ConfigError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


def _default_socket_directory() -> Path:
    """Require a user runtime directory unless the caller chose one explicitly."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime or not Path(runtime).is_absolute():
        raise ConfigError("set an absolute XDG_RUNTIME_DIR or supply --socket-dir")
    return Path(runtime) / RUNTIME_DIRECTORY
