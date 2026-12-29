# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Show access requests as desktop notifications with Allow and Deny.

The notifications need the optional ``notifications`` extra.  This module works
without it, so that the command can say what is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
from pathlib import Path

from .config import ConfigError, default_config_path, load_config
from .control import _resolve_gateway, _resolve_token


def main(argv: list[str] | None = None) -> None:
    """Show the open requests of one gateway, or follow it with ``--poll``."""
    parser = argparse.ArgumentParser(
        prog="computeMCP-notifications",
        description="Show the access requests of a gateway as desktop notifications "
        "with Allow and Deny, and end when none is open.",
    )
    parser.add_argument(
        "--config", default=str(default_config_path()),
        help="config.toml of the gateway (default: the gateway's default)",
    )
    parser.add_argument("--gateway", help="gateway base URL (default from config/env)")
    parser.add_argument(
        "--operator-token-file", type=Path,
        help="file with the token of an admin client "
        "(default: the token that computeMCP-gatewayctl uses)",
    )
    parser.add_argument(
        "--poll", type=float, metavar="SECONDS",
        help="keep running, and ask the gateway again after SECONDS",
    )
    args = parser.parse_args(argv)
    if args.poll is not None and not args.poll >= 1:
        parser.error("--poll needs at least 1 second")
    try:
        from .desktop_approvals import run
    except ModuleNotFoundError as exc:
        if exc.name != "terok_clearance":
            raise
        parser.exit(2, f"{parser.prog}: install computeMCP with the 'notifications' "
                       "extra, on Python 3.12 or later\n")
    try:
        gateway = (
            args.gateway.rstrip("/")
            if args.gateway
            else _resolve_gateway(load_config(args.config), None)
        )
        token = (
            args.operator_token_file.read_text().strip()
            if args.operator_token_file
            else _resolve_token(args.config, None, "admin", None)
        )
    except (ConfigError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run(gateway, token, args.poll))


if __name__ == "__main__":
    main()
