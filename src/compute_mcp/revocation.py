# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Revoke a gateway enrollment without reloading unrelated live settings."""

import logging
import re
import tomllib
from dataclasses import replace
from pathlib import Path

import tomlkit
from tomlkit.exceptions import TOMLKitError

from .config import (
    ClientConfig,
    ConfigError,
    GatewayConfig,
    _atomic_write,
    _load_toml_files,
    parse_config,
)

log = logging.getLogger(__name__)


def token_fingerprint(client: ClientConfig) -> str:
    """Public credential identifier shown to the operator, not an authenticator."""
    digest = client.token_sha256.split(":", 1)[-1]
    return "sha256:" + digest[:12]


def can_revoke(config: GatewayConfig, client: ClientConfig) -> bool:
    """Check eligibility in memory; file layout is verified only on submission."""
    acl = config.raw.get("clients", {}).get(client.client_id, {})
    return bool(
        config.config_path
        and config.token_file
        and not client.allow_all
        and len(config.clients) > 1
        and {"targets"} <= acl.keys() <= {"targets", "label", "job_limits"}
        and re.fullmatch(r"sha256:[0-9a-f]{64}", client.token_sha256)
    )


def revoke_client(config: GatewayConfig, name: str, fingerprint: str) -> GatewayConfig:
    """Remove an entry-file ACL first: an orphan hash grants no access on reload."""
    client = config.clients.get(name)
    if not client or not can_revoke(config, client):
        raise ConfigError("not a revocable enrollment")
    if fingerprint != token_fingerprint(client):
        raise ConfigError("client credential changed; refresh the client list")

    try:
        entry = Path(config.config_path).resolve()
        tokens = Path(config.token_file).resolve()
        original, hashes = entry.read_bytes(), tokens.read_bytes()
        raw, includes, _ = _load_toml_files(entry)
        if raw != config.raw or tuple(map(str, includes)) != config.include_paths:
            raise ConfigError("configuration changed; reload and retry")
        if tokens == entry or tokens in includes:
            raise ConfigError("revocation requires a separate token file")
        acl = raw["clients"].pop(name)
        updated = _without_entry(original, "clients", name, acl)
        cleaned = _without_entry(hashes, "tokens", name, client.token_sha256)

        # Validate before committing, without activating a changed token or
        # replacing runtime overrides (e.g. --listen) with their disk values.
        validated = parse_config(raw, config.config_path, config.token_file, config.include_paths)
        remaining = config.clients.copy()
        del remaining[name]
        if (
            validated.clients != remaining
            or tokens.read_bytes() != hashes
            or entry.read_bytes() != original
        ):
            raise ConfigError("configuration changed; reload and retry")
        revoked = replace(config, raw=raw, clients=remaining)
        _atomic_write(entry, updated, mode=entry.stat().st_mode & 0o777)
    except ConfigError:
        raise
    except (OSError, ValueError, TOMLKitError) as exc:
        raise ConfigError("cannot safely update enrollment files") from exc

    # Never roll back a committed revocation or overwrite a concurrent rotation.
    try:
        if tokens.read_bytes() != hashes:
            raise OSError("token file changed")
        _atomic_write(tokens, cleaned, mode=0o600)
    except OSError:
        log.warning("Client %r revoked; inactive token hash not removed", name)
    return revoked


def _without_entry(original: bytes, table: str, name: str, expected: object) -> str:
    """Reject split ACLs, nonstandard token sources and unrelated changes."""
    parsed = tomllib.loads(original.decode())
    entries = parsed.get(table, {})
    if (
        not isinstance(entries, dict)
        or entries.get(name) != expected
        or (
            table == "tokens"
            and any(k.startswith("sha256:") and v == name for k, v in entries.items())
        )
    ):
        raise ConfigError("not a standard enrollment or credential changed")
    del entries[name]
    document = tomlkit.parse(original.decode())
    del document[table][name]
    updated = document.as_string()
    if tomllib.loads(updated) != parsed:
        raise ConfigError("cannot safely remove enrollment")
    return updated
