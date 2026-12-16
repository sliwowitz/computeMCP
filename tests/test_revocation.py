# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Persistence checks use real enrollment files with synthetic credentials."""

from dataclasses import replace

import pytest
from compute_mcp import revocation
from compute_mcp.auth import hash_token
from compute_mcp.config import (
    ConfigError,
    append_client,
    append_token_hash,
    load_config,
    load_tokens,
)
from compute_mcp.revocation import can_revoke, revoke_client, token_fingerprint

NAME = "sample-agent"
DIGEST = hash_token("synthetic-secret")
FINGERPRINT = DIGEST[: len("sha256:") + 12]


@pytest.fixture
def files(tmp_path):
    """Use the same config and external token layout as the gateway."""
    entry, tokens = tmp_path / "config.toml", tmp_path / "tokens.toml"
    (tmp_path / "targets.toml").write_text('[targets.cpu]\nssh_targets = ["cpu"]\n')
    entry.write_text(
        '# retain me\ninclude = ["targets.toml"]\n[clients.operator]\ntargets = ["*"]\n'
    )
    tokens.write_text("# keep me\n[tokens]\n")
    append_token_hash(tokens, "operator", "synthetic-operator")
    append_token_hash(tokens, NAME, "synthetic-secret")
    append_client(entry, NAME, ("cpu",), "Sample")
    return entry, tokens


def test_revoke_preserves_other_clients_and_runtime_overrides(files):
    entry, tokens = files
    config = load_config(entry)
    config = replace(config, server=replace(config.server, listen="custom"))
    assert token_fingerprint(config.clients[NAME]) == FINGERPRINT
    assert can_revoke(config, config.clients[NAME])
    assert not can_revoke(config, config.clients["operator"])

    revoked = revoke_client(config, NAME, FINGERPRINT)
    assert revoked.server == config.server
    assert revoked.raw == load_config(entry).raw
    assert revoked.clients == load_config(entry).clients == {"operator": config.clients["operator"]}
    assert NAME in config.clients and NAME in config.raw["clients"]
    assert load_tokens(tokens) == {"operator": hash_token("synthetic-operator")}
    assert "# retain me" in entry.read_text()
    assert "# keep me" in tokens.read_text()
    assert tokens.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("change", ["wrong-id", "stale", "admin", "acl", "rotation", "other-token"])
def test_refuse_stale_or_protected_clients(files, change):
    entry, tokens = files
    config = load_config(entry)
    name = {"wrong-id": "unknown", "admin": "operator"}.get(change, NAME)
    fingerprint = FINGERPRINT
    if change == "stale":
        fingerprint = hash_token("stale")[: len(FINGERPRINT)]
    if change == "admin":
        fingerprint = token_fingerprint(config.clients[name])
    if change == "acl":
        entry.write_text(entry.read_text().replace('targets = ["cpu"]', 'targets = ["*"]'))
    if change in {"rotation", "other-token"}:
        append_token_hash(tokens, NAME if change == "rotation" else "operator", "replacement")
    before = entry.read_bytes(), tokens.read_bytes()
    with pytest.raises(ConfigError):
        revoke_client(config, name, fingerprint)
    assert (entry.read_bytes(), tokens.read_bytes()) == before


@pytest.mark.parametrize(
    "layout", ["inline", "included", "split", "plaintext", "reverse", "ambiguous"]
)
def test_refuse_unsupported_enrollment_layout(files, layout):
    entry, tokens = files
    if layout == "inline":
        entry.write_text(entry.read_text() + f'token_hash = "{DIGEST}"\n')
    if layout in {"included", "split"}:
        header = f"[clients.{NAME}]\n"
        separate = (
            entry.read_text().split(header)[1] if layout == "included" else 'label = "Sample"\n'
        )
        include = entry.parent / "targets.toml"
        include.write_text(include.read_text() + header + separate)
        entry.write_text(entry.read_text().replace(separate, ""))
    if layout == "plaintext":
        tokens.write_text(tokens.read_text().replace(DIGEST, "synthetic-secret"))
    if layout in {"reverse", "ambiguous"}:
        text = tokens.read_text()
        if layout == "reverse":
            text = text.replace(f'"{NAME}" = "{DIGEST}"\n', "")
        tokens.write_text(text + f'"{DIGEST}" = "{NAME}"\n')
    config = load_config(entry)
    before = entry.read_bytes(), tokens.read_bytes()
    with pytest.raises(ConfigError):
        revoke_client(config, NAME, FINGERPRINT)
    assert (entry.read_bytes(), tokens.read_bytes()) == before


@pytest.mark.parametrize("failure", ["acl", "hash", "concurrent-rotation"])
def test_acl_is_the_commit_point(files, monkeypatch, caplog, failure):
    entry, tokens = files
    config = load_config(entry)
    write = revocation._atomic_write

    def interrupt(path, text, mode):
        if failure == "acl" or (failure == "hash" and path == tokens):
            raise OSError("test failure")
        write(path, text, mode)
        if failure == "concurrent-rotation" and path == entry:
            append_token_hash(tokens, NAME, "rotated")

    monkeypatch.setattr(revocation, "_atomic_write", interrupt)
    if failure == "acl":
        with pytest.raises(ConfigError):
            revoke_client(config, NAME, FINGERPRINT)
        assert load_config(entry) == config
        return
    revoked = revoke_client(config, NAME, FINGERPRINT)
    assert NAME not in revoked.clients
    assert load_config(entry) == revoked
    assert load_tokens(tokens)[NAME] == (DIGEST if failure == "hash" else hash_token("rotated"))
    assert "inactive token hash not removed" in caplog.text
