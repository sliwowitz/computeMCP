# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Persist a target switch in the declaring TOML without changing client grants."""

from dataclasses import replace

import pytest
from compute_mcp.config import ConfigError, load_config, set_target_enabled

CLIENT = '[clients.worker]\ntoken = "test-token"\ntargets = ["test"]\n'
ROUTE = '[targets.test]\nssh_targets = ["login"] # keep this\nauto_connect = true\n'


@pytest.mark.parametrize("value", ['"false"', '""', "0", "1", "[]"])
def test_enabled_requires_a_boolean(tmp_path, value):
    root = tmp_path / "config.toml"
    root.write_text(CLIENT + ROUTE + f"enabled = {value}\n")
    with pytest.raises(ConfigError, match="enabled must be a boolean"):
        load_config(root)


@pytest.mark.parametrize("included", [False, True])
def test_switch_persists_without_reloading_other_settings(tmp_path, included):
    root = tmp_path / "config.toml"
    source = tmp_path / "route.toml" if included else root
    if included:
        root.write_text(f'include = ["{source.name}"]\n' + CLIENT)
    source.write_text(("" if included else CLIENT) + ROUTE + "[targets.test.node]\ncpus = 4\n")
    source.chmod(0o640)
    original = root.read_bytes()
    config = load_config(root)
    config = replace(config, server=replace(config.server, allow_enrollment=True))
    assert config.targets["test"].enabled
    assert set_target_enabled(config, "test", True) is config
    assert "enabled" not in source.read_text()

    disabled = set_target_enabled(config, "test", False)
    saved = load_config(root)
    assert disabled.raw == saved.raw
    assert disabled.targets == saved.targets
    assert disabled.targets["test"].enabled is False
    assert disabled.targets["test"].auto_connect
    assert disabled.server is config.server
    assert disabled.clients is config.clients
    assert saved.clients == config.clients
    assert config.targets["test"].enabled
    assert "enabled" not in config.raw["targets"]["test"]
    assert source.stat().st_mode & 0o777 == 0o640
    assert "# keep this" in source.read_text()
    assert set_target_enabled(disabled, "test", False) is disabled
    enabled = set_target_enabled(disabled, "test", True)
    assert enabled.targets["test"].enabled
    assert enabled.raw == load_config(root).raw
    if included:
        assert root.read_bytes() == original


def test_split_switch_changes_only_its_declaring_file(tmp_path):
    root, route = tmp_path / "config.toml", tmp_path / "route.toml"
    root.write_text('include = ["route.toml"]\n' + CLIENT + '[targets.test]\nuser = "worker"\n')
    route.write_text(ROUTE)
    original = root.read_bytes()
    set_target_enabled(load_config(root), "test", False)
    assert root.read_bytes() == original
    assert "enabled = false" in route.read_text()

    route.write_text(ROUTE)
    root.write_text(original.decode() + "enabled = false # operator\n")
    set_target_enabled(load_config(root), "test", True)
    assert route.read_text() == ROUTE
    assert "enabled = true # operator" in root.read_text()


def test_implicit_direct_route_uses_its_only_source(tmp_path):
    root = tmp_path / "config.toml"
    root.write_text(CLIENT + '[targets.test]\nuser = "worker"\n')
    set_target_enabled(load_config(root), "test", False)
    assert not load_config(root).targets["test"].enabled


def test_switch_addresses_each_environment_independently(tmp_path):
    root = tmp_path / "config.toml"
    child = tmp_path / "environment.toml"
    root.write_text(
        'include = ["environment.toml"]\n' + CLIENT + ROUTE
        + 'client_key = "test-key"\n[targets.test.bundle]\nsource = "computemcp-container"\n'
        + '[targets.test.container]\nruntime = "docker"\n'
        + 'storage-root = "/srv/compute"\nimage = "ubuntu:24.04"\n'
        + '[targets.test.environments.other]\n'
    )
    child.write_text('[targets.test.environments."gpu.dev"]\n')
    config = set_target_enabled(load_config(root), "test", False)
    assert config.targets == load_config(root).targets
    assert config.targets["test.gpu.dev"].enabled
    original = root.read_bytes()
    config = set_target_enabled(config, "test.gpu.dev", False)
    assert config.targets == load_config(root).targets
    assert root.read_bytes() == original
    assert "enabled = false" in child.read_text()
    config = set_target_enabled(config, "test", True)
    assert config.targets == load_config(root).targets
    assert not config.targets["test.gpu.dev"].enabled
    assert config.targets["test.other"].enabled


def test_refuse_ambiguous_split(tmp_path):
    root, other = tmp_path / "config.toml", tmp_path / "other.toml"
    root.write_text('include = ["other.toml"]\n' + CLIENT + '[targets.test]\nuser = "worker"\n')
    other.write_text("[targets.test]\nauto_connect = false\n")
    before = root.read_bytes(), other.read_bytes()
    with pytest.raises(ConfigError, match="ambiguous"):
        set_target_enabled(load_config(root), "test", False)
    assert before == (root.read_bytes(), other.read_bytes())


def test_stale_snapshot_cannot_change_policy(tmp_path):
    root = tmp_path / "config.toml"
    root.write_text(CLIENT + ROUTE)
    config = load_config(root)
    root.write_text(CLIENT + ROUTE.replace("login", "other"))
    changed = root.read_bytes()
    with pytest.raises(ConfigError, match="configuration changed"):
        set_target_enabled(config, "test", False)
    assert root.read_bytes() == changed
