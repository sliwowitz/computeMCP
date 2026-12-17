# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Podman configuration and shared lifecycle, using stub CLIs only."""

import os
import shlex
import subprocess

import pytest
from compute_mcp.allocation import compute_plan
from compute_mcp.config import ConfigError, parse_config
from compute_mcp.gateway import build_provision_env
from compute_mcp.setup import collect_target, render_target_block
from test_config import base_raw
from test_provision_shell import (
    CONTAINER,
    PROVISION,
    stubs as stubs,
)
from test_runtime_safety import TARGET, _run, runtime_env as runtime_env
from test_setup import _wizard, _write_and_load

LOOPBACK = "127.0.0.1"
NVIDIA_DEVICE = "nvidia.com/gpu=all"
PODMAN_IMAGE = "docker.io/library/ubuntu:24.04"
CONTAINER_NAME = f"computemcp-{TARGET}"


def test_podman_config():
    """Podman is accepted without changing the runtime contract."""
    target = parse_config(base_raw(container={"runtime": "podman"})).targets["hal"]
    assert target.container.runtime == "podman"


@pytest.mark.parametrize("runtime_env", ["podman"], indirect=True)
def test_podman_environment_limits_override_allocation(runtime_env, tmp_path):
    """Container settings win over allocation values, including explicit zero."""
    raw = base_raw(
        client_key="key",
        bundle={"source": "computemcp-container"},
        container={"runtime": "podman", "storage-root": str(tmp_path), "cpus": 8},
        environments={"build": {
            "cpus": 0, "memory": "4G", "oom-score-adj": 500, "memory-swap": "4g", "shm-size": "1g",
        }},
    )
    target = parse_config(raw).targets["hal.build"]
    fields = build_provision_env(target, compute_plan(target), (), ())
    for key in ("CONTAINER_CPUS", "CONTAINER_MEMORY_MIB", "OOM_SCORE_ADJ", "MEMORY_SWAP", "SHM_SIZE"):
        runtime_env[f"COMPUTEMCP_{key}"] = fields[f"COMPUTEMCP_{key}"]
    runtime_env.update(COMPUTEMCP_CPUS_PER_NODE="2", COMPUTEMCP_MEMORY_PER_NODE_MIB="1024")
    _run(CONTAINER, "build", runtime_env)
    trace = (tmp_path / "runtime.log").read_text().splitlines()
    create = next(line for line in trace if line.startswith("podman create "))
    assert "--cpus" not in create
    assert "--memory 4096m" in create
    assert "--memory-swap 4g" in create
    assert "--shm-size 1g" in create
    assert "--oom-score-adj 500" in create


@pytest.mark.parametrize("runtime_env", ["podman"], indirect=True)
@pytest.mark.parametrize("score", [-1000, 0, 1000])
def test_podman_oom_score_at_creation(runtime_env, tmp_path, score):
    """Pass the configured adjustment, including zero, to Podman create."""
    raw = base_raw(container={"runtime": "podman", "oom-score-adj": score})
    target = parse_config(raw).targets["hal"]
    env = build_provision_env(target, compute_plan(target), (), ())
    runtime_env["COMPUTEMCP_OOM_SCORE_ADJ"] = env["COMPUTEMCP_OOM_SCORE_ADJ"]
    _run(CONTAINER, "build", runtime_env)
    trace = (tmp_path / "runtime.log").read_text().splitlines()
    (create,) = [
        shlex.split(line) for line in trace if line.startswith("podman create ")
    ]
    assert create[create.index("--oom-score-adj") + 1] == str(score)


@pytest.mark.parametrize(
    "runtime, score",
    [
        ("podman", -1001),
        ("podman", 1001),
        ("podman", True),
        ("podman", "500"),
        ("docker", 500),
        ("apptainer", 500),
    ],
)
def test_invalid_oom_score(runtime, score):
    """Only Podman accepts an integer adjustment in the native range."""
    with pytest.raises(ConfigError, match="oom-score-adj"):
        parse_config(base_raw(container={"runtime": runtime, "oom-score-adj": score}))


@pytest.mark.parametrize("runtime_env", ["docker", "podman"], indirect=True)
def test_container_shm_size_at_creation(runtime_env, tmp_path):
    """Pass the configured /dev/shm size to Docker/Podman create."""
    runtime = runtime_env["COMPUTEMCP_CONTAINER_RUNTIME"]
    raw = base_raw(container={"runtime": runtime, "shm-size": "4g"})
    target = parse_config(raw).targets["hal"]
    env = build_provision_env(target, compute_plan(target), (), ())
    assert env["COMPUTEMCP_SHM_SIZE"] == "4g"
    runtime_env["COMPUTEMCP_SHM_SIZE"] = env["COMPUTEMCP_SHM_SIZE"]
    _run(CONTAINER, "build", runtime_env)
    trace = (tmp_path / "runtime.log").read_text().splitlines()
    (create,) = [
        shlex.split(line) for line in trace if line.startswith(f"{runtime} create ")
    ]
    assert create[create.index("--shm-size") + 1] == "4g"


@pytest.mark.parametrize(
    "runtime, shm",
    [
        ("apptainer", "4g"),
        ("podman", "  "),
        ("docker", ""),
        ("podman", 4096),
    ],
)
def test_invalid_shm_size(runtime, shm):
    """Docker/Podman only, and a non-empty string."""
    with pytest.raises(ConfigError, match="shm.size"):
        parse_config(base_raw(container={"runtime": runtime, "shm-size": shm}))


@pytest.mark.parametrize("runtime_env", ["docker", "podman"], indirect=True)
@pytest.mark.parametrize("swap", ["1024m", "2g", "-1", "0"])
def test_container_memory_swap_at_creation(runtime_env, tmp_path, swap):
    """Pass native total-memory limits unchanged, including equality for no swap."""
    runtime = runtime_env["COMPUTEMCP_CONTAINER_RUNTIME"]
    target = parse_config(
        base_raw(
            container={"runtime": runtime, "memory-swap": swap},
            node={"memory": "1G"},
        )
    ).targets["hal"]
    env = build_provision_env(target, compute_plan(target), (), ())
    assert target.container.memory_swap == swap
    assert env["COMPUTEMCP_MEMORY_SWAP"] == swap
    for key in ("COMPUTEMCP_MEMORY_SWAP", "COMPUTEMCP_MEMORY_PER_NODE_MIB"):
        runtime_env[key] = env[key]
    _run(CONTAINER, "build", runtime_env)
    trace = (tmp_path / "runtime.log").read_text().splitlines()
    (create,) = [
        shlex.split(line) for line in trace if line.startswith(f"{runtime} create ")
    ]
    assert create[create.index("--memory") + 1] == "1024m"
    assert create[create.index("--memory-swap") + 1] == swap


@pytest.mark.parametrize(
    "runtime, swap",
    [
        ("apptainer", "1g"),
        ("podman", "  "),
        ("docker", ""),
        ("podman", 0),
        ("docker", -1),
        ("podman", False),
        ("docker", 1.5),
    ],
)
def test_invalid_memory_swap(runtime, swap):
    """Only Docker/Podman accept a non-empty native-limit string."""
    with pytest.raises(ConfigError, match="memory.swap"):
        parse_config(base_raw(container={"runtime": runtime, "memory-swap": swap}))


def test_finite_swap_requires_limited_memory():
    with pytest.raises(ConfigError, match="finite memory"):
        parse_config(base_raw(container={"runtime": "podman", "memory": "0", "memory-swap": "4g"}))


@pytest.mark.parametrize("runtime", ["docker", "podman", "apptainer"])
def test_memory_swap_omitted_from_provision_env_by_default(runtime):
    """Unconfigured targets do not override the runtime's swap policy."""
    target = parse_config(base_raw(container={"runtime": runtime})).targets["hal"]
    assert target.container.memory_swap is None
    assert "COMPUTEMCP_MEMORY_SWAP" not in build_provision_env(
        target, compute_plan(target), (), ()
    )


def test_podman_wizard_round_trip(tmp_path):
    """The wizard accepts Podman and supplies a non-interactive image reference."""
    key = tmp_path / "key"
    answers = collect_target(
        _wizard(
            [
                TARGET,
                "tunnel",
                TARGET,
                "agent",
                str(key),
                "",
                "y",
                "y",
                "podman",
                str(tmp_path / "storage"),
                "",
                "nvidia",
                "y",
                str(tmp_path / "bundle"),
                "",
            ]
        ),
        set(),
    )
    config, _ = _write_and_load(tmp_path, answers)
    assert config.targets[TARGET].container.runtime == "podman"
    assert config.targets[TARGET].container.image == PODMAN_IMAGE
    answers.container_image = None
    assert PODMAN_IMAGE in render_target_block(answers)


@pytest.mark.parametrize("gpu", [False, True])
def test_runtime_lifecycle(runtime_env, tmp_path, gpu):
    """Build once, reuse, refresh the published port, stop and restart."""
    env = runtime_env
    runtime = env["COMPUTEMCP_CONTAINER_RUNTIME"]
    env["COMPUTEMCP_GPU_VENDORS"] = "nvidia" if gpu else ""
    endpoint = f"{LOOPBACK}:{env['DOCKER_STUB_PUBLISHED_PORT']}"
    state = tmp_path / "storage" / TARGET / "state"
    for _ in range(2):
        assert f"ENDPOINT {endpoint}" in _run(PROVISION, "provision", env)
    assert (state / "container.runtime").read_text().strip() == runtime

    trace = (tmp_path / "runtime.log").read_text().splitlines()
    assert all(line.startswith(f"{runtime} ") for line in trace)
    assert sum(line.startswith(f"{runtime} build ") for line in trace) == 1
    assert sum(line.startswith(f"{runtime} start ") for line in trace) == 1
    (create,) = [
        shlex.split(line) for line in trace if line.startswith(f"{runtime} create ")
    ]
    assert (
        create[create.index("--publish") + 1]
        == f"{LOOPBACK}::{env['COMPUTEMCP_CONTAINER_PORT']}"
    )
    assert ("--userns" in create) == (runtime == "podman")
    assert "--oom-score-adj" not in create
    assert "--shm-size" not in create
    assert "--memory-swap" not in create
    assert ("relabel=private" in create[create.index("--mount") + 1]) == (
        runtime == "podman"
    )
    assert f"AGENT_UID={os.getuid()}" in create
    assert f"AGENT_GID={os.getgid()}" in create
    if runtime == "podman":
        assert create[create.index("--userns") + 1] == "keep-id"
        assert create[create.index("--user") + 1] == "root"
        assert "--gpus" not in create
        assert (NVIDIA_DEVICE in create) == gpu
        assert ("NVIDIA_VISIBLE_DEVICES=void" in create) == gpu
        assert ("label=disable" in create) == gpu
    else:
        assert ("--gpus" in create) == gpu
    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "openssh-server" in dockerfile
    assert "ENTRYPOINT" in dockerfile

    # Status without the original gateway environment must select the saved runtime,
    # not Docker merely because both executables are installed.
    restored = {
        key: value for key, value in env.items() if not key.startswith("COMPUTEMCP_")
    }
    restored.update(
        COMPUTEMCP_STATE_DIR=str(state), COMPUTEMCP_CONTAINER_NAME=CONTAINER_NAME
    )
    (state / "container.endpoint").write_text(f"{LOOPBACK}:1\n")
    assert endpoint in _run(PROVISION, "status", restored)
    assert (state / "container.endpoint").read_text().strip() == endpoint
    _run(CONTAINER, "update", env)
    _run(CONTAINER, "fingerprint", env)
    _run(PROVISION, "stop", restored)
    assert not (state / "container.endpoint").exists()
    assert f"ENDPOINT {endpoint}" in _run(PROVISION, "provision", env)
    _run(PROVISION, "close", restored)
    trace = (tmp_path / "runtime.log").read_text()
    assert trace.count(f"{runtime} start {CONTAINER_NAME}") == 2
    assert trace.count(f"{runtime} stop {CONTAINER_NAME}") == 2


@pytest.mark.parametrize("runtime_env", ["podman"], indirect=True)
def test_podman_refresh_updates_limits_before_restart(runtime_env, tmp_path):
    """Refresh changes limits, not the container or its creation-only OOM setting."""
    env = runtime_env
    env.update(
        COMPUTEMCP_CPUS_PER_NODE="2",
        COMPUTEMCP_MEMORY_PER_NODE_MIB="1024",
        COMPUTEMCP_MEMORY_SWAP="1024m",
    )
    _run(PROVISION, "provision", env)
    env.update(
        COMPUTEMCP_CPUS_PER_NODE="6",
        COMPUTEMCP_MEMORY_PER_NODE_MIB="4096",
        COMPUTEMCP_MEMORY_SWAP="4096m",
        COMPUTEMCP_OOM_SCORE_ADJ="500",
    )
    _run(PROVISION, "provision", env)  # A running container is left alone.
    _run(PROVISION, "stop", env)
    _run(PROVISION, "provision", env)
    trace = (tmp_path / "runtime.log").read_text().splitlines()
    assert sum(line.startswith("podman create ") for line in trace) == 1
    (update,) = [line for line in trace if line.startswith("podman update ")]
    assert trace.index(f"podman stop {CONTAINER_NAME}") < trace.index(update)
    assert trace[trace.index(update) + 1] == f"podman start {CONTAINER_NAME}"
    args = shlex.split(update)
    assert args[args.index("--cpus") + 1] == "6"
    assert args[args.index("--memory") + 1] == "4096m"
    assert args[args.index("--memory-swap") + 1] == "4096m"
    assert "--oom-score-adj" not in args


def test_failed_limit_update_does_not_start_with_stale_limits(runtime_env, tmp_path):
    """Reject the refresh rather than silently using the old settings."""
    runtime = runtime_env["COMPUTEMCP_CONTAINER_RUNTIME"]
    _run(PROVISION, "provision", runtime_env)
    _run(PROVISION, "stop", runtime_env)
    runtime_env.update(
        COMPUTEMCP_CPUS_PER_NODE="4",
        COMPUTEMCP_MEMORY_PER_NODE_MIB="1024",
        COMPUTEMCP_MEMORY_SWAP="1024m",
        DOCKER_STUB_UPDATE_EXIT="1",
    )
    result = subprocess.run(
        ["bash", str(PROVISION), "provision"],
        env=runtime_env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0
    trace = (tmp_path / "runtime.log").read_text()
    assert f"{runtime} update " in trace
    assert "--memory-swap 1024m" in trace
    assert trace.count(f"{runtime} start {CONTAINER_NAME}") == 1
    assert not (tmp_path / "runtime-state" / f"ctr-{CONTAINER_NAME}" / "running").exists()


def test_podman_refuses_foreign_container(runtime_env, tmp_path):
    """Ownership checks still protect pre-existing containers."""
    env = runtime_env
    _run(PROVISION, "provision", env)
    owner = tmp_path / "runtime-state" / f"ctr-{CONTAINER_NAME}" / "owner"
    owner.write_text(str(os.getuid() + 1))
    result = subprocess.run(
        ["bash", str(CONTAINER), "stop"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "expected owner/system labels" in result.stderr
