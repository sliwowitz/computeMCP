# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""systemd starts the notifications for a request, and nothing runs without one.

The shipped units run in the systemd user manager, with the real gateway and the
real command.  Only the desktop is a stand-in.  The test installs the units for
the user who runs it, so it needs ``COMPUTEMCP_TEST_SYSTEMD=1``.
"""

import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from aiohttp import ClientSession

if os.environ.get("COMPUTEMCP_TEST_SYSTEMD") != "1":
    pytest.skip("installs systemd user units", allow_module_level=True)

from dbus_fast.aio import MessageBus
from dbus_fast.service import ServiceInterface, dbus_method, dbus_signal

UNITS = Path(__file__).resolve().parents[2] / "systemd"
RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", "/nonexistent"))
MARKER = RUNTIME / "computeMCP/enrollment-waiting"
GATEWAY = "compute-mcp-gateway.service"
NOTIFICATIONS = "compute-mcp-notifications.service"
WATCH = "compute-mcp-notifications.path"
PORT = 22987
TOKEN = "operator-token-of-the-systemd-test"
CONFIG = f"""config-version = 2
[server]
listen = "127.0.0.1"
port = {PORT}
allow_enrollment = true
[targets.box]
ssh_targets = ["box.invalid"]
user = "agent"
client_key = "KEY"
host_key_sha256 = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
host_key_algorithms = ["ssh-ed25519"]
auto_connect = false
[targets.box.bundle]
source = "computemcp-container"
deploy-dir = "$HOME/computemcp/bundle"
[targets.box.container]
runtime = "docker"
storage-root = "/scratch/x/computemcp"
image = "ubuntu:24.04"
[clients.operator]
label = "operator"
token = "{TOKEN}"
admin = true
[clients.operator.access]
"""


class Desktop(ServiceInterface):
    """A notification service that remembers what is on the screen."""

    def __init__(self):
        super().__init__("org.freedesktop.Notifications")
        self.screen, self.last = {}, 0

    @dbus_method()
    def Notify(
        self, app: "s", replaces: "u", icon: "s", summary: "s", body: "s",  # noqa: F821
        actions: "as", hints: "a{sv}", timeout: "i",  # noqa: F722, F821
    ) -> "u":  # noqa: F821
        self.last += not replaces
        self.screen[replaces or self.last] = summary
        return replaces or self.last

    @dbus_method()
    def CloseNotification(self, notification: "u"):  # noqa: F821
        self.screen.pop(notification, None)

    @dbus_method()
    def GetServerInformation(self) -> "ssss":  # noqa: F821
        return ["stand-in", "computeMCP", "1", "1.2"]

    @dbus_signal()
    def ActionInvoked(self, notification, action) -> "us":  # noqa: F821
        return [notification, action]


def systemctl(*args):
    result = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)
    return result.stdout.strip()


async def until(condition, seconds=15.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, systemctl("status", "--lines=30", GATEWAY, WATCH,
                                                      NOTIFICATIONS)
        await asyncio.sleep(0.02)


@pytest.fixture
def units(tmp_path):
    (tmp_path / "KEY").write_text("")
    config = tmp_path / "config.toml"
    config.write_text(CONFIG.replace("KEY", str(tmp_path / "KEY"), 1))
    config.chmod(0o600)
    (tmp_path / "operator.token").write_text(TOKEN)
    installed = RUNTIME / "systemd/user"
    shutil.copytree(UNITS, installed, dirs_exist_ok=True)
    (installed / f"{GATEWAY}.d/vault.conf").unlink()
    for unit, module, options in (
        (GATEWAY, "gateway", f"--no-console --state-dir {tmp_path}/state"),
        (NOTIFICATIONS, "notifications", ""),
    ):
        dropin = installed / f"{unit}.d/test.conf"
        dropin.parent.mkdir(exist_ok=True)
        dropin.write_text(
            "[Service]\nExecStart=\nExecStart="
            f"{sys.executable} -m compute_mcp.{module} --config {config} {options}\n"
        )
    systemctl("daemon-reload")
    systemctl("start", GATEWAY)
    yield
    systemctl("stop", WATCH, NOTIFICATIONS, GATEWAY)
    print(subprocess.run(["journalctl", "--user", "-n", "60", "--no-pager"],
                         capture_output=True, text=True).stdout)


@pytest.fixture
async def desktop():
    bus = await MessageBus().connect()
    desktop = Desktop()
    bus.export("/org/freedesktop/Notifications", desktop)
    await bus.request_name("org.freedesktop.Notifications")
    yield desktop
    bus.disconnect()


@pytest.fixture
async def gateway(units):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    async with ClientSession(f"http://127.0.0.1:{PORT}", headers=headers) as session:
        async with asyncio.timeout(20):
            while True:
                try:
                    async with session.get("/v1/health"):
                        break
                except OSError:
                    await asyncio.sleep(0.1)
        yield session


async def ask(gateway, client):
    wanted = {"client_id": client, "targets": ["box"], "label": "test"}
    async with gateway.post("/v1/enroll", json=wanted) as reply:
        assert reply.status < 300, await reply.text()
        return (await reply.json())["request_id"]


async def deny(gateway, request):
    async with gateway.post(f"/v1/enroll-requests/{request}/deny") as reply:
        assert reply.status == 200, await reply.text()


def running():
    return systemctl("is-active", NOTIFICATIONS) in ("active", "activating", "deactivating")


async def test_a_request_starts_the_notifications(gateway, desktop):
    # A request from before the login: the marker is already there.
    request = await ask(gateway, "early")
    assert MARKER.exists() and not running()
    systemctl("start", WATCH)
    await until(lambda: "computeMCP access request: early" in desktop.screen.values())
    await deny(gateway, request)
    await until(lambda: not running())
    assert not MARKER.exists() and not desktop.screen

    # Nothing runs until the next request.
    started = time.monotonic()
    request = await ask(gateway, "next")
    await until(lambda: desktop.screen)
    print(f"on the screen after {time.monotonic() - started:.2f} s")
    # A stop of the gateway ends its requests, and takes them off the screen.
    systemctl("stop", GATEWAY)
    await until(lambda: not running())
    assert not MARKER.exists() and not desktop.screen
    assert systemctl("is-active", WATCH) == "active"


async def test_a_request_during_the_end_is_not_lost(gateway, desktop):
    systemctl("start", WATCH)
    request = await ask(gateway, "client-0")
    for number in range(1, 13):
        await until(lambda: desktop.screen)
        await deny(gateway, request)
        # The command ends a moment later.  Ask around that moment.
        await until(lambda: not desktop.screen)
        await asyncio.sleep(number * 0.02)
        request = await ask(gateway, f"client-{number}")
    await until(lambda: desktop.screen)
