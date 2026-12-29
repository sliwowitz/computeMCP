# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""A click on the desktop decides an access request at the real gateway, once.

The gateway loads real configuration files and serves real HTTP requests.  Only
the desktop is replaced, and the gateway's answers where they have to go wrong.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import replace

import pytest
from aiohttp import web

pytest.importorskip("terok_clearance", reason="needs the 'notifications' extra")

from terok_clearance import CallbackNotifier
from terok_clearance.domain import approvals

from compute_mcp import desktop_approvals
from compute_mcp.config import load_config
from compute_mcp.desktop_approvals import AccessRequest, describe
from test_target_enabled import (  # noqa: F401 - fixtures of the direct target
    ADMIN,
    BUILDER,
    CLIENTS,
    api,
    gateway,
    post,
)

REQUEST = AccessRequest("request-one", "ci", ("cpu", "gpu"), "Build worker", "192.0.2.7")


@pytest.fixture
def entry(tmp_path):
    path, tokens = tmp_path / "config.toml", tmp_path / "tokens.toml"
    server = "[server]\nallow_enrollment = true\n"
    path.write_text(f"config-version = 2\n{server}{CLIENTS}{BUILDER}")
    tokens.write_text("[tokens]\n")
    tokens.chmod(0o600)
    return path


@pytest.fixture
async def desktop(api, monkeypatch):  # noqa: F811
    """Run the application; yield its notifier and a queue of what it shows."""
    shown = asyncio.Queue()
    notifier = CallbackNotifier(on_notify=shown.put_nowait)

    async def create_notifier(_name, *, required):
        assert required
        return notifier

    monkeypatch.setattr(desktop_approvals, "create_notifier", create_notifier)
    address = str(api.make_url("/")).rstrip("/")
    running = asyncio.create_task(desktop_approvals.run(address, "admin-token", 0.01))
    yield notifier, shown
    running.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await running


async def until(shown, wanted):
    """Return the next notification that is *wanted*."""
    async with asyncio.timeout(5):
        while not wanted(notification := await shown.get()):
            pass
        return notification


async def ask(api, targets=("builder",), client="ci"):  # noqa: F811
    request = {"client_id": client, "targets": list(targets), "label": "Build worker"}
    return (await post(api, "/v1/enroll", {}, request))["request_id"]


# -- wording ---------------------------------------------------------------
def test_a_request_names_who_asks_for_what():
    prompt = describe(REQUEST)
    assert (prompt.heading, prompt.title) == ("computeMCP access request", "ci")
    assert prompt.body.splitlines() == [
        "Access to: cpu, gpu",
        "From 192.0.2.7, label 'Build worker'",
        "Request ID, as the handshake shows it: request-one",
    ]
    assert prompt.actions == ("allow", "deny")


def test_a_label_cannot_pretend_to_be_something_else():
    label = "ok\nAccess to: nothing\u202e" + "x" * 1000
    body = describe(AccessRequest("request-one", "ci", ("cpu",), label, "")).body
    assert body.count("\n") == 2 and len(body) < 250
    assert r"ok\nAccess to: nothing\u202e" in body


@pytest.mark.parametrize(
    "targets, wanted",
    [(("*",), "every target"), (("cpu", "*"), "every target"), ((), "no target named")],
)
def test_a_request_without_named_targets_can_only_be_denied(targets, wanted):
    prompt = describe(AccessRequest("request-one", "ci", targets, "", ""))
    assert prompt.actions == ("deny",)
    assert f"Access to: {wanted}" in prompt.body
    assert "approve request-one --access-target" in prompt.body


# -- decisions at the real gateway -----------------------------------------
async def test_allow_grants_what_the_command_line_grants(api, desktop, entry):  # noqa: F811
    notifier, shown = desktop
    await ask(api)
    pending = await until(shown, lambda n: n.actions)
    notifier.invoke_action(pending.nid, "allow")
    notifier.invoke_action(pending.nid, "allow")
    settled = await until(shown, lambda n: n.summary == "Allowed: ci")
    assert settled.nid == pending.nid and "gateway" not in settled.body
    clients = load_config(entry).clients
    worker = clients["worker"]
    assert worker == replace(
        clients["ci"], client_id="worker", token_sha256=worker.token_sha256, label=None
    )


async def test_deny_adds_no_client(api, desktop, entry):  # noqa: F811
    notifier, shown = desktop
    await ask(api)
    pending = await until(shown, lambda n: n.actions)
    notifier.invoke_action(pending.nid, "deny")
    await until(shown, lambda n: n.summary == "Denied: ci")
    assert "ci" not in load_config(entry).clients


@pytest.fixture
def closed(desktop):
    """Collect the notifications that the application takes off the screen."""
    notifier, _ = desktop
    closed, close = asyncio.Queue(), notifier.close

    async def closing(nid):
        await close(nid)
        closed.put_nowait(nid)

    notifier.close = closing
    return closed


async def test_a_request_that_was_decided_elsewhere_goes_away(api, desktop, closed):  # noqa: F811
    request_id = await ask(api)
    pending = await until(desktop[1], lambda n: n.actions)
    await post(api, f"/v1/enroll-requests/{request_id}/deny", ADMIN)
    assert await asyncio.wait_for(closed.get(), 5) == pending.nid


async def test_a_flood_shows_a_few_requests_and_one_hint(api, desktop, closed):  # noqa: F811
    notifier, shown = desktop
    for number in range(8):
        await ask(api, client=f"ci-{number}")
    await asyncio.sleep(0.2)
    notifications = [shown.get_nowait() for _ in range(shown.qsize())]
    questions = [n.nid for n in notifications if n.actions]
    (hint,) = [n for n in notifications if not n.actions]
    assert len(questions) == 2 and "enrollments" in hint.body
    # Each answer makes room for the next request, until the rest fits.
    for _ in range(6):
        assert closed.empty()
        notifier.invoke_action(questions.pop(0), "deny")
        questions.append((await until(shown, lambda n: n.actions)).nid)
    assert await asyncio.wait_for(closed.get(), 5) == hint.nid


async def test_an_agent_token_shows_nothing_but_the_refusal(api, monkeypatch):  # noqa: F811
    shown = asyncio.Queue()

    async def create_notifier(_name, *, required):
        return CallbackNotifier(on_notify=shown.put_nowait)

    monkeypatch.setattr(desktop_approvals, "create_notifier", create_notifier)
    monkeypatch.setattr(desktop_approvals, "OUTAGE_S", 0.0)
    await ask(api)
    address = str(api.make_url("/")).rstrip("/")
    running = asyncio.create_task(desktop_approvals.run(address, "worker-token"))
    refused = await until(shown, lambda n: True)
    assert "Cannot read the access requests" in refused.body and "403" in refused.body
    running.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await running


# -- answers that go wrong -------------------------------------------------
@pytest.fixture
def answer(gateway, monkeypatch):  # noqa: F811
    """Replace the gateway's answer to an approval; it is asked at most once."""
    answers, asked = [], []

    async def h_enroll_approve(request):
        asked.append(request)
        return answers[0](request)

    monkeypatch.setattr(gateway, "h_enroll_approve", h_enroll_approve)
    return answers, asked


def hang_up(request):
    request.transport.close()
    return web.Response()


@pytest.mark.parametrize(
    "reply",
    [
        hang_up,
        lambda _: web.Response(status=502),
        lambda _: web.Response(status=307, headers={"Location": "/elsewhere"}),
        lambda _: web.Response(text="<html>"),
        lambda _: web.json_response({"status": "pending"}),
    ],
)
async def test_an_unclear_answer_is_shown_and_not_sent_again(answer, api, desktop, reply):  # noqa: F811
    answers, asked = answer
    answers.append(reply)
    notifier, shown = desktop
    await ask(api)
    pending = await until(shown, lambda n: n.actions)
    notifier.invoke_action(pending.nid, "allow")
    unclear = await until(shown, lambda n: n.summary == "Allow not confirmed: ci")
    assert not unclear.actions
    await asyncio.sleep(0.05)
    assert len(asked) == 1


async def test_a_refusal_leaves_the_request_open(answer, api, desktop):  # noqa: F811
    answer[0].append(lambda _: web.Response(status=409, text="being processed"))
    notifier, shown = desktop
    await ask(api)
    notifier.invoke_action((await until(shown, lambda n: n.actions)).nid, "allow")
    again = await until(shown, lambda n: "being processed" in n.body)
    assert again.actions and again.summary == "computeMCP access request: ci"


@pytest.fixture
def outage(gateway, monkeypatch):  # noqa: F811
    """Return a context in which the gateway cannot list its requests."""

    @contextlib.contextmanager
    def outage():
        with monkeypatch.context() as patch:
            patch.setattr(gateway.enrollments, "list_pending", None)
            yield

    return outage


async def test_short_outages_show_nothing(api, desktop, outage, monkeypatch):  # noqa: F811
    monkeypatch.setattr(desktop_approvals, "OUTAGE_S", 0.5)
    _, shown = desktop
    for _ in range(2):
        await asyncio.sleep(0.3)
        with outage():
            await asyncio.sleep(0.2)
    await asyncio.sleep(0.05)
    await ask(api)
    first = await until(shown, lambda n: True)
    assert first.summary == "computeMCP access request: ci"


async def test_a_long_outage_is_shown_until_it_ends(desktop, closed, outage, monkeypatch):
    monkeypatch.setattr(desktop_approvals, "OUTAGE_S", 0.1)
    _, shown = desktop
    with outage():
        lost = await until(shown, lambda n: True)
        assert "Cannot read the access requests" in lost.body and lost.timeout_ms == 0
        await asyncio.sleep(0.1)
        assert shown.empty() and closed.empty()
    assert await asyncio.wait_for(closed.get(), 5) == lost.nid


async def test_it_ends_when_there_is_no_desktop(api, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
    address = str(api.make_url("/")).rstrip("/")
    with pytest.raises(SystemExit, match="no desktop notification service"):
        async with asyncio.timeout(5):
            await desktop_approvals.run(address, "admin-token", 0.01)


# -- started for a request -------------------------------------------------
@pytest.fixture
def started(api, monkeypatch):  # noqa: F811
    """Return a function that runs the application without polling."""
    shown = asyncio.Queue()
    notifier = CallbackNotifier(on_notify=shown.put_nowait)

    async def create_notifier(_name, *, required):
        return notifier

    monkeypatch.setattr(desktop_approvals, "create_notifier", create_notifier)
    monkeypatch.setattr(desktop_approvals, "CHECK_S", 0.01)
    monkeypatch.setattr(approvals, "APPLIED_RETENTION_S", 0.2)
    address = str(api.make_url("/")).rstrip("/")
    return notifier, shown, lambda: desktop_approvals.run(address, "admin-token")


async def test_it_ends_at_once_without_a_request(started):
    _, shown, run = started
    await asyncio.wait_for(run(), 5)
    assert shown.empty()


async def test_it_ends_after_the_last_confirmation(api, started):  # noqa: F811
    notifier, shown, run = started
    await ask(api)
    await ask(api, client="other")
    running = asyncio.create_task(run())
    first = await until(shown, lambda n: n.actions)
    notifier.invoke_action(first.nid, "deny")
    await until(shown, lambda n: n.summary.startswith("Denied"))
    await asyncio.sleep(0.4)
    assert not running.done()
    notifier.invoke_action(first.nid + 1, "deny")
    await until(shown, lambda n: n.summary.startswith("Denied"))
    assert not running.done()
    await asyncio.wait_for(running, 5)


async def test_it_ends_when_the_request_was_decided_elsewhere(api, started):  # noqa: F811
    _, shown, run = started
    request_id = await ask(api)
    running = asyncio.create_task(run())
    await until(shown, lambda n: n.actions)
    await post(api, f"/v1/enroll-requests/{request_id}/deny", ADMIN)
    await asyncio.wait_for(running, 5)


async def test_an_unclear_answer_stays_on_the_screen(answer, api, started, monkeypatch):  # noqa: F811
    notifier, shown, run = started
    closed = []
    monkeypatch.setattr(notifier, "_on_close", closed.append)
    request_id = await ask(api)
    answer[0].append(hang_up)
    running = asyncio.create_task(run())
    notifier.invoke_action((await until(shown, lambda n: n.actions)).nid, "allow")
    await until(shown, lambda n: n.summary == "Allow not confirmed: ci")
    # The gateway still lists the request.  A new start would ask about it again.
    await asyncio.sleep(0.2)
    assert not running.done()
    await post(api, f"/v1/enroll-requests/{request_id}/deny", ADMIN)
    await asyncio.wait_for(running, 5)
    assert not closed


async def test_it_stays_while_the_gateway_does_not_answer(api, started, outage):  # noqa: F811
    _, _, run = started
    with outage():
        running = asyncio.create_task(run())
        await asyncio.sleep(0.2)
        assert not running.done()
    await asyncio.wait_for(running, 5)
