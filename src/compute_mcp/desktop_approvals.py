# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: ISC
"""Ask the operator about access requests on the desktop.

``computeMCP-notifications`` runs this next to the gateway, as one more admin
client.  terok-clearance keeps the open requests and their notifications, and
sends every decision once.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, replace
from urllib.parse import quote

import aiohttp
from terok_clearance import (
    ApprovalInbox,
    ApprovalPresenter,
    ApprovalPrompt,
    ApprovalRefused,
    ApprovalState,
    DecisionOutcome,
    create_notifier,
)
from terok_clearance.notifications.factory import NullNotifier

WAIT_S = 50  # less than the minute after which many proxies give up
RETRY_INTERVAL_S = 10.0
BURST, PACE_S = 5, 2.0  # answers that may come at once, and the pace after that
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=10.0)
WAIT_TIMEOUT = aiohttp.ClientTimeout(total=WAIT_S + 10.0)
OUTAGE_S = 30.0  # a restart of the gateway is shorter, and not worth a notification
MAX_QUESTIONS = 3
MORE_REQUESTS = (
    "More access requests are waiting. "
    "To see them all: computeMCP-gatewayctl enrollments"
)
MAX_LABEL_LENGTH = 100
MAX_REASON_LENGTH = 200

log = logging.getLogger("compute_mcp.notifications")


@dataclass(frozen=True)
class AccessRequest:
    """A client that asks for targets.  Whoever reaches the gateway can ask."""

    request_id: str
    client_id: str
    targets: tuple[str, ...]
    label: str
    source: str

    @property
    def grantable(self) -> bool:
        """Whether an approval can name the targets.  The gateway grants no ``*``."""
        return bool(self.targets) and "*" not in self.targets


async def run(gateway: str, token: str) -> None:
    """Follow one gateway until cancelled."""
    headers = {"Authorization": f"Bearer {token}"}
    async with aiohttp.ClientSession(headers=headers, timeout=HTTP_TIMEOUT) as session:
        requests = AccessRequests(session, gateway)
        await requests.refresh()
        log.info("waiting for access requests at %s", gateway)
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(_follow(requests))
            await _show(requests.inbox)


async def _follow(requests: AccessRequests) -> None:
    """Wait for the next answer of the gateway, or try again a little later.

    When the list keeps changing, waiting for news would be a busy loop.  So
    only a burst of answers is read at once, and then one in ``PACE_S``.
    """
    credit, last = float(BURST), time.monotonic()
    while True:
        answered = await requests.refresh()
        now = time.monotonic()
        credit = min(BURST, credit + (now - last) / PACE_S) - 1
        last = now
        if not answered:
            await asyncio.sleep(RETRY_INTERVAL_S)
        elif credit < 0:
            await asyncio.sleep(PACE_S)


async def _show(inbox: ApprovalInbox[AccessRequest]) -> None:
    """Ask about a few requests at a time, and say when there is more to know.

    Whoever reaches the gateway can ask, so a flood must not fill the screen.
    """
    notifier = await create_notifier("computeMCP")
    if isinstance(notifier, NullNotifier):
        raise SystemExit("there is no desktop notification service")
    presenter = ApprovalPresenter(
        notifier,
        describe=describe,
        decide=lambda request, action: inbox.decide(request.revision, action),
    )
    status, status_id = "", 0

    async def withdraw_status() -> None:
        if status_id:
            with contextlib.suppress(Exception):  # the user may have closed it
                await notifier.close(status_id)

    try:
        async for snapshot in inbox.watch():
            pending = [r for r in snapshot.requests if r.state is ApprovalState.PENDING]
            later = pending[MAX_QUESTIONS:]
            shown = tuple(r for r in snapshot.requests if r not in later)
            presenter.update(replace(snapshot, requests=shown))
            news = snapshot.reason or (MORE_REQUESTS if later else "")
            if news == status:
                continue
            if news:
                status_id = await notifier.notify(
                    "computeMCP", news, replaces_id=status_id, timeout_ms=0
                )
            else:
                await withdraw_status()
                status_id = 0
            status = news
    finally:
        await presenter.close()
        await withdraw_status()
        await notifier.disconnect()


def describe(request: AccessRequest) -> ApprovalPrompt:
    """Word one request.  The requester chose the label, so it is quoted."""
    everything = "*" in request.targets
    targets = "every target (*)" if everything else ", ".join(request.targets)
    lines = [
        f"Access to: {targets or 'no target named'}",
        f"From {request.source or 'an unknown address'}"
        + (f", label {request.label[:MAX_LABEL_LENGTH]!a}" if request.label else ""),
        f"Request ID, as the handshake shows it: {request.request_id}",
    ]
    if not request.grantable:
        lines.append(
            "An approval has to name the targets, so this can only be denied here. "
            f"To approve it: computeMCP-gatewayctl approve {request.request_id} "
            "--access-target TARGET"
        )
    return ApprovalPrompt(
        heading="computeMCP access request",
        title=request.client_id,
        body="\n".join(lines),
        actions=("allow", "deny") if request.grantable else ("deny",),
    )


class AccessRequests:
    """Keep an inbox in line with the gateway, and send it each decision once."""

    def __init__(self, session: aiohttp.ClientSession, gateway: str) -> None:
        """Use a session that carries the token of an admin client."""
        self._session = session
        self._url = f"{gateway}/v1/enroll-requests"
        self._failing_since: float | None = None
        self._tag = ""  # names the last answer; without it, the gateway answers at once
        self.inbox: ApprovalInbox[AccessRequest] = ApprovalInbox(self._decide)

    async def refresh(self) -> bool:
        """Wait for a new list, and offer or withdraw pending requests.

        Returns whether the gateway answered.  A decided request stays as it is.
        Its state says what became of the decision made here, and the list does
        not.
        """
        try:
            listed = await self._pending()
        except Exception as exc:  # whatever it is, there is no list
            self._tag = ""
            now = time.monotonic()
            if self._failing_since is None:
                self._failing_since = now
                log.warning("cannot read the access requests: %s", exc)
            if now - self._failing_since >= OUTAGE_S:
                self.inbox.set_available(
                    False, f"Cannot read the access requests: {exc}"
                )
            return False
        if self._failing_since is not None:
            self._failing_since = None
            log.info("the gateway answers again")
        self.inbox.expire()  # takes confirmations off the screen after a while
        if listed is None:
            return True
        self.inbox.invalidate(
            [
                known.request_id
                for known in self.inbox.snapshot().requests
                if known.state is ApprovalState.PENDING
                and known.subject != listed.get(known.request_id)
            ]
        )
        for request_id, request in listed.items():
            if self.inbox.get(request_id) is None:
                self.inbox.offer(request_id, request)
        self.inbox.set_available(True)
        return True

    async def _pending(self) -> dict[str, AccessRequest] | None:
        """Return the undecided requests by their ID, or None if nothing changed."""
        async with self._session.get(
            self._url,
            params={"wait": "1", "timeout": str(WAIT_S)},
            headers={"If-None-Match": self._tag} if self._tag else {},
            timeout=WAIT_TIMEOUT,
            allow_redirects=False,
        ) as reply:
            if reply.status == 304:
                return None
            reply.raise_for_status()
            rows = (await reply.json())["pending"]
            if "ETag" not in reply.headers:
                raise OSError("the gateway is older than this command")
            self._tag = reply.headers["ETag"]
        return {
            row["request_id"]: AccessRequest(
                request_id=row["request_id"],
                client_id=row["client_id"],
                targets=tuple(row["targets"]),
                label=row["label"] or "",
                source=row["source"] or "",
            )
            for row in rows
            if row["status"] == "pending"
        }

    async def _decide(self, request: AccessRequest, action: str) -> DecisionOutcome:
        """Grant exactly the targets that were shown, or deny the request."""
        path = "/" + quote(request.request_id, safe="")
        if action == "allow":
            grant = {"access": {target: {} for target in request.targets}}
            wanted, reply = "approved", await self._send(f"{path}/approve", grant)
        else:
            wanted, reply = "denied", await self._send(f"{path}/deny")
        if (status := reply["status"]) == wanted:
            return DecisionOutcome(True)
        return DecisionOutcome(False, f"The gateway says {status!a}.")

    async def _send(self, path: str, body: dict | None = None) -> dict:
        """Send one decision, and return the answer.

        Raises ``ApprovalRefused`` when the gateway certainly did nothing: it
        was not reached, or it refused.
        """
        try:
            async with self._session.post(
                self._url + path, json=body, allow_redirects=False
            ) as reply:
                if 400 <= reply.status < 500:
                    reason = (await reply.text())[:MAX_REASON_LENGTH]
                    raise ApprovalRefused(
                        f"The gateway refused ({reply.status}): {reason!a}"
                    )
                if reply.status != 200:
                    raise OSError(f"HTTP status {reply.status}")
                return await reply.json()
        except aiohttp.ClientConnectorError as exc:
            raise ApprovalRefused(str(exc)) from exc
        except TimeoutError as exc:
            raise TimeoutError("The gateway did not answer in time") from exc
