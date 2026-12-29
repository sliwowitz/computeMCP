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
from dataclasses import dataclass
from urllib.parse import quote

import aiohttp
from terok_clearance import (
    ApprovalInbox,
    ApprovalPresenter,
    ApprovalPrompt,
    ApprovalRefused,
    ApprovalState,
    DecisionOutcome,
    DesktopUnavailable,
    Notifier,
    create_notifier,
)

CHECK_S = 1.0  # while a request is open, it can also be decided elsewhere
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=10.0)
OUTAGE_S = 30.0  # a restart of the gateway is shorter, and not worth a notification
MAX_QUESTIONS = 2  # GNOME 46 shows three notifications: these and the hint
MORE_HINT = "To see them all: computeMCP-gatewayctl enrollments"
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


async def run(gateway: str, token: str, poll: float | None = None) -> None:
    """Show the requests of one gateway until none is open.

    With *poll*, stay and ask again after that many seconds.
    """
    headers = {"Authorization": f"Bearer {token}"}
    async with aiohttp.ClientSession(headers=headers, timeout=HTTP_TIMEOUT) as session:
        requests = AccessRequests(session, gateway)
        await requests.refresh()
        if not (poll or requests.open):
            return
        try:
            notifier = await create_notifier("computeMCP", required=True)
        except DesktopUnavailable as exc:
            raise SystemExit(str(exc)) from exc
        async with asyncio.TaskGroup() as tasks:
            showing = tasks.create_task(_show(requests.inbox, notifier))
            while poll or requests.open:
                await asyncio.sleep(poll or CHECK_S)
                await requests.refresh()
            showing.cancel()


async def _show(inbox: ApprovalInbox[AccessRequest], notifier: Notifier) -> None:
    """Show the requests, and one notification while the gateway does not answer.

    Whoever reaches the gateway can ask, so only a few requests are shown at a time.
    """
    presenter = ApprovalPresenter(
        notifier,
        describe=describe,
        decide=lambda request, action: inbox.decide(request.revision, action),
        max_questions=MAX_QUESTIONS,
        more_hint=MORE_HINT,
    )
    status, status_id = "", 0

    async def withdraw_status() -> None:
        if status_id:
            with contextlib.suppress(Exception):  # the user may have closed it
                await notifier.close(status_id)

    try:
        async for snapshot in inbox.watch():
            presenter.update(snapshot)
            if snapshot.reason == status:
                continue
            status = snapshot.reason
            if status:
                status_id = await notifier.notify(
                    "computeMCP", status, replaces_id=status_id, timeout_ms=0
                )
            else:
                await withdraw_status()
                status_id = 0
    finally:
        await presenter.close(leave_unknown=True)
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
        self._listed: dict[str, AccessRequest] = {}
        self.inbox: ApprovalInbox[AccessRequest] = ApprovalInbox(self._decide)

    @property
    def open(self) -> bool:
        """Whether there is something to wait for.

        A decision that nobody confirmed stays on the screen without this process,
        once the gateway no longer lists its request.
        """
        return self._failing_since is not None or any(
            request.state is not ApprovalState.UNKNOWN or request.request_id in self._listed
            for request in self.inbox.snapshot().requests
        )

    async def refresh(self) -> None:
        """Read the gateway's list once, and offer or withdraw pending requests.

        A decided request stays as it is.  Its state says what became of the
        decision made here, and the list does not.
        """
        try:
            listed = await self._pending()
        except Exception as exc:  # whatever it is, there is no list
            now = time.monotonic()
            if self._failing_since is None:
                self._failing_since = now
                log.warning("cannot read the access requests: %s", exc)
            if now - self._failing_since >= OUTAGE_S:
                self.inbox.set_available(
                    False, f"Cannot read the access requests: {exc}"
                )
            return
        if self._failing_since is not None:
            self._failing_since = None
            log.info("the gateway answers again")
        self._listed = listed
        self.inbox.expire()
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

    async def _pending(self) -> dict[str, AccessRequest]:
        """Return the requests that nobody has decided, by their ID."""
        return {
            row["request_id"]: AccessRequest(
                request_id=row["request_id"],
                client_id=row["client_id"],
                targets=tuple(row["targets"]),
                label=row["label"] or "",
                source=row["source"] or "",
            )
            for row in (await self._call("GET"))["pending"]
            if row["status"] == "pending"
        }

    async def _decide(self, request: AccessRequest, action: str) -> DecisionOutcome:
        """Grant exactly the targets that were shown, or deny the request."""
        path = "/" + quote(request.request_id, safe="")
        if action == "allow":
            grant = {"access": {target: {} for target in request.targets}}
            wanted, reply = "approved", await self._call("POST", f"{path}/approve", grant)
        else:
            wanted, reply = "denied", await self._call("POST", f"{path}/deny")
        if (status := reply["status"]) == wanted:
            return DecisionOutcome(True)
        return DecisionOutcome(False, f"The gateway says {status!a}.")

    async def _call(self, method: str, path: str = "", body: dict | None = None) -> dict:
        """Send one request, and return the answer.

        Raises ``ApprovalRefused`` when the gateway certainly did nothing: it
        was not reached, or it refused.
        """
        try:
            async with self._session.request(
                method, self._url + path, json=body, allow_redirects=False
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
