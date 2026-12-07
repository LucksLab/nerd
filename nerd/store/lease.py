"""A writer lease for a store in a synced folder.

SQLite's file locks only work between processes on one computer. When the
same person opens their results file on a laptop and a desktop, Dropbox
would sync two diverging copies and keep one as a "conflicted copy". The
lease makes the second writer stop instead.

The lease is ``<store>.lease`` next to the store, as JSON::

    {"host": "...", "pid": 123, "user": "...", "acquired_at": "...", "heartbeat": "..."}

While held, a background thread rewrites ``heartbeat`` every
``heartbeat_every`` seconds. Another writer that finds a lease:

* from itself (same host and pid): shares it; nested ``with`` blocks work;
* from a process on this host that is no longer running: takes it over;
* fresher than ``stale_after`` seconds: stops with :class:`LeaseError`
  naming the holder and when it was last seen;
* older than that: takes it over and logs a warning.

Readers never need a lease. The lease is advisory and works only as well as
Dropbox syncs; it catches the common case, not every race.
"""

from __future__ import annotations

import getpass
import json
import os
import socket
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional, Union

from nerd.store.errors import LeaseError
from nerd.utils.logging import get_logger

log = get_logger(__name__)

#: A lease whose heartbeat is older than this many seconds may be taken over.
DEFAULT_STALE_AFTER = 300.0
#: Seconds between heartbeat writes while a lease is held.
DEFAULT_HEARTBEAT_EVERY = 30.0

# In-process holders per (lease file, host, pid), so nested leases release only at the end.
_HOLDERS: Dict[str, int] = {}
_HOLDERS_LOCK = threading.Lock()


@dataclass(frozen=True)
class LeaseInfo:
    host: str
    pid: int
    user: str
    acquired_at: str
    heartbeat: str


def lease_path(store_path: Union[str, os.PathLike]) -> Path:
    path = Path(store_path)
    return path.with_name(path.name + ".lease")


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _seconds(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _ago(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 90:
        return "%d s ago" % seconds
    if seconds < 90 * 60:
        return "%d min ago" % round(seconds / 60)
    return "%.1f h ago" % (seconds / 3600)


def _pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def read_lease(path: Path) -> Optional[LeaseInfo]:
    """The lease at ``path``, or None when there is none.

    An unreadable lease (for example half-synced) is reported with host
    ``unknown`` and its file time as the heartbeat, so it still blocks while fresh.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(text)
        info = LeaseInfo(str(data["host"]), int(data["pid"]), str(data.get("user") or "unknown"),
                         str(data.get("acquired_at") or data["heartbeat"]), str(data["heartbeat"]))
        _seconds(info.heartbeat)
        return info
    except (ValueError, KeyError, TypeError):
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            return None
        return LeaseInfo("unknown", -1, "unknown", _iso(mtime), _iso(mtime))


class WriterLease:
    """Hold ``<store>.lease`` while writing a store; see the module docstring."""

    def __init__(
        self,
        store_path: Union[str, os.PathLike],
        *,
        stale_after: float = DEFAULT_STALE_AFTER,
        heartbeat_every: float = DEFAULT_HEARTBEAT_EVERY,
        host: Optional[str] = None,
        pid: Optional[int] = None,
        user: Optional[str] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store_path = Path(store_path)
        self.path = lease_path(self.store_path)
        self.stale_after = float(stale_after)
        self.heartbeat_every = float(heartbeat_every)
        self.host = host or socket.gethostname()
        self.pid = os.getpid() if pid is None else int(pid)
        self.user = user or getpass.getuser()
        self.clock = clock
        #: The lease this one replaced because it was stale, if any.
        self.took_over: Optional[LeaseInfo] = None
        #: Set when the heartbeat finds that another writer replaced this lease.
        self.lost: Optional[LeaseInfo] = None
        self._acquired_at: Optional[str] = None
        self._held = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- helpers ---------------------------------------------------------------

    def _is_mine(self, info: Optional[LeaseInfo]) -> bool:
        return info is not None and info.host == self.host and info.pid == self.pid

    def _key(self) -> str:
        return "%s|%s|%d" % (self.path.resolve(), self.host, self.pid)

    def _write(self) -> None:
        now = self.clock()
        if self._acquired_at is None:
            self._acquired_at = _iso(now)
        info = LeaseInfo(self.host, self.pid, self.user, self._acquired_at, _iso(now))
        # One temp file per thread: a task thread and a request thread of the same
        # process may write the lease at the same moment.
        temp = self.path.with_name("%s.%s.%d.%d.tmp" % (self.path.name, self.host, self.pid,
                                                         threading.get_ident()))
        temp.write_text(json.dumps(asdict(info), sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, self.path)

    def _holder_message(self, info: LeaseInfo, age: float) -> str:
        return (
            "%s is being written by %s on %s (pid %d), last seen %s at %s; close nerd there and "
            "retry, or wait until the lease is %d min old and nerd takes it over."
            % (self.store_path, info.user, info.host, info.pid, _ago(age), info.heartbeat,
               max(1, round(self.stale_after / 60)))
        )

    # -- public API ------------------------------------------------------------

    def acquire(self) -> "WriterLease":
        """Take the lease, or raise :class:`LeaseError` if another writer holds a fresh one."""
        if self._held:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        current = read_lease(self.path)
        if current is not None and not self._is_mine(current):
            age = self.clock() - _seconds(current.heartbeat)
            dead_here = current.host == self.host and not _pid_running(current.pid)
            if age < self.stale_after and not dead_here:
                raise LeaseError(self._holder_message(current, age))
            log.warning(
                "Taking over the writer lease on %s from %s on %s (pid %d), last seen %s%s.",
                self.store_path, current.user, current.host, current.pid, _ago(age),
                "; that process is no longer running" if dead_here else "",
            )
            self.took_over = current
        elif self._is_mine(current):
            self._acquired_at = current.acquired_at
        # Under the lock, so another thread of this process releasing its share
        # cannot delete the file between this write and the check below.
        with _HOLDERS_LOCK:
            self._write()
            # Another computer may have written in the same moment; the last rename wins.
            if not self._is_mine(read_lease(self.path)):
                winner = read_lease(self.path)
                raise LeaseError(self._holder_message(winner, 0.0) if winner else
                                 "%s: the writer lease vanished while taking it; retry." % self.store_path)
            _HOLDERS[self._key()] = _HOLDERS.get(self._key(), 0) + 1
        self._held = True
        self._stop.clear()
        if self.heartbeat_every > 0:
            self._thread = threading.Thread(target=self._beat, name="nerd-lease-heartbeat", daemon=True)
            self._thread.start()
        return self

    def refresh(self) -> None:
        """Write a new heartbeat; raise :class:`LeaseError` if another writer took the lease."""
        if not self._held:
            raise LeaseError("%s: refresh() needs a held lease; acquire it first." % self.store_path)
        current = read_lease(self.path)
        if current is not None and not self._is_mine(current):
            self.lost = current
            raise LeaseError(
                "%s: %s on %s (pid %d) took over the writer lease; stop writing and reopen the store."
                % (self.store_path, current.user, current.host, current.pid)
            )
        self._write()

    def check(self) -> None:
        """Raise :class:`LeaseError` if the heartbeat found the lease taken over."""
        if self.lost is not None:
            raise LeaseError(
                "%s: %s on %s (pid %d) took over the writer lease; stop writing and reopen the store."
                % (self.store_path, self.lost.user, self.lost.host, self.lost.pid)
            )

    def release(self) -> None:
        if not self._held:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._held = False
        with _HOLDERS_LOCK:
            remaining = _HOLDERS.get(self._key(), 1) - 1
            if remaining > 0:
                _HOLDERS[self._key()] = remaining
            else:
                _HOLDERS.pop(self._key(), None)
            if remaining <= 0 and self._is_mine(read_lease(self.path)):
                self.path.unlink(missing_ok=True)

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat_every):
            try:
                self.refresh()
            except LeaseError as exc:
                log.error("%s", exc)
                return
            except OSError as exc:
                log.warning("Could not refresh the writer lease on %s: %s", self.store_path, exc)

    def __enter__(self) -> "WriterLease":
        return self.acquire()

    def __exit__(self, *exc_info) -> None:
        self.release()
