"""WriterLease: one writer per store across computers."""

import json
import os
import socket
import threading
import time

import pytest

from nerd.store import LeaseError
from nerd.store import lease as lease_mod
from nerd.store.lease import WriterLease, lease_path, read_lease

# A pid no system hands out (macOS tops out below 100000, Linux at 4194304).
DEAD_PID = 99_999_999


class Clock:
    """A settable clock shared by the fake hosts in one test."""

    def __init__(self, now=1_765_000_000.0):
        self.now = now
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            return self.now

    def advance(self, seconds):
        with self._lock:
            self.now += seconds


def _lease(store, host, pid, clock, **kwargs):
    kwargs.setdefault("heartbeat_every", 0)  # no thread unless a test asks for one
    return WriterLease(store, host=host, pid=pid, user=host.split("-")[0], clock=clock, **kwargs)


def test_lease_file_is_written_and_removed(tmp_path):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    with _lease(store, "ekc-laptop", 101, clock) as held:
        info = read_lease(lease_path(store))
        assert (info.host, info.pid, info.user) == ("ekc-laptop", 101, "ekc")
        assert info.heartbeat.endswith("Z")
        assert held.took_over is None
        assert json.loads(lease_path(store).read_text())["host"] == "ekc-laptop"
    assert not lease_path(store).exists()


def test_fresh_lease_from_another_host_is_refused(tmp_path):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    with _lease(store, "ekc-laptop", 101, clock):
        clock.advance(42)
        with pytest.raises(LeaseError) as info:
            _lease(store, "ekc-desktop", 202, clock).acquire()
    message = str(info.value)
    assert "ekc-laptop" in message and "pid 101" in message
    assert "last seen 42 s ago" in message
    assert "\n" not in message


def test_fresh_lease_from_another_pid_on_the_same_host_is_refused(tmp_path):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    with _lease(store, "ekc-laptop", os.getpid(), clock):
        with pytest.raises(LeaseError, match="ekc-laptop"):
            _lease(store, "ekc-laptop", os.getppid(), clock).acquire()


def test_stale_lease_is_taken_over_with_a_warning(tmp_path, monkeypatch):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    laptop = _lease(store, "ekc-laptop", 101, clock, stale_after=300).acquire()
    clock.advance(301)
    warnings = []
    monkeypatch.setattr(lease_mod.log, "warning", lambda msg, *args: warnings.append(msg % args))
    with _lease(store, "ekc-desktop", 202, clock, stale_after=300) as desktop:
        assert desktop.took_over.host == "ekc-laptop"
        assert read_lease(lease_path(store)).host == "ekc-desktop"
        assert warnings and "ekc-laptop" in warnings[0] and "5 min ago" in warnings[0]
        # The laptop wakes up: its next heartbeat finds the lease gone.
        with pytest.raises(LeaseError, match="ekc-desktop.*took over"):
            laptop.refresh()
        assert laptop.lost.host == "ekc-desktop"
        with pytest.raises(LeaseError):
            laptop.check()
        laptop.release()  # must not delete the desktop's lease
        assert read_lease(lease_path(store)).host == "ekc-desktop"
    assert not lease_path(store).exists()


def test_lease_of_a_dead_process_on_this_host_is_taken_over(tmp_path):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    _lease(store, "ekc-laptop", DEAD_PID, clock).acquire()  # crashed without releasing
    with _lease(store, "ekc-laptop", 303, clock) as again:
        assert again.took_over.pid == DEAD_PID


def test_nested_leases_in_one_process_share_the_file(tmp_path):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    with _lease(store, "ekc-laptop", 101, clock):
        with _lease(store, "ekc-laptop", 101, clock) as inner:
            assert inner.took_over is None
        assert lease_path(store).exists()
    assert not lease_path(store).exists()


def test_unreadable_lease_blocks_while_fresh(tmp_path):
    store = tmp_path / "ekc.sqlite"
    lease_path(store).write_text("{half a json")
    with pytest.raises(LeaseError, match="unknown"):
        WriterLease(store, host="ekc-desktop", pid=202, heartbeat_every=0).acquire()
    with WriterLease(store, host="ekc-desktop", pid=202, heartbeat_every=0, clock=lambda: time.time() + 3600) as held:
        assert held.took_over.host == "unknown"


def test_heartbeat_thread_keeps_the_lease_fresh(tmp_path):
    store = tmp_path / "ekc.sqlite"
    clock = Clock()
    with _lease(store, "ekc-laptop", 101, clock, heartbeat_every=0.01):
        first = read_lease(lease_path(store)).heartbeat
        clock.advance(120)
        deadline = time.time() + 5
        while read_lease(lease_path(store)).heartbeat == first and time.time() < deadline:
            time.sleep(0.01)
        assert read_lease(lease_path(store)).heartbeat != first
        # A desktop arriving now sees a fresh lease even though it was taken long ago.
        with pytest.raises(LeaseError, match="last seen"):
            _lease(store, "ekc-desktop", 202, clock, stale_after=60).acquire()


def test_refresh_needs_a_held_lease(tmp_path):
    with pytest.raises(LeaseError, match="acquire it first"):
        WriterLease(tmp_path / "x.sqlite", heartbeat_every=0).refresh()


def test_default_identity_is_this_process(tmp_path):
    with WriterLease(tmp_path / "x.sqlite", heartbeat_every=0):
        info = read_lease(tmp_path / "x.sqlite.lease")
        assert (info.host, info.pid) == (socket.gethostname(), os.getpid())
