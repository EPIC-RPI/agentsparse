"""The host-wide vendor-job semaphore (agentsparse.hwtools.slots); no vendor tool needed."""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import multiprocessing as mp
import os
import threading
import time
from pathlib import Path

import pytest

from agentsparse.hwtools import site as site_mod
from agentsparse.hwtools import slots


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A site file whose slot directory is private to the test (and not yet created)."""
    slot_dir = tmp_path / "not" / "yet" / "slots"
    path = tmp_path / "site.json"

    def write(**keys):
        path.write_text(json.dumps({"job_slots_dir": str(slot_dir), **keys}))
        site_mod.load_site.cache_clear()
        return slot_dir

    monkeypatch.setenv("AGENTSPARSE_SITE", str(path))
    monkeypatch.delenv(slots.ENV, raising=False)
    write()
    yield write
    site_mod.load_site.cache_clear()


def _worker(log_dir: str, i: int, hold_s: float) -> None:
    site_mod.load_site.cache_clear()
    with slots.vendor_slot("fake", stream=io.StringIO(), poll_s=0.02):
        Path(log_dir, f"{i}.start").write_text(repr(time.monotonic()))
        time.sleep(hold_s)
        Path(log_dir, f"{i}.end").write_text(repr(time.monotonic()))


def test_at_most_n_holders_across_processes(site, tmp_path, monkeypatch):
    site(vendor_jobs=2)  # the host's size: every process reads the same site file
    logs = tmp_path / "logs"
    logs.mkdir()
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_worker, args=(str(logs), i, 0.3)) for i in range(5)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    spans = [(float((logs / f"{i}.start").read_text()), float((logs / f"{i}.end").read_text()))
             for i in range(5)]
    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans],
                    key=lambda x: (x[0], x[1]))
    running = peak = 0
    for _, d in events:
        running += d
        peak = max(peak, running)
    assert peak == 2  # the limit was reached and never exceeded
    assert sorted(p.name for p in site().glob("slot-*")) == ["slot-0", "slot-1"]


def test_waiter_prints_one_message_and_proceeds(site, monkeypatch):
    slot_dir = site(vendor_jobs=1)
    slot_dir.mkdir(parents=True)
    held = os.open(slot_dir / "slot-0", os.O_RDWR | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)  # another process's job, as far as the waiter can tell
    os.write(held, b"pid 4242 vivado since 10:00:00\n")
    out = io.StringIO()
    got = threading.Event()

    def waiter():
        with slots.vendor_slot("vivado", stream=out, poll_s=0.02):
            got.set()

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.3)
    assert not got.is_set()
    os.close(held)  # the holder exits: the kernel drops its lock
    t.join(5)
    assert got.is_set()
    lines = out.getvalue().splitlines()
    assert len([ln for ln in lines if "waits for a vendor slot" in ln]) == 1
    assert "1 of 1 held" in lines[0] and str(slot_dir) in lines[0]
    assert "pid 4242 vivado" in lines[0]


def _crash_holding() -> None:
    site_mod.load_site.cache_clear()
    slots.acquire("fake", stream=io.StringIO())
    os._exit(3)  # no release, no cleanup


def test_crashed_holder_frees_its_slot(site, monkeypatch):
    site()
    monkeypatch.setenv(slots.ENV, "1")
    p = mp.get_context("fork").Process(target=_crash_holding)
    p.start()
    p.join(10)
    assert p.exitcode == 3
    out = io.StringIO()
    with slots.vendor_slot("vivado", stream=out, poll_s=0.02) as s:
        assert s.fd is not None
    assert out.getvalue() == ""  # no wait


def test_limit_env_overrides_site_key_default_three(site, monkeypatch):
    assert slots.limit() == 3 and slots.size() == 3
    site(vendor_jobs=5)
    assert slots.limit() == 5
    monkeypatch.setenv(slots.ENV, "2")
    assert slots.limit() == 2 and slots.size() == 5  # the env caps this process only
    monkeypatch.setenv(slots.ENV, "9")
    assert slots.limit() == 5  # never above the host
    monkeypatch.setenv(slots.ENV, "0")
    assert slots.limit() == 0  # no limit, not forbidden
    monkeypatch.setenv(slots.ENV, "many")
    with pytest.raises(ValueError, match=slots.ENV):
        slots.limit()


def test_default_dir_is_neutral_cache_path(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "absent.json"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    site_mod.load_site.cache_clear()
    try:
        assert slots.slots_dir() == tmp_path / "cache" / "asp-vendor-jobs" / "slots"
    finally:
        site_mod.load_site.cache_clear()


def test_nested_slot_is_noop_and_zero_disables(site, monkeypatch):
    monkeypatch.setenv(slots.ENV, "1")
    with slots.vendor_slot("outer") as outer, slots.vendor_slot("inner") as inner:
        assert outer.fd is not None and inner.fd is None  # no self-deadlock at N = 1
        assert slots.in_use() == 1
    assert slots.in_use() == 0
    monkeypatch.setenv(slots.ENV, "0")
    with slots.vendor_slot("x") as s:
        assert s.fd is None


def test_detached_child_keeps_the_slot(site, monkeypatch):
    import subprocess
    import sys

    monkeypatch.setenv(slots.ENV, "1")
    slot = slots.acquire("v++ link", stream=io.StringIO())
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"],
                             pass_fds=(slot.fd,))
    slot.detach()
    assert slots.in_use() == 1  # held by the child's inherited fd
    child.wait(10)
    assert slots.in_use() == 0


def test_vivado_wrapper_takes_a_slot(site, monkeypatch, tmp_path):
    """vivado.ooc holds a slot around the tool (a stand-in that records the slot count)."""
    from agentsparse.hwtools import vivado

    slot_dir = site()
    monkeypatch.setenv(slots.ENV, "2")
    fake = tmp_path / "vivado"
    seen = tmp_path / "seen"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import fcntl, os, sys\n"
        f"d = {str(slot_dir)!r}\n"
        "busy = 0\n"
        "for n in sorted(os.listdir(d)):\n"
        "    fd = os.open(os.path.join(d, n), os.O_RDONLY)\n"
        "    try:\n"
        "        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)\n"
        "    except BlockingIOError:\n"
        "        busy += 1\n"
        f"open({str(seen)!r}, 'w').write(str(busy))\n")
    fake.chmod(0o755)
    site(tools={"vivado": str(fake)}, part="xc-test")
    src = tmp_path / "a.sv"
    src.write_text("module a(input clk); endmodule\n")
    res = vivado.ooc([src], "a", "clk", 100.0, workdir=tmp_path / "w")
    assert not res["ok"]  # the stand-in produces no reports
    assert seen.read_text() == "1"
    assert slots.in_use() == 0


# --- named pools: the ASIC flows (integ6) ----------------------------------------------


def test_asic_pool_is_separate_and_sized_by_its_own_key(site, monkeypatch):
    monkeypatch.delenv("ASP_ASIC_JOBS", raising=False)
    assert slots.limit("asic") == 2  # default
    site(asic_jobs=4)
    assert slots.limit("asic") == 4 and slots.limit() == 3
    monkeypatch.setenv("ASP_ASIC_JOBS", "1")
    monkeypatch.setenv(slots.ENV, "1")
    # holding the only vendor slot does not block an ASIC job, nor the reverse
    with slots.vendor_slot("vivado", stream=io.StringIO()), \
            slots.vendor_slot("openroad", stream=io.StringIO(), pool="asic") as a:
        assert a.fd is not None and a.path.name == "asic-0"
        assert slots.in_use("asic") == 1 and slots.in_use() == 1
        with slots.vendor_slot("openroad", pool="asic") as nested:
            assert nested.noop  # one thread never takes two slots of one pool
    assert slots.in_use("asic") == 0 and slots.in_use() == 0
    with pytest.raises(ValueError, match="no job pool"):
        slots.limit("gpu")


def test_workers_follow_the_host_limit(site, monkeypatch):
    site(asic_jobs=4)
    monkeypatch.setenv("ASP_ASIC_JOBS", "3")
    assert slots.workers("asic") == 3 and slots.workers("asic", 2) == 2
    assert slots.workers("asic", 10) == 3
    monkeypatch.setenv("ASP_ASIC_JOBS", "0")  # limit off: as many as there are jobs
    assert slots.workers("asic", 5) == 5 and slots.workers("asic") == 1


# --- slot policy: forbid, fail fast, bounded wait, private directory (tiers) ------------


def _hold(slot_dir: Path, name: str, who: bytes) -> int:
    slot_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(slot_dir / name, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)  # another process's job, as far as acquire can tell
    os.write(fd, who)
    return fd


def test_forbid_raises_before_touching_slots_even_without_a_limit(site, monkeypatch):
    slot_dir = site()
    monkeypatch.setenv(slots.POLICY_ENV, "forbid")
    for jobs in ("1", "0"):  # 0 is "no limit", which forbid still refuses
        monkeypatch.setenv(slots.ENV, jobs)
        with pytest.raises(slots.SlotForbiddenError, match="'openroad'.*'asic'.*forbid"):
            slots.acquire("openroad", pool="asic")
    assert not slot_dir.exists()


def test_failfast_names_the_holders(site, monkeypatch):
    slot_dir = site(vendor_jobs=1)
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    held = _hold(slot_dir, "slot-0", b"pid 4242 vivado since 10:00:00\n")
    try:
        t0 = time.monotonic()
        with pytest.raises(slots.SlotBusyError, match="pid 4242 vivado since 10:00:00"):
            slots.acquire("vivado", stream=io.StringIO())
        assert time.monotonic() - t0 < 1.0
    finally:
        os.close(held)


def test_wait_bound_raises_after_the_bound_and_heartbeats(site, monkeypatch):
    slot_dir = site(vendor_jobs=1)
    monkeypatch.setenv(slots.POLICY_ENV, "wait")
    monkeypatch.setenv(slots.WAIT_ENV, "0.5")
    monkeypatch.setattr(slots, "HEARTBEAT_S", 0.2)
    held = _hold(slot_dir, "slot-0", b"pid 4243 v++ link since 11:00:00\n")
    out = io.StringIO()
    try:
        t0 = time.monotonic()
        with pytest.raises(slots.SlotBusyError, match=r"held for .*pid 4243 v\+\+ link"):
            slots.acquire("vivado", stream=out, poll_s=0.05)
        assert 0.45 < time.monotonic() - t0 < 2.0
    finally:
        os.close(held)
    lines = out.getvalue().splitlines()
    assert "waits for a vendor slot" in lines[0]
    assert any("still waiting" in ln and "pid 4243" in ln for ln in lines[1:])
    # an explicit timeout_s wins over the environment
    with slots.vendor_slot("vivado", timeout_s=5.0) as s:
        assert s.fd is not None


def test_slots_dir_env_wins_over_the_site_key(site, monkeypatch, tmp_path):
    assert slots.slots_dir() == site()
    monkeypatch.setenv(slots.DIR_ENV, str(tmp_path / "private"))
    assert slots.slots_dir() == tmp_path / "private"
    monkeypatch.setenv(slots.ENV, "1")
    with slots.vendor_slot("x") as s:
        assert s.path == tmp_path / "private" / "slot-0"


def test_bad_policy_and_bound_are_refused(monkeypatch):
    monkeypatch.setenv(slots.POLICY_ENV, "sometimes")
    with pytest.raises(ValueError, match=slots.POLICY_ENV):
        slots.policy()
    monkeypatch.setenv(slots.POLICY_ENV, "wait")
    for bad in ("soon", "-1"):
        monkeypatch.setenv(slots.WAIT_ENV, bad)
        with pytest.raises(ValueError, match=slots.WAIT_ENV):
            slots.wait_bound()
    monkeypatch.delenv(slots.WAIT_ENV)
    assert slots.wait_bound() is None
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    assert slots.wait_bound() == 0.0


# --- the host's size and a process's own cap ---------------------------------------


def test_a_lower_cap_does_not_confine_a_process_to_the_busiest_slots(site, monkeypatch):
    """ASP_VENDOR_JOBS lowered by one builder (to run fewer jobs) used to shrink the set of
    slot files it tried to slot-0..N-1, the ones every process tries first: it queued on
    them while the host's other slots stood free."""
    slot_dir = site()  # the host: three slots (default)
    monkeypatch.setenv(slots.ENV, "1")
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    held = _hold(slot_dir, "slot-0", b"pid 4242 vivado since 10:00:00\n")
    try:
        with slots.vendor_slot("vivado", stream=io.StringIO()) as s:
            assert s.path.name == "slot-1"
    finally:
        os.close(held)


def test_a_higher_cap_does_not_raise_the_host_limit(site, monkeypatch):
    """A process asking for more jobs than the host has slots gets no slot of its own
    beyond the host's (it used to create slot-3, slot-4 ...)."""
    slot_dir = site(vendor_jobs=2)
    monkeypatch.setenv(slots.ENV, "4")
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    held = [_hold(slot_dir, f"slot-{i}", b"pid 4242 vivado since 10:00:00\n")
            for i in range(2)]
    try:
        with pytest.raises(slots.SlotBusyError, match="2 'vendor' slots"):
            slots.acquire("vivado", stream=io.StringIO())
        assert slots.limit() == 2 and slots.size() == 2
    finally:
        for fd in held:
            os.close(fd)
    assert sorted(p.name for p in slot_dir.iterdir()) == ["slot-0", "slot-1"]


def test_the_cap_bounds_the_threads_of_one_process(site, monkeypatch):
    """ASP_VENDOR_JOBS=1: one job of this process at a time, though the host has three."""
    site()
    monkeypatch.setenv(slots.ENV, "1")
    first = slots.acquire("vivado", stream=io.StringIO())
    got = threading.Event()
    out = io.StringIO()

    def second():
        with slots.vendor_slot("vivado", stream=out, poll_s=0.02):
            got.set()

    t = threading.Thread(target=second)
    t.start()
    time.sleep(0.3)
    assert not got.is_set() and slots.in_use() == 1
    assert "this process holds 1 of its 1" in out.getvalue()
    first.release()
    t.join(5)
    assert got.is_set()


def _child_after_fork(q) -> None:
    site_mod.load_site.cache_clear()
    try:
        s = slots.acquire("vivado", stream=io.StringIO())
        q.put("noop" if s.noop else s.path.name)
    except slots.SlotBusyError:
        q.put("busy")


def test_a_forked_child_does_not_ride_on_its_parents_slot(site, monkeypatch):
    """A child forked while its parent holds a slot inherited the parent's thread state
    and took a no-op slot: it ran its tool with no slot of its own."""
    site(vendor_jobs=1)
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    with slots.vendor_slot("vivado", stream=io.StringIO()):
        p = ctx.Process(target=_child_after_fork, args=(q,))
        p.start()
        p.join(10)
    assert q.get(timeout=5) == "busy"


# ── who holds a slot, the queue, jobs of several slots, steps, inheritance ──


def _start_link_like(slot_dir: str, out: str) -> None:
    """A process that takes a slot, hands it to a detached child and exits at once (what
    ``asp deploy build`` does with a link)."""
    import subprocess
    import sys

    site_mod.load_site.cache_clear()
    slot = slots.acquire("v++ link", stream=io.StringIO())
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"],
                             pass_fds=tuple(slot.fds), start_new_session=True)
    Path(out).write_text(str(child.pid))
    slot.detach(child.pid if os.environ.get("NAME_CHILD") else None)
    os._exit(0)


@pytest.mark.parametrize("name_child", [False, True])
def test_a_detached_links_holder_is_the_link_not_its_exited_parent(site, monkeypatch,
                                                                    tmp_path, name_child):
    """E-list (reproduced on the host 2026-11-24: slot-0 'pid 2856780 v++ link since
    06:45:05', slot-2 'pid 1531647 ...', both pids gone while their links ran): the slot
    named the parent. With the child's pid handed over, the line names the child; when
    it does not (an old caller), the message says the pid exited and who holds it now."""
    slot_dir = site(vendor_jobs=1)
    monkeypatch.setenv("NAME_CHILD", "1" if name_child else "")
    out = tmp_path / "child.pid"
    p = mp.get_context("fork").Process(target=_start_link_like, args=(str(slot_dir), str(out)))
    p.start()
    p.join(10)
    child = int(out.read_text())
    try:
        assert slots.in_use() == 1
        who = slots._holders([slot_dir / "slot-0"])
        assert len(who) == 1
        if name_child:
            assert who[0].startswith(f"pid {child} v++ link since ") and \
                f"started by pid {p.pid}" in who[0] and "exited" not in who[0]
        else:
            assert who[0].startswith(f"pid {p.pid} v++ link") and \
                f"pid {p.pid} has exited; the slot is held by pid {child}" in who[0]
        with pytest.raises(slots.SlotBusyError, match=f"pid {child}"):
            slots.acquire("vivado", stream=io.StringIO(), timeout_s=0.0)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, 9)


def test_a_released_slot_names_no_holder(site, monkeypatch):
    """A free slot's file kept its last holder's line, which messages then named."""
    monkeypatch.setattr(slots, "_alive", lambda pid: pid != 4242)  # not the host's table
    slot_dir = site(vendor_jobs=2)
    with slots.vendor_slot("vivado", stream=io.StringIO()):
        pass
    assert (slot_dir / "slot-0").read_text() == ""
    held = _hold(slot_dir, "slot-1", b"pid 4242 vivado since 10:00:00\n")
    try:
        (slot_dir / "slot-0").write_text("pid 1 stale since 00:00:00\n")  # free, stale
        assert slots._holders([slot_dir / "slot-0", slot_dir / "slot-1"], scan=False) == \
            ["pid 4242 vivado since 10:00:00 [pid 4242 has exited; the slot is held by a "
             "process it started (not readable here)]"]
    finally:
        os.close(held)


def _queued(log: str, name: str, poll: float, ready: str) -> None:
    site_mod.load_site.cache_clear()
    with slots.vendor_slot(name, stream=io.StringIO(), poll_s=poll):
        with open(log, "a") as f:
            f.write(f"{name} {time.monotonic()}\n")
        time.sleep(0.2)


def _hold_until(slot_dir: str, go: str) -> None:
    fd = _hold(Path(slot_dir), "slot-0", f"pid {os.getpid()} vivado since 10:00:00\n".encode())
    while not Path(go).exists():
        time.sleep(0.01)
    os.close(fd)
    os._exit(0)


def test_the_longest_waiter_gets_the_next_slot(site, tmp_path):
    """Fair queueing: a waiter that polls every 0.5 s and came first gets the freed slot
    before one that came later and polls every 10 ms (before: whoever polled first)."""
    slot_dir = site(vendor_jobs=1)
    slot_dir.mkdir(parents=True)
    log = tmp_path / "order.txt"
    go = tmp_path / "go"
    ctx = mp.get_context("fork")
    holder = ctx.Process(target=_hold_until, args=(str(slot_dir), str(go)))
    holder.start()  # another process: forked waiters must not inherit the held fd
    while not slots.in_use():
        time.sleep(0.01)
    slow = ctx.Process(target=_queued, args=(str(log), "first", 0.5, ""))
    slow.start()
    deadline = time.monotonic() + 10
    while not list((slot_dir / "queue").glob("vendor-*")) and time.monotonic() < deadline:
        time.sleep(0.02)
    fast = ctx.Process(target=_queued, args=(str(log), "second", 0.01, ""))
    fast.start()
    while len(list((slot_dir / "queue").glob("vendor-*"))) < 2 and \
            time.monotonic() < deadline:
        time.sleep(0.02)
    assert [n for n, _, _ in slots._queue(slot_dir / "queue", "vendor")][0].startswith(
        "vendor-")
    st = slots.status("vendor")["pools"]["vendor"]
    assert len(st["queue"]) == 2 and "first waits since" in st["queue"][0]
    go.write_text("")
    holder.join(10)
    for p in (slow, fast):
        p.join(20)
        assert p.exitcode == 0
    order = [ln.split()[0] for ln in log.read_text().splitlines()]
    assert order == ["first", "second"]
    assert not list((slot_dir / "queue").glob("vendor-*"))  # tickets removed


def test_a_crashed_waiters_ticket_does_not_block_the_queue(site):
    slot_dir = site(vendor_jobs=1)
    (slot_dir / "queue").mkdir(parents=True)
    (slot_dir / "queue" / "vendor-00000000000000000001-1-00001-n1").write_text("dead\n")
    with slots.vendor_slot("vivado", stream=io.StringIO(), timeout_s=1.0) as s:
        assert s.fd is not None
    assert not list((slot_dir / "queue").iterdir())


def test_a_job_of_several_slots_takes_them_together(site, monkeypatch):
    """``slots=n``: a multi-process job (a ``tapa -j 8`` run) takes n slots at once, all
    or none, and says how many processes it runs."""
    slot_dir = site(vendor_jobs=3)
    with slots.vendor_slot("tapa -j 8", slots=2, procs=8, stream=io.StringIO()) as s:
        assert len(s.fds) == 2 and slots.in_use() == 2
        lines = sorted(p.read_text().strip() for p in slot_dir.glob("slot-*") if
                       p.read_text().strip())
        assert lines[0].endswith("procs 8 slots 1/2") and lines[1].endswith("procs 8 slots 2/2")
        with pytest.raises(slots.SlotBusyError, match="fewer than 2"):
            # another process's 2-slot job: one slot free is not enough (a fork: this
            # process's own cap is the host's 3)
            held = [_hold(slot_dir, "slot-2", b"pid 4242 x since 10:00:00\n")]
            try:
                slots._counts.clear()
                slots._held().clear()
                slots.acquire("other", slots=2, stream=io.StringIO(), timeout_s=0.0)
            finally:
                for fd in held:
                    os.close(fd)
    out = io.StringIO()
    with slots.vendor_slot("huge", slots=9, stream=out) as s:
        assert len(s.fds) == 3 and "takes 3" in out.getvalue()


def test_the_steps_of_one_job_keep_its_slot_and_hand_it_to_the_link(site, monkeypatch):
    """``asp deploy build`` holds one slot from packaging to the link: the packaging's
    request is a no-op inside it, and :func:`handoff` gives the link that same slot (no
    other job can take it between the steps)."""
    import subprocess
    import sys

    slot_dir = site(vendor_jobs=1)

    @slots.holding("asp deploy build")
    def build() -> int:
        with slots.vendor_slot("vivado") as pkg:
            assert pkg.fd is None  # packaging: inside the job's slot
        link = slots.handoff("v++ link")
        assert link.fds and link.tool == "asp deploy build, then v++ link"
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"],
                                 pass_fds=tuple(link.fds))
        link.detach(child.pid)
        return child.pid

    pid = build()
    assert slots.in_use() == 1  # the link holds it after the job returned
    assert (slot_dir / "slot-0").read_text().startswith(
        f"pid {pid} asp deploy build, then v++ link since ")
    os.waitpid(pid, 0)
    assert slots.in_use() == 0


def test_an_inherited_pool_is_not_taken_again(site, monkeypatch):
    site(vendor_jobs=1)
    monkeypatch.setenv(slots.INHERITED_ENV, "vendor")
    with slots.vendor_slot("vivado") as s:
        assert s.fd is None and slots.in_use() == 0
    with slots.vendor_slot("openroad", pool="asic") as s:
        assert s.fd is not None


def test_asp_slots_run_holds_a_slot_around_a_command(site, tmp_path):
    import sys

    site(vendor_jobs=1)
    probe = tmp_path / "probe.txt"
    pkg = str(Path(slots.__file__).parents[2])
    code = (f"import os, sys; sys.path.insert(0, {pkg!r}); "
            "from agentsparse.hwtools import slots; "
            f"open({str(probe)!r}, 'w').write(os.environ.get('ASP_SLOT_INHERITED', '') + ' ' + "
            "str(slots.in_use()))")
    rc = slots.run_command([sys.executable, "-c", code], slots=1, procs=8, name="tapa -j 8")
    assert rc == 0 and probe.read_text() == "vendor 1"
    assert slots.in_use() == 0


def test_asp_slots_run_returns_the_commands_own_exit_code_and_kills_its_leftovers(
        site, tmp_path):
    """A flow script that exits 124 itself is not asp's timeout; a process it left running
    in its group outlived asp slots run (an orphaned simulator)."""
    import sys
    import time
    import uuid

    site(vendor_jobs=1)
    token = f"asp-slots-{uuid.uuid4().hex}"
    script = tmp_path / "flow.sh"
    script.write_text(f'#!/bin/sh\n"{sys.executable}" -c "import time; time.sleep(300)" '
                      f"{token} >/dev/null 2>&1 </dev/null &\nexit 124\n")
    script.chmod(0o755)
    assert slots.run_command([str(script)], name="flow") == 124

    def alive() -> list[int]:
        out = []
        for d in Path("/proc").iterdir():
            try:
                if d.name.isdigit() and token.encode() in (d / "cmdline").read_bytes() \
                        and b"Z" not in (d / "stat").read_bytes().split(b") ")[1][:1]:
                    out.append(int(d.name))
            except OSError:
                continue
        return out

    end = time.monotonic() + 5
    while alive() and time.monotonic() < end:
        time.sleep(0.2)
    left = alive()
    for pid in left:
        os.kill(pid, 9)
    assert left == []


def test_launch_detach_returns_the_jobs_own_pid(tmp_path):
    """``setsid`` in a new session forks, so the pid ``launch.detach`` returned (and
    ``link_pid.txt`` kept) had exited at once; it is now the job's ``timeout``."""
    from agentsparse.hwtools import launch

    script = tmp_path / "job.sh"
    script.write_text("#!/bin/sh\nsleep 2\n")
    script.chmod(0o755)
    pid = launch.detach("job", script, cwd=tmp_path, timeout=30)
    assert pid is not None
    time.sleep(0.5)
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        assert str(script).encode() in cmd  # alive, and the job (not a zombie)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, 9)


def test_asp_slots_lists_holders_and_runs_a_command(site, capsys):
    from agentsparse import cli

    slot_dir = site(vendor_jobs=2)
    held = _hold(slot_dir, "slot-1", f"pid {os.getpid()} vivado since 10:00:00\n".encode())
    try:
        assert cli.main(["slots", "--pool", "vendor"]) == 0
        out = capsys.readouterr().out
        assert "vendor: 2 slots, 1 free, 0 waiting" in out
        assert f"held: pid {os.getpid()} vivado since 10:00:00" in out
        assert cli.main(["slots", "run", "--procs", "4", "--", "true"]) == 0
        assert cli.main(["slots", "run", "--", "false"]) == 1
    finally:
        os.close(held)


# ── memory admission (a link killed by the OOM killer) ──────────────────────────────────

G = slots.GB


@pytest.fixture
def memory(monkeypatch):
    """The host's memory as the test says (bytes), and every holder's process tree using
    ``rss`` bytes; the suite's ``ASP_SLOT_MEM_GB=0`` is lifted."""
    monkeypatch.delenv(slots.MEM_ENV, raising=False)
    state = {"total": 128 * G, "avail": 100 * G, "rss": 0}
    monkeypatch.setattr(slots, "meminfo", lambda: {"MemTotal": state["total"],
                                                  "MemAvailable": state["avail"]})
    monkeypatch.setattr(slots, "tree_rss", lambda pid, table=None: state["rss"])
    return state


def test_job_kinds_and_their_memory(site, monkeypatch):
    monkeypatch.delenv(slots.MEM_ENV, raising=False)
    assert slots.job_kind("v++ link") == "link"
    assert slots.job_kind("asp deploy build") == "link"
    assert slots.job_kind("vitis_hls csim", "light") == "hls"
    assert slots.job_kind("tapa -j 8") == "hls"
    assert slots.job_kind("vivado") == "synth"
    assert slots.job_kind("openroad", "asic") == "asic"
    assert slots.mem_need("v++ link") == (32.0, "link")
    assert slots.mem_need("tapa", procs=8) == (32.0, "hls")  # per process
    assert slots.mem_need("v++ link", procs=8) == (32.0, "link")  # not per process
    site(slot_mem_gb={"link": 40, "hls": 2})
    assert slots.mem_need("v++ link") == (40.0, "link")
    assert slots.mem_need("vivado", kind="impl") == (16.0, "impl")  # the default kept
    assert slots.mem_need("vivado", mem_gb=3) == (3.0, "synth")
    monkeypatch.setenv(slots.MEM_ENV, "0")
    assert slots.mem_need("v++ link") == (0.0, "link")
    monkeypatch.setenv(slots.MEM_ENV, "-1")
    with pytest.raises(ValueError):
        slots.mem_need("v++ link")


def test_the_holder_line_declares_the_memory_once(site, memory):
    slot_dir = site(vendor_jobs=3)
    with slots.vendor_slot("v++ link", kind="link", slots=2):
        lines = sorted((slot_dir / f"slot-{i}").read_text() for i in range(2))
    assert sum("mem 32G link" in ln for ln in lines) == 1  # counted once for the job


def test_a_slot_waits_for_the_memory_its_job_declares(site, memory, monkeypatch):
    site(vendor_jobs=3)
    memory["avail"] = 20 * G
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    with pytest.raises(slots.SlotBusyError) as e:
        slots.acquire("v++ link", kind="link", stream=io.StringIO())
    assert "memory is short: needs 32 GB and a margin of 8 GB" in str(e.value)
    assert "20.0 GB available" in str(e.value)
    slots.acquire("vivado", kind="synth", stream=io.StringIO()).release()  # 8 + 8 GB fit
    memory["avail"] = 40 * G
    slots.acquire("v++ link", kind="link", stream=io.StringIO()).release()


def test_what_holders_are_still_owed_is_not_free(site, memory, monkeypatch):
    """A link that declared 32 GB and uses 12 so far will take 20 more: a second job
    counts the 20 as taken although MemAvailable still shows them."""
    slot_dir = site(vendor_jobs=3)
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    held = _hold(slot_dir, "slot-0",
                 f"pid {os.getpid()} v++ link since 10:00:00 mem 32G link\n".encode())
    try:
        memory["avail"], memory["rss"] = 30 * G, 12 * G
        with pytest.raises(slots.SlotBusyError) as e:  # 30 - 20 owed = 10 < 16
            slots.acquire("vivado", kind="impl", stream=io.StringIO())
        assert "less 20.0 GB the holders are still owed" in str(e.value)
        memory["rss"] = 33 * G  # it has grown past its declaration: owes nothing
        slots.acquire("vivado", kind="impl", stream=io.StringIO()).release()
        st = slots.status("vendor")["memory"]
        assert st["owed_gb"] == 0 and st["holders"][0]["kind"] == "link"
    finally:
        os.close(held)


def test_a_waiter_starts_when_the_memory_frees(site, memory):
    site(vendor_jobs=2)
    memory["avail"] = 10 * G
    out = io.StringIO()
    threading.Timer(0.3, lambda: memory.__setitem__("avail", 64 * G)).start()
    t0 = time.monotonic()
    slot = slots.acquire("v++ link", kind="link", stream=out, poll_s=0.02, timeout_s=10)
    slot.release()
    assert time.monotonic() - t0 >= 0.25
    assert "waits for a vendor slot: memory: needs 32 GB" in out.getvalue()


def test_a_job_waiting_for_memory_keeps_its_place(site, memory, monkeypatch):
    """A small job arriving behind a link that waits for memory waits too (a large job is
    not starved by small ones), and goes once the link has started."""
    site(vendor_jobs=3)
    memory["avail"] = 20 * G
    got: dict[str, float] = {}

    def big():
        s = slots.acquire("v++ link", kind="link", stream=io.StringIO(), poll_s=0.02,
                          timeout_s=10)
        got["big"] = time.monotonic()
        time.sleep(0.2)
        s.release()

    t = threading.Thread(target=big)
    t.start()
    time.sleep(0.2)  # the link has its ticket
    with pytest.raises(slots.SlotBusyError):  # slots free, memory enough for it: it waits
        slots.acquire("vivado", kind="synth", stream=io.StringIO(), poll_s=0.02,
                      timeout_s=0.3)
    # room for the link and the margin (32 + 8), not for both jobs (32 + 8 + 8): the link
    # goes first, the small job once the link's slot (and its declaration) is gone
    memory["avail"] = 43 * G
    s = slots.acquire("vivado", kind="synth", stream=io.StringIO(), poll_s=0.02, timeout_s=10)
    got["small"] = time.monotonic()
    s.release()
    t.join(10)
    assert got["small"] - got["big"] >= 0.15


def test_a_need_above_the_host_is_capped(site, memory):
    site(vendor_jobs=1)
    memory["total"], memory["avail"] = 64 * G, 60 * G
    out = io.StringIO()
    slots.acquire("v++ link", mem_gb=500, stream=out).release()
    assert "declares 500 GB; the host has 64 GB: it waits for 58 GB" in out.getvalue()


def test_asp_slots_shows_the_memory(site, memory, capsys):
    from agentsparse import cli

    site(vendor_jobs=1)
    assert cli.main(["slots"]) == 0
    out = capsys.readouterr().out
    assert "memory: 100 of 128 GB available, 0 GB still owed" in out and "link 32" in out


def test_a_grant_leaves_a_margin_for_jobs_outside_the_slots(site, memory, monkeypatch):
    """2026-11-25: a yosys process outside the slots grew beside a link granted with the
    host nearly full, and the OOM killer took the link. A grant leaves a margin
    (site ``slot_mem_margin_gb``) above the job's own need for such load."""
    site(vendor_jobs=3)
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    memory["avail"] = 32 * G  # exactly the link's need: no room for anything else
    with pytest.raises(slots.SlotBusyError) as e:
        slots.acquire("v++ link", kind="link", stream=io.StringIO())
    assert ("needs 32 GB and a margin of 8 GB for jobs outside the slots (site "
            "slot_mem_margin_gb; 0 turns it off); 32.0 GB available" in str(e.value))
    memory["avail"] = 40 * G
    slots.acquire("v++ link", kind="link", stream=io.StringIO()).release()
    site(vendor_jobs=3, slot_mem_margin_gb=20)
    with pytest.raises(slots.SlotBusyError):
        slots.acquire("v++ link", kind="link", stream=io.StringIO())
    site(vendor_jobs=3, slot_mem_margin_gb=0)  # the margin off: the need alone
    memory["avail"] = 32 * G
    slots.acquire("v++ link", kind="link", stream=io.StringIO()).release()
    site(vendor_jobs=3, slot_mem_margin_gb="lots")
    with pytest.raises(ValueError, match="slot_mem_margin_gb"):
        slots.acquire("v++ link", kind="link", stream=io.StringIO())


def test_a_waiter_for_the_margin_says_so(site, memory):
    """Under ``wait`` the job waits for the margin too, with a message that says why."""
    site(vendor_jobs=2)
    memory["avail"] = 36 * G  # the need fits, the need and the margin do not
    out = io.StringIO()
    threading.Timer(0.3, lambda: memory.__setitem__("avail", 64 * G)).start()
    slots.acquire("v++ link", kind="link", stream=out, poll_s=0.02, timeout_s=10).release()
    assert ("waits for a vendor slot: memory: needs 32 GB and a margin of 8 GB"
            in out.getvalue())


def test_the_margin_never_asks_for_more_than_the_host_can_give(site, memory):
    """A need capped at 90 % of the host is not raised past it again by the margin."""
    site(vendor_jobs=1)
    memory["total"], memory["avail"] = 64 * G, 60 * G
    slots.acquire("v++ link", mem_gb=500, stream=io.StringIO(), timeout_s=0.2).release()


def test_asp_slots_shows_each_holders_declaration_and_the_margin(site, memory, capsys):
    from agentsparse import cli

    slot_dir = site(vendor_jobs=2)
    held = _hold(slot_dir, "slot-0",
                 f"pid {os.getpid()} v++ link since 10:00:00 mem 32G link\n".encode())
    try:
        memory["rss"] = 12 * G
        assert cli.main(["slots"]) == 0
        out = capsys.readouterr().out
        st = slots.status()["memory"]
    finally:
        os.close(held)
    assert "a margin of 8 GB for jobs outside the slots" in out
    assert (f"pid {os.getpid()}: link, declared 32 GB, uses 12.0 GB, still owed 20.0 GB"
            in out)
    assert st["margin_gb"] == 8.0 and st["holders"][0]["mem_gb"] == 32.0


def test_the_real_proc_table_measures_this_process():
    assert slots.tree_rss(os.getpid()) > 1 << 20
    assert slots.meminfo()["MemTotal"] > 0


@pytest.mark.parametrize("total, avail, kind, need", [(16, 12, "synth", 8),
                                                      (24, 20, "impl", 16)])
def test_a_small_host_still_grants_what_fitted_before_the_margin(site, memory, monkeypatch,
                                                                 total, avail, kind, need):
    """On a 16 or 24 GB host the 8 GB margin raised a job that fitted to a
    figure MemAvailable rarely reaches: an endless wait. The default margin scales with the
    host (at most 10 %), and need + margin never asks more than an idle host offers."""
    site(vendor_jobs=2)
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    memory["total"], memory["avail"] = total * G, avail * G
    slots.acquire("vivado", kind=kind, stream=io.StringIO()).release()
    assert slots.mem_need("vivado", kind=kind)[0] == need
    # an explicit margin is the site's, still never past what an idle host offers
    site(vendor_jobs=2, slot_mem_margin_gb=8)
    ok, why = slots.mem_admit(need, slots.slots_dir())
    want = min(need + 8, max(need, slots.IDLE_SHARE * total))
    assert ok == (avail >= want), why


def test_the_margin_message_says_how_to_turn_it_off(site, memory, monkeypatch):
    site(vendor_jobs=1)
    monkeypatch.setenv(slots.POLICY_ENV, "failfast")
    memory["avail"] = 36 * G
    with pytest.raises(slots.SlotBusyError) as e:
        slots.acquire("v++ link", kind="link", stream=io.StringIO())
    assert "site slot_mem_margin_gb; 0 turns it off" in str(e.value)


def test_a_bad_margin_in_the_site_file_does_not_break_asp_slots(site, memory, capsys):
    from agentsparse import cli

    site(vendor_jobs=1, slot_mem_margin_gb="lots")
    assert cli.main(["slots"]) == 0
    assert "slot_mem_margin_gb must be a number" in capsys.readouterr().out
