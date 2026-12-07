"""The card backend and the multi-unit kernel without a card (``runtime/card.py``,
``runtime/multi.py``, ``runtime/__init__.py``).

The card is replaced at the XRT boundary ``card.py`` calls, nothing above it: the shim's
``Device`` (load, CU, buffer allocation) and the raw entry points of ``_bindings()``
(``xclRegRead`` / ``xclRegWrite``, ``xrtBOMap``, ``xrtBOSync``). Its registers are the
operator register map's model (``harness/operator/model/csr.py``, ``RegisterFile``); a
START runs the call as ``op_passthrough`` does it (the stream's bytes to the output region,
RESULT = those bytes) whichever unit ``UNIT_SEL`` names, and records that ``UNIT_SEL``. The
card lock is a real ``flock`` on a file of the test's own; whether the runtime still holds
it is asked of the kernel with a second open file description, as another process would.

A load of the xclbin the card already holds is skipped, as XRT skips a load of the UUID it
holds: registers, the call count and a running call stay. A call takes time as the shell's
control does it (``model/shell.py::control``), counted
in STATUS reads: it runs (BUSY, the count not advanced), then drains (the count advanced,
BUSY still set, the output not yet in memory: it lands when BUSY falls); a START while
busy is ignored. ``stall_next = n`` makes the next call read half its input at START and
the rest n STATUS reads later (a call that outlives its timeout). A bitstream built with
soft reset (``build.json`` ``"soft_reset"``) ends a running call at a SOFT_RESET write
(the count advances, nothing more is written); without it the write is dropped.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.operator import engines as op_engines
from agentsparse.harness.operator import units as op_units
from agentsparse.harness.operator.model import config, csr
from agentsparse.runtime import card as rcard
from agentsparse.runtime.session import RuntimeCallError, teardown

PC_BYTES = 256 << 20  # one HBM pseudo-channel


# -- the fake card ------------------------------------------------------------------------


class FakeBO:
    def __init__(self, card: FakeCard, size: int, address: int) -> None:
        self.card, self.size, self.address = card, size, address
        self.mem = (ctypes.c_uint8 * size)()
        self.handle = card.next_handle()
        self.freed = False

    def free(self) -> None:
        if self.handle in self.card.fail_free:
            raise RuntimeCallError(f"xrtBOFree failed on BO {self.handle} (fake)")
        self.freed = True
        self.card.bos.pop(self.handle, None)


class FakeCard:
    """One card: what a process sees through XRT (module doc)."""

    def __init__(self) -> None:
        self.loaded: list[str] = []  # xclbin loads asked for, in order
        self.holds: str | None = None  # the xclbin the card holds (a load of it is skipped)
        self.bos: dict[int, FakeBO] = {}
        self.starts: list[dict[str, int]] = []  # the configuration at each START
        self.syncs: list[tuple[int, int, int]] = []  # (handle, size, offset)
        self.fail_free: set[int] = set()  # BO handles whose free raises
        self.fail_close = False  # the device's close raises (after closing)
        self.devices_open = 0
        self._handle = 100
        self._next: dict[int, int] = {}  # bank index -> next free offset
        self.rf: csr.RegisterFile | None = None
        self.eng: op_engines.RegisterBank | None = None  # an engine array's bank
        self.calls = 0
        self.result = 0
        # call timing in STATUS reads (module doc): running, then draining
        self.run_reads, self.drain_reads = 1, 2
        self.stall_next: int | None = None  # the next call stalls this many reads
        self.short_result = 0  # bytes RESULT falls short of the output (a short call)
        self.active: dict | None = None  # the call in progress
        self.ignored = 0  # STARTs written while busy (dropped by the shell)
        self.soft = False  # the loaded bitstream has op_soft_reset
        self.soft_resets = 0
        self.soft_reset_stuck = False  # a SOFT_RESET that never brings the shell idle
        self.status_reads = 0

    def next_handle(self) -> int:
        self._handle += 1
        return self._handle

    # the register file, as the kernel answers
    def reg_read(self, xcl: int, ip: int, offset: int, wordp: object) -> int:
        assert self.rf is not None, "register read before a bitstream is loaded"
        if self.eng is not None and offset >= op_engines.ENG_INFO:
            wordp._obj.value = self.eng.read(offset)  # type: ignore[attr-defined]
            return 0
        status = csr.DRAIN_IDLE | csr.FEED_IDLE
        if offset == csr.STATUS:
            self.status_reads += 1
            self._advance()
            a = self.active
            if a is not None:
                status = csr.FEED_IDLE | csr.BUSY | (
                    csr.RUNNING if a["phase"] == "run" else 0)
        wordp._obj.value = self.rf.read(offset, status=status,  # type: ignore[attr-defined]
                                        calls=self.calls, result=self.result)
        return 0

    def reg_write(self, xcl: int, ip: int, offset: int, value: int) -> int:
        assert self.rf is not None
        if offset == csr.CTRL and value & 1:
            if self.active is not None:
                self.ignored += 1  # op_control: start = csr_start && !busy_q
            else:
                self._start()
        if offset == csr.SOFT_RESET and value & 1 and self.soft:
            self._soft_reset()
        self.rf.write(offset, value)
        return 0

    def _start(self) -> None:
        r = self.rf.regs  # type: ignore[union-attr]
        src = r[csr.opnd_base(0)] | r[csr.opnd_base(0) + 4] << 32
        dst = r[csr.OUT_BASE] | r[csr.OUT_BASE + 4] << 32
        n = r[csr.FRAMES] * r[csr.FRAME_BYTES]
        cap = r[csr.OUT_BYTES]
        self.starts.append({"unit_sel": r[csr.UNIT_SEL], "frames": r[csr.FRAMES],
                            "out_bytes": cap})
        stall, self.stall_next = self.stall_next, None
        got = self.view(src, n)[:n // 2 if stall else n].copy()  # read at the start
        self.active = {"src": src, "dst": dst, "n": n, "cap": cap, "got": got,
                       "phase": "run", "left": self.run_reads if stall is None else stall,
                       "stalled": stall is not None}

    def _advance(self) -> None:
        """One STATUS read of time for the call in progress."""
        a = self.active
        if a is None:
            return
        if a["left"] > 0:
            a["left"] -= 1
            return
        if a["phase"] == "run":  # the unit's done: the count advances, the drain goes on
            if a["stalled"]:  # the rest of the input, as memory holds it now
                a["got"] = np.concatenate([a["got"], self.view(a["src"], a["n"])[a["n"] // 2:]])
            self.calls += 1
            self.result = a["n"] - self.short_result
            a["phase"], a["left"] = "drain", self.drain_reads
            return
        keep = min(a["n"], a["cap"])  # op_out_gate: beats beyond OUT_BYTES are dropped
        self.view(a["dst"], keep)[:] = a["got"][:keep]
        self.active = None

    def _soft_reset(self) -> None:
        self.soft_resets += 1
        if self.soft_reset_stuck or self.active is None:
            return
        if self.active["phase"] == "run":  # op_soft_reset ends the call with done
            self.calls += 1
        self.active = None

    def view(self, address: int, n: int) -> np.ndarray:
        for bo in self.bos.values():
            if bo.address <= address and address + n <= bo.address + bo.size:
                off = address - bo.address
                return np.frombuffer(bo.mem, dtype=np.uint8)[off:off + n]
        raise AssertionError(f"no buffer holds [{address:#x}, +{n})")

    # the raw entry points (card._bind_fast_paths sets restype/argtypes on them)
    def bindings(self) -> SimpleNamespace:
        def xrt_bo_sync(handle: int, direction: int, size: int, offset: int) -> int:
            bo = self.bos[handle]
            assert offset >= 0 and size >= 0 and offset + size <= bo.size, (size, offset)
            self.syncs.append((handle, size, offset))
            return 0

        def xrt_bo_map(handle: int) -> int:
            return ctypes.addressof(self.bos[handle].mem)

        def reg_read(*a: object) -> int:
            return self.reg_read(*a)  # type: ignore[arg-type]

        def reg_write(*a: object) -> int:
            return self.reg_write(*a)  # type: ignore[arg-type]

        return SimpleNamespace(
            libcoreutil=SimpleNamespace(xrtBOSync=xrt_bo_sync, xrtBOMap=xrt_bo_map),
            libcore=SimpleNamespace(xclRegRead=reg_read, xclRegWrite=reg_write),
            xclBOSyncDirection=SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE=0,
                                               XCL_BO_SYNC_BO_FROM_DEVICE=1))

    def device_class(self) -> type:
        card = self

        class Device:
            def __init__(self, index: int = 0) -> None:
                self.index, self.ip = index, 7
                card.devices_open += 1

            def load_xclbin(self, path: object) -> bytes:
                p = Path(str(path))
                card.loaded.append(str(p.resolve()))
                if card.holds == str(p.resolve()):  # XRT skips a load of the UUID it holds:
                    return b""  # the kernel keeps its state, a hung call included
                card.holds = str(p.resolve())
                build = json.loads(p.with_name("build.json").read_text())
                card.rf = csr.RegisterFile(config.params(None), len(build["units"]))
                eng = build.get("engines") or {}
                card.eng = (op_engines.RegisterBank(eng["n"], build["units"].index(eng["unit"]))
                            if eng else None)
                card.calls = card.result = 0
                card.active = None
                card.soft = bool(build.get("soft_reset"))
                return b""

            def open_cu(self, name: str) -> None:
                pass

            def _xcl(self) -> int:
                return 1

            def alloc(self, size: int, bank: int) -> FakeBO:
                off = card._next.get(bank, 0)
                card._next[bank] = off + size
                bo = FakeBO(card, size, bank * PC_BYTES + off)
                card.bos[bo.handle] = bo
                return bo

            def close(self) -> None:
                card.devices_open -= 1
                if card.fail_close:
                    raise RuntimeCallError("xrtDeviceClose failed (fake)")

        return Device


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The fake card in place of XRT, a private lock file, no card lock held by a parent,
    and no card left open by an earlier test."""
    c = FakeCard()
    monkeypatch.setattr(rcard, "xrt_shim", SimpleNamespace(Device=c.device_class(),
                                                           _bindings=c.bindings))
    monkeypatch.setattr(rcard._Card, "_open", {})
    monkeypatch.setenv("XILINX_XRT", str(tmp_path / "no-xrt"))
    monkeypatch.setenv("ASP_CARD_COMPAT", "0")  # no xclbinutil, no xbutil
    monkeypatch.delenv(rcard.LOCK_ENV, raising=False)
    monkeypatch.delenv(rcard.XCLBIN_ENV, raising=False)
    c.lock = tmp_path / "card.lock"  # type: ignore[attr-defined]
    return c


def bitstream(d: Path, units: list[str], **build: object) -> Path:
    """A built kernel's files as ``asp deploy build`` leaves them: the xclbin, its
    ``build.json`` and the memory topology beside it (HBM[0..31], all connected)."""
    d.mkdir(parents=True, exist_ok=True)
    x = d / "op_krnl.xclbin"
    x.write_bytes(b"xclbin2\0")
    (d / "build.json").write_text(json.dumps({"name": "op_krnl", "units": units, **build}))
    topo = {f"HBM[{k}]": {"index": k, "base": k * PC_BYTES, "size": PC_BYTES, "used": True,
                          "type": "MEM_HBM"} for k in range(32)}
    (d / "op_krnl.memory.json").write_text(json.dumps(topo))
    return x


def lock_is_free(path: Path) -> bool:
    """Whether another open file description can take the flock now."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def card_opts(fake, **kw):
    return {"lock_path": str(fake.lock), "lock_timeout_s": 2.0, **kw}


# -- runtime/card.py ----------------------------------------------------------------------


def test_the_fake_card_runs_a_call_under_the_lock(fake, tmp_path):
    """The fake's own check: a passthrough call round-trips its bytes, the lock is held
    while the session is open and free after."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    data = np.arange(4 * 32, dtype=np.int8).reshape(4, 32)
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        assert not lock_is_free(fake.lock)
        y = s.call(data)
    assert np.array_equal(y, data)
    assert fake.starts == [{"unit_sel": 0, "frames": 4, "out_bytes": 4 * 32}]
    assert lock_is_free(fake.lock) and fake.devices_open == 0 and not fake.bos


def test_a_second_bitstream_on_the_same_card_is_refused_at_once(fake, tmp_path):
    """One process, card 0 open with bitstream A: opening bitstream B on card 0 would load
    B over A's live sessions, and the second lock attempt waits on the process's own
    flock (a new open file description) for ``lock_timeout_s``. It is refused at once,
    naming A; once A is closed, B opens."""
    a = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    b = bitstream(tmp_path / "b", ["op_passthrough", "op_dense_small"])
    sa = runtime.open("card", "op_passthrough", xclbin=str(a), **card_opts(fake))
    t0 = time.monotonic()
    with pytest.raises(RuntimeCallError, match="already open") as e:
        runtime.open("card", "op_passthrough", xclbin=str(b), **card_opts(fake))
    assert time.monotonic() - t0 < 0.5
    assert str(a.resolve()) in str(e.value)
    assert fake.loaded == [str(a.resolve())]  # B never reached the card
    sa2 = runtime.open("card", "op_dense_small", xclbin=str(a), **card_opts(fake))  # same A
    sa.close()
    sa2.close()
    assert lock_is_free(fake.lock)
    with runtime.open("card", "op_passthrough", xclbin=str(b), **card_opts(fake)):
        assert fake.loaded == [str(a.resolve()), str(b.resolve())]
        assert not lock_is_free(fake.lock)
    assert lock_is_free(fake.lock)


def test_another_card_index_is_not_refused(fake, tmp_path, monkeypatch):
    """Another card of the process is refused only for its lock: without the lock (or,
    on a host without a workspace lock, with another lock file) it opens. On a host with a
    workspace lock both named locks come with it (``card_locks``), so the second card is
    refused at once, naming the workspace lock."""
    a = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    b = bitstream(tmp_path / "b", ["op_passthrough", "op_dense_small"])
    with runtime.open("card", "op_passthrough", xclbin=str(a), lock=False), \
            runtime.open("card", "op_passthrough", xclbin=str(b), card=1, lock=False):
        assert len(rcard._Card._open) == 2
    other = tmp_path / "other.lock"
    ws = tmp_path / "ws.lock"
    monkeypatch.setattr(rcard, "workspace_lock", lambda: str(ws))
    with runtime.open("card", "op_passthrough", xclbin=str(a), **card_opts(fake)):
        assert not lock_is_free(ws) and not lock_is_free(fake.lock)
        with pytest.raises(RuntimeCallError, match="already held by this process") as e:
            runtime.open("card", "op_passthrough", xclbin=str(b), card=1,
                         **card_opts(fake, lock_path=str(other)))
        assert str(ws.resolve()) in str(e.value) and lock_is_free(other)
    monkeypatch.setattr(rcard, "workspace_lock", lambda: None)  # a host without one
    with runtime.open("card", "op_passthrough", xclbin=str(a), **card_opts(fake)), \
            runtime.open("card", "op_passthrough", xclbin=str(b), card=1,
                         **card_opts(fake, lock_path=str(other))):
        assert not lock_is_free(fake.lock) and not lock_is_free(other)
    assert lock_is_free(fake.lock) and lock_is_free(other) and lock_is_free(ws)


def test_another_card_on_the_lock_this_process_holds_is_refused_at_once(fake, tmp_path):
    """Card 0 open with the lock on; card 1 in the same process would take the same lock
    file (one per workspace) and wait on the process's own lock for ``lock_timeout_s``.
    It is refused at once, naming the lock and the card holding it; the path is compared
    after resolving links."""
    a = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    b = bitstream(tmp_path / "b", ["op_passthrough", "op_dense_small"])
    link = tmp_path / "link.lock"
    fake.lock.touch()
    link.symlink_to(fake.lock)
    with runtime.open("card", "op_passthrough", xclbin=str(a), **card_opts(fake)):
        t0 = time.monotonic()
        with pytest.raises(RuntimeCallError, match="already held by this process") as e:
            runtime.open("card", "op_passthrough", xclbin=str(b), card=1,
                         **card_opts(fake, lock_path=str(link)))
        assert time.monotonic() - t0 < 0.5
        assert "card 0" in str(e.value) and str(fake.lock.resolve()) in str(e.value)
        assert fake.loaded == [str(a.resolve())]
    assert lock_is_free(fake.lock)


# Another process on a lock file: holds it until its stdin closes ("hold"), or tries it
# once and exits 1 when it is held ("try"). The workspace rule's shell user, `flock W ...`.
_OTHER = ("import fcntl, os, sys\n"
          "fd = os.open(sys.argv[2], os.O_RDWR | os.O_CREAT, 0o664)\n"
          "if sys.argv[1] == 'try':\n"
          "    try:\n"
          "        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
          "    except BlockingIOError:\n"
          "        sys.exit(1)\n"
          "    sys.exit(0)\n"
          "fcntl.flock(fd, fcntl.LOCK_EX)\n"
          "print('held', flush=True)\n"
          "sys.stdin.read()\n")


class _Other:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> _Other:
        self.proc = subprocess.Popen([sys.executable, "-c", _OTHER, "hold", str(self.path)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.proc.stdout.readline() == "held\n"
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.stdin.close()
        self.proc.wait(30)


def _other_can_take(path: Path) -> bool:
    return subprocess.run([sys.executable, "-c", _OTHER, "try", str(path)]).returncode == 0


def test_a_session_with_a_named_lock_takes_the_workspace_lock_first(fake, tmp_path,
                                                                     monkeypatch):
    """On a host with a workspace lock W, a session given another lock
    file F took F alone and ran beside W's users. Two processes: a workspace user holding W
    keeps the session out (it never reaches the card), and a session open under F keeps
    a workspace user out."""
    w = tmp_path / "workspace.lock"
    monkeypatch.setenv(rcard.CARD_LOCK_ENV, str(w))
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    opts = card_opts(fake, lock_timeout_s=0.6)
    with _Other(w):
        with pytest.raises(RuntimeCallError, match="still held") as e:
            runtime.open("card", "op_passthrough", xclbin=str(x), **opts)
        assert str(w) in str(e.value) and fake.loaded == [] and lock_is_free(fake.lock)
    with runtime.open("card", "op_passthrough", xclbin=str(x), **opts):
        assert not _other_can_take(w) and not _other_can_take(fake.lock)
    assert _other_can_take(w) and _other_can_take(fake.lock)


def test_a_session_with_a_named_lock_on_a_host_without_a_workspace_lock(fake, tmp_path,
                                                                        monkeypatch):
    """As before 2026-11-26: the named lock alone, which still excludes its own users."""
    monkeypatch.setattr(rcard, "workspace_lock", lambda: None)
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    opts = card_opts(fake, lock_timeout_s=0.6)
    with _Other(fake.lock), pytest.raises(RuntimeCallError, match="still held"):
        runtime.open("card", "op_passthrough", xclbin=str(x), **opts)
    with _Other(tmp_path / "unrelated.lock"), \
            runtime.open("card", "op_passthrough", xclbin=str(x), **opts) as s:
        assert s.backend.card.lock_files == (os.path.realpath(fake.lock),)


def test_a_failure_after_the_open_checks_releases_the_locks(fake, tmp_path, monkeypatch):
    """The STATUS read after ``_Card.__init__``'s try block raised with
    the workspace and named locks still held, until the process exited. It is inside the
    try now: the card is closed and both locks given back."""
    w = tmp_path / "workspace.lock"
    monkeypatch.setenv(rcard.CARD_LOCK_ENV, str(w))
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    real = rcard._Card.read

    def read(self, offset):
        if offset == csr.STATUS:
            raise RuntimeCallError("STATUS read failed (test)")
        return real(self, offset)

    monkeypatch.setattr(rcard._Card, "read", read)
    with pytest.raises(RuntimeCallError, match="STATUS read failed"):
        runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake))
    assert lock_is_free(w) and lock_is_free(fake.lock)
    assert fake.devices_open == 0 and rcard._Card._open == {}


def test_card_close_releases_the_lock_when_a_buffer_free_fails(fake, tmp_path):
    """A buffer free that raises during close: the device is closed and the lock given
    back all the same, and the error is not swallowed."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    s = runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake))
    t = s.to(np.zeros(64, dtype=np.int8))
    fake.fail_free.add(t._buf._bo.handle)
    with pytest.raises(RuntimeCallError, match="xrtBOFree failed"):
        s.close()
    assert lock_is_free(fake.lock)
    assert fake.devices_open == 0 and rcard._Card._open == {}


def test_every_teardown_step_runs_when_one_fails(fake, tmp_path):
    """Below the session: the backend frees every buffer it holds although the first
    free raises; the card frees every buffer it holds although the first free raises;
    a device close that raises still gives the lock back."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    s = runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake))
    by_backend = [s.backend.alloc(4096, 4), s.backend.alloc(4096, 5)]
    by_card = [s.backend.card.alloc(4096, 6), s.backend.card.alloc(4096, 7)]
    fake.fail_free |= {by_backend[0]._bo.handle, by_card[0]._bo.handle}
    with pytest.raises(RuntimeCallError, match="xrtBOFree failed"):
        s.close()
    assert by_backend[1]._bo.freed and by_card[1]._bo.freed
    assert fake.devices_open == 0 and lock_is_free(fake.lock)

    fake.fail_free.clear()
    fake.fail_close = True
    s = runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake))
    with pytest.raises(RuntimeCallError, match="xrtDeviceClose failed"):
        s.close()
    assert lock_is_free(fake.lock) and rcard._Card._open == {}


def test_teardown_runs_every_step_and_raises_the_first_error():
    ran = []

    def fail(tag: str) -> None:
        ran.append(tag)
        raise RuntimeCallError(f"step {tag} failed")

    with pytest.raises(RuntimeCallError, match="^step a failed$"):
        teardown([lambda: fail("a"), lambda: ran.append("b"), lambda: fail("c"),
                  lambda: ran.append("d")])
    assert ran == ["a", "b", "c", "d"]
    teardown([lambda: ran.append("e")])  # nothing failed: nothing raised
    assert ran[-1] == "e"


def test_sync_range_refuses_a_negative_size():
    assert rcard.sync_range(8192, 0) == (0, 0)
    for n, off in ((-1, 0), (-5000, None), (-1, None)):
        with pytest.raises(RuntimeCallError, match="negative"):
            rcard.sync_range(8192, n, off)


def test_a_freed_card_buffer_keeps_no_view_of_unmapped_memory(fake, tmp_path):
    """After ``xrtBOFree`` the mapping is gone: the buffer's host view is dropped (as
    ``HostArena.free`` does), not left over freed memory."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        t = s.to(np.ones(4096, dtype=np.int8))
        buf = t._buf
        assert buf.host.size == 4096
        t.free()
        assert buf._bo.freed and buf.host.size == 0


# -- ASP_OP_XCLBIN and a bitstream's study units -------------------------------------------

R_DESC = '''"""rdr: op_rd_probe's reader under another name."""
from agentsparse.harness.operator.model.rd_probe import rd_probe  # noqa: F401

SIGNATURE = {"unit": "rdr",
             "golden": "agentsparse.harness.operator.model.rd_probe:rd_probe",
             "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                           "shape": ["frames", 32], "layout": "row"},
                          {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                           "shape": ["n"], "layout": "row"}],
             "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", 32],
                     "layout": "row"}}


def cfg_user(params):
    return 0
'''


def reader_study(root: Path) -> Path:
    rtl = Path(op_units.__file__).parents[1] / "rtl" / "op_rd_probe.sv"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "results").mkdir()
    config.emit(root / "hw" / "rtl" / "gen")
    (root / "hw" / "rtl" / "rdr.sv").write_text(rtl.read_text().replace("op_rd_probe", "rdr"))
    (root / "model" / "rdr.py").write_text(R_DESC)
    (root / "model" / "config.py").write_text('"""r"""\nPARAMS = {"R_ONLY": 2}\n')
    (root / "study.toml").write_text(
        '[study]\nname = "r"\nvisibility = "open"\nflavor = "rtl"\ntop = "rdr"\n\n'
        '[harness]\nname = "operator"\nbaseline = "none"\nunit = "rdr"\n')
    return root


def study_bitstream(tmp_path: Path) -> Path:
    r = reader_study(tmp_path / "r")
    desc = r / "model" / "rdr.py"
    return bitstream(tmp_path / "bit", ["op_passthrough", "op_dense_small", "rdr"],
                     study_units={"rdr": {"study": str(r), "descriptor_sha256":
                                          hashlib.sha256(desc.read_bytes()).hexdigest()}})


def test_the_xclbin_variable_finds_a_bitstreams_study_unit(fake, tmp_path, monkeypatch):
    """``ASP_OP_XCLBIN`` names the bitstream the card backend opens (``card.py``); the
    unit lookup reads the same bitstream's ``build.json`` (``study_units``), with
    ``xclbin=`` not given, in ``open`` and in ``open_kernel``."""
    x = study_bitstream(tmp_path)
    monkeypatch.setenv(rcard.XCLBIN_ENV, str(x))
    with runtime.open("card", "rdr", **card_opts(fake)) as s:
        assert s.unit.name == "rdr" and s.backend.unit_index == 2
    with runtime.open_kernel("card", ["rdr"], **card_opts(fake)) as k:
        assert k.units == ["op_passthrough", "op_dense_small", "rdr"]
        assert k["rdr"].unit.root is not None
    assert fake.loaded == [str(x.resolve())] * 2


# -- runtime/multi.py ---------------------------------------------------------------------


def test_open_kernel_on_the_card_takes_the_bitstreams_unit_order(fake, tmp_path):
    """Units given in another order than the bitstream holds them: ``Kernel.units`` (what
    a program compiles against) is the bitstream's order, and each call selects its unit
    by the bitstream's index."""
    built = ["op_passthrough", "op_dense_small", "op_rd_probe"]
    x = bitstream(tmp_path / "a", built)
    with runtime.open_kernel("card", ["op_rd_probe", "op_dense_small"], xclbin=str(x),
                             **card_opts(fake)) as k:
        assert k.units == built
        probe = np.arange(2 * 32, dtype=np.uint8).reshape(2, 32)
        img = k.to(np.zeros(4096, dtype=np.uint8))
        k.call("op_rd_probe", probe, img)
        assert {k: fake.starts[-1][k] for k in ("unit_sel", "frames")} == \
            {"unit_sel": built.index("op_rd_probe"), "frames": 2}
    assert lock_is_free(fake.lock)


def test_open_kernel_on_the_card_refuses_units_the_bitstream_lacks(fake, tmp_path):
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    with pytest.raises(RuntimeCallError, match=r"not \['op_rd_probe'\]"):
        runtime.open_kernel("card", ["op_rd_probe", "op_dense_small"], xclbin=str(x),
                            **card_opts(fake))
    assert fake.loaded == [] and lock_is_free(fake.lock)


def test_open_kernel_on_the_card_refuses_an_engine_array_bitstream(fake, tmp_path):
    """An engine array in a kernel of several units is not built (``engines=`` is refused);
    on the card the array comes from ``build.json``, and is refused the same way."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_rd_probe"],
                  engines={"unit": "op_rd_probe", "n": 2, "pcs": [8, 9]})
    with pytest.raises(ValueError, match="engine array"):
        runtime.open_kernel("card", ["op_rd_probe"], xclbin=str(x), **card_opts(fake))
    assert fake.loaded == [] and lock_is_free(fake.lock)


def test_kernel_close_closes_every_session_when_one_fails(fake, tmp_path):
    """The first session's close raises (a buffer free fails): the other sessions are
    closed all the same, the card is closed and its lock given back, and the first error
    is raised."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small", "op_rd_probe"])
    k = runtime.open_kernel("card", ["op_rd_probe", "op_dense_small"], xclbin=str(x),
                            **card_opts(fake))
    t = k["op_rd_probe"].to(np.zeros(64, dtype=np.uint8))
    keep = k["op_dense_small"].to(np.zeros(64, dtype=np.int8))  # noqa: F841 - held
    bad = t._buf._bo.handle
    fake.fail_free.add(bad)
    assert len(fake.bos) >= 2
    with pytest.raises(RuntimeCallError, match="xrtBOFree failed"):
        k.close()
    assert all(s._closed for s in k.sessions.values())
    assert lock_is_free(fake.lock)
    assert fake.devices_open == 0 and rcard._Card._open == {}
    assert set(fake.bos) == {bad}  # every other buffer given back
    k.close()  # closing again is a no-op


def test_kernel_to_takes_an_operand_name_of_any_unit():
    """``layout=<operand>`` names an operand of any unit of the kernel, not only of the
    first one; an operand name two units lay out differently is refused."""
    with runtime.open_kernel("golden", ["op_rd_probe", "op_dense_small"]) as k:
        w = k.to(np.zeros((8, 64), dtype=np.int8), layout="w")  # op_dense_small's w
        assert w.layout == "column"
        assert k.to(np.zeros(64, dtype=np.uint8), layout="img").layout == "row"
        assert k.to(np.zeros((2, 64), dtype=np.uint8), layout="column").layout == "column"
        assert k.to(np.zeros((2, 64), dtype=np.int8), layout="x").layout == "row"  # all agree
    rd = op_units.get("op_rd_probe")
    sig = json.loads(json.dumps(rd.signature).replace('"img"', '"w"'))
    other = op_units.OperatorUnit("op_rd_w", sig, rd.golden, {}, rd.cfg_user)
    with runtime.open_kernel("golden", [other, "op_dense_small"]) as k, \
            pytest.raises(RuntimeCallError, match="'w'.*op_dense_small.*column"):
        k.to(np.zeros((8, 64), dtype=np.int8), layout="w")


def test_kernel_session_takes_the_unit_object():
    u = op_units.get("op_dense_small")
    with runtime.open_kernel("golden", ["op_rd_probe", u]) as k:
        assert k.session(u) is k["op_dense_small"]
        assert k[u] is k.session("op_dense_small")
        with pytest.raises(RuntimeCallError, match="not a unit of this kernel"):
            k.session(op_units.get("op_passthrough"))


def test_open_kernel_refuses_what_it_cannot_build(tmp_path):
    with pytest.raises(ValueError, match="named twice"):
        runtime.open_kernel("golden", ["op_dense_small", "op_dense_small"])
    with pytest.raises(ValueError, match="named twice"):
        runtime.open_kernel("golden", ["op_rd_probe", op_units.get("op_rd_probe")])
    with pytest.raises(ValueError, match="engine array"):
        runtime.open_kernel("golden", ["op_rd_probe"], engines=2)
    with pytest.raises(ValueError, match=r"params for \['nope'\]"):
        runtime.open_kernel("golden", ["op_rd_probe"], params={"nope": {}})
    with pytest.raises(ValueError, match="no units"):
        runtime.open_kernel("golden", [])


# -- a call that outlives its timeout ----------------------------------------------------------


def _ones_then_twos():
    return np.full((4, 32), 1, np.int8), np.full((4, 32), 2, np.int8)


def test_a_timed_out_call_without_soft_reset_refuses_every_later_call(fake, tmp_path, capsys):
    """The stalled call reads half its input before its timeout and the rest when it
    resumes. Before: the session stayed usable, the next call's START was ignored (the
    shell was busy) and its poll took the stalled call's late end for its own: it
    returned rows [1, 1, 2, 2] (half of each call's input) without an error. Now the
    card is unusable after such a timeout: a new session opened at once, this session and
    another session on the card refuse, and nothing more is written to the card. Closing
    warns that the kernel may still run; reopening the same bitstream does not reset it
    (the fake skips a load of the xclbin it holds, as XRT does), loading another one first
    does."""
    x = bitstream(tmp_path / "a", ["op_passthrough", "op_dense_small"])
    b = bitstream(tmp_path / "b", ["op_passthrough", "op_dense_small"])
    x1, x2 = _ones_then_twos()
    s = runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake))
    other = runtime.open("card", "op_dense_small", xclbin=str(x), **card_opts(fake))
    fake.stall_next = 5000  # STATUS reads: past the first deadline check (1024 polls)
    with pytest.raises(RuntimeCallError, match="without soft reset"):
        s.call(x1, cfg={"timeout_s": 1e-6})
    writes = len(fake.starts), fake.ignored
    with pytest.raises(RuntimeCallError, match="load another bitstream on the card"):
        runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake))
    with pytest.raises(RuntimeCallError, match="load another bitstream on the card"):
        s.call(x2)
    with pytest.raises(RuntimeCallError, match="load another bitstream on the card"):
        other.call(np.zeros((1, 64), np.int8), other.to(np.zeros((32, 64), np.int8),
                                                        layout="w"))
    assert (len(fake.starts), fake.ignored) == writes == (1, 0)
    s.close()
    other.close()
    assert "kernel may still be running" in capsys.readouterr().err
    assert lock_is_free(fake.lock) and rcard._Card._open == {}
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s, \
            pytest.raises(RuntimeCallError, match="busy before START"):
        s.call(x2)  # the same xclbin: not loaded again, the stalled call still runs
    with runtime.open("card", "op_passthrough", xclbin=str(b), **card_opts(fake)):
        pass  # another bitstream: the card loads it (the stalled kernel is gone)
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        assert np.array_equal(s.call(x2), x2)


def test_the_count_is_compared_in_full_sixteen_bits(fake, tmp_path):
    """STATUS carries the call count in bits 31:16; a count past 32,767 must still match
    the one this process saw (a narrower compare would refuse every later call)."""
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        fake.calls = s.backend.card.calls_seen = 0x9001
        x1, _ = _ones_then_twos()
        assert np.array_equal(s.call(x1), x1) and fake.calls == 0x9002


def test_a_timeout_that_is_no_positive_number_is_refused_at_open(fake, tmp_path):
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match="positive number of seconds"):
            runtime.open("card", "op_passthrough", xclbin=str(x), timeout_s=bad,
                         **card_opts(fake))
    assert fake.loaded == [] and lock_is_free(fake.lock)


def test_a_timed_out_call_with_soft_reset_is_aborted_and_the_next_call_is_right(
        fake, tmp_path):
    x = bitstream(tmp_path / "a", ["op_passthrough"], soft_reset=True)
    x1, x2 = _ones_then_twos()
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        fake.stall_next = 5000
        with pytest.raises(RuntimeCallError, match="aborted by a soft reset"):
            s.call(x1, cfg={"timeout_s": 1e-6})
        assert fake.soft_resets == 1 and fake.active is None
        assert np.array_equal(s.call(x2), x2)
        assert len(fake.starts) == 2 and fake.ignored == 0


def test_a_soft_reset_that_does_not_end_refuses_every_later_call(fake, tmp_path):
    x = bitstream(tmp_path / "a", ["op_passthrough"], soft_reset=True)
    x1, x2 = _ones_then_twos()
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        fake.stall_next, fake.soft_reset_stuck = 10**9, True
        with pytest.raises(RuntimeCallError, match="soft reset did not finish"):
            s.call(x1, cfg={"timeout_s": 1e-6})
        with pytest.raises(RuntimeCallError, match="load another bitstream on the card"):
            s.call(x2)
        assert len(fake.starts) == 1 and fake.ignored == 0
        fake.soft_reset_stuck = False  # a later soft reset that ends: usable again
        s.soft_reset()
        assert np.array_equal(s.call(x2), x2)


@pytest.mark.parametrize("soft", [False, True])
def test_a_busy_kernel_or_an_unseen_call_is_refused_before_start(fake, tmp_path, soft):
    """STATUS is read before the call's registers and START: a kernel busy with a call
    this process did not start, or a call count ahead of the one this process saw, is
    refused (no register written, no START); without soft reset the card is then
    unusable, with soft reset sess.soft_reset() clears it."""
    x = bitstream(tmp_path / "a", ["op_passthrough"], **({"soft_reset": True} if soft else {}))
    x1, x2 = _ones_then_twos()
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        assert np.array_equal(s.call(x1), x1)
        fake.stall_next = 10**9
        fake._start()  # a call nobody in this session started
        n = len(fake.starts)
        with pytest.raises(RuntimeCallError, match="busy before START"):
            s.call(x2)
        assert len(fake.starts) == n and fake.ignored == 0
        if not soft:
            with pytest.raises(RuntimeCallError, match="load another bitstream on the card"):
                s.call(x2)
            return
        s.soft_reset()
        assert np.array_equal(s.call(x2), x2)
        fake.calls += 1  # a call ended that this process never saw end
        with pytest.raises(RuntimeCallError, match="this process saw"):
            s.call(x2)
        s.soft_reset()
        assert np.array_equal(s.call(x1), x1)


def test_the_poll_waits_for_busy_to_fall_not_only_for_the_count(fake, tmp_path):
    """The count advances when the unit is done; the drain still writes until BUSY falls
    (model/shell.py::control). A poll on the count alone reads the output too early."""
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    fake.drain_reads = 5
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        for x_ in _ones_then_twos():
            assert np.array_equal(s.call(x_), x_)


def test_a_short_result_is_refused(fake, tmp_path):
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    fake.short_result = 32
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s, \
            pytest.raises(RuntimeCallError, match="produced 96 output bytes, expected 128"):
        s.call(np.ones((4, 32), np.int8))


# -- what every backend refuses alike -------------------------------------------------------


def test_an_out_tensor_of_another_backend_is_refused(fake, tmp_path):
    """Before: an operand of a golden session was refused on the card, the same tensor as
    ``out=`` was not, and the card was programmed with its host-arena address as the
    output base (on the U280, an HBM address someone else's tensor may hold). Refused both
    ways, with the operand's message."""
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    data = np.arange(4 * 32, dtype=np.int8).reshape(4, 32)
    with runtime.open("golden", "op_passthrough", params={"N": 32}) as g, \
            runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        with pytest.raises(RuntimeCallError, match="session on other memory"):
            s.call(g.to(data))
        with pytest.raises(RuntimeCallError, match="out of op_passthrough: a card tensor of "
                                                   "a session on other memory"):
            s.call(data, out=g.empty((4, 32), np.int8))
        with pytest.raises(RuntimeCallError, match="out of op_passthrough: a card tensor of "
                                                   "a session on other memory"):
            g.call(data, out=s.empty((4, 32), np.int8))
        assert fake.starts == []


def test_the_card_refuses_what_the_host_backends_refuse(fake, tmp_path):
    """The same message for a channel that is no memory, a timeout that is no positive
    number, and a soft reset on a kernel without it (test_runtime_parity has the host
    backends' side)."""
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        for ch in (-1, 40, 256):
            with pytest.raises(RuntimeCallError, match="is not a memory channel"):
                s.to(np.zeros((2, 32), np.int8), channel=ch)
        with pytest.raises(ValueError, match="positive number of seconds"):
            s.call(np.zeros((2, 32), np.int8), cfg={"timeout_s": 0})
        with pytest.raises(RuntimeCallError, match="has no soft reset"):
            s.soft_reset()
        assert fake.starts == []


def test_the_card_programs_the_calls_output_bytes(fake, tmp_path):
    """OUT_BYTES = the call's output (frames x output frame bytes), as the simulators
    program it (test_runtime_parity), not the pooled buffer's capacity (4096 before)."""
    x = bitstream(tmp_path / "a", ["op_passthrough"])
    with runtime.open("card", "op_passthrough", xclbin=str(x), **card_opts(fake)) as s:
        s.call(np.ones((4, 32), np.int8))
        s.call(np.ones((3, 32), np.int8), out="card")
    assert [st["out_bytes"] for st in fake.starts] == [4 * 32, 3 * 32]
