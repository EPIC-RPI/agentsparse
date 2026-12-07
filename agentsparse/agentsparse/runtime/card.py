"""The ``card`` backend: the operator kernel on the U280 through the harness ctypes shim
(``harness/memory_path/host/xrt_shim.py``), in the calling process.

What the measured host costs require (``docs/host-overhead.md``),
and how this backend meets each:

- one device, xclbin and CU context per session (opened in ``__init__``, about 0.2 s);
- nothing parsed, allocated or freed per call: buffers are allocated when a tensor is
  placed, staging buffers are pooled by the session and only grow;
- mapped buffers (``xrtBOMap``) packed in place with NumPy, no Python ``bytes`` round
  trip; syncs move only the bytes a call uses;
- busy polling, no sleep;
- a minimal register protocol: one STATUS read (the kernel idle, at the call count this
  process last saw: the shell ignores a START while busy, so a START into a running call
  would make the poll take that call's late end for this one), the configuration words
  that changed since the last call, START, STATUS polls until the call count advances and
  busy falls, one RESULT read; counters only on request (:meth:`counters`, 42 reads);
- register access through the cached device handle (the shim's own access re-derives it
  on every read and write, 0.3 to 0.7 us each).

**The card lock.** The session takes the workspace card lock itself, for its lifetime
(``lock=True``, default): a card run is therefore NOT wrapped in an outer ``flock`` of the
same file (the session would wait on its own parent). This is the sanctioned form of the
workspace rule for runtime sessions (``docs/contracts/harness.md``, "operator"). When
someone else holds the lock the session waits up to ``lock_timeout_s`` and then raises,
naming the holder (pid, command and start time, from ``/proc/locks``).
One bitstream per card in a process: opening a second xclbin on a card while sessions
of the first are open is refused at once (it would load over them, and its lock attempt
would wait on the process's own lock). ``ASP_CARD_LOCK_HELD=1`` says a parent process
already holds it (a script that wraps
several sessions in one ``flock``); ``ASP_CARD_LOCK`` or ``site.json`` ``"card_lock"``
sets the default lock file path. A session given another lock file (``lock_path``) takes
the workspace lock first and then that one, when the host has a workspace lock
(:func:`card_locks`): a named lock never lets a session bypass the workspace's other card
users. Options: ``xclbin`` (default: the
newest ``op_krnl.xclbin`` named by ``ASP_OP_XCLBIN``), ``card`` (index, default 0),
``lock``, ``lock_path``, ``lock_timeout_s``, ``timeout_s`` (per call, default 60 s: a
dense full-layer call of 2048 frames reads 2048 x 5632 x 64 weight beats, about 2.5 s at
one beat per cycle and 300 MHz: an estimate, not a measurement).

**A call that does not finish in ``timeout_s``.** On a bitstream with soft reset
(``build.json`` ``"soft_reset"``) the call is aborted by a soft reset, the shell is seen
idle again, and the session stays usable (the call raises). Without soft reset the kernel
may still be running, reading its inputs and writing its output region: the card is
marked unusable and every later call of every session of this process on it raises, as
does a new session on it while one is open. Opening the same bitstream again does not
reset the kernel: XRT skips loading the xclbin the card already holds (by UUID). What
does: close the sessions, load another bitstream on the card and then this one again, or
reset the card (:data:`RECOVER`); a bitstream built with ``--soft-reset`` aborts the call
instead. Closing an unusable card warns that the kernel may still be running (it may
write into the buffers just freed).

``kernel_s`` (``Session.last_timing``) here is host wall-clock time from the START write
to the STATUS read that showed the call done: it includes one register write's latency
and the polling grain. The simulators report the same span in simulated time instead
(busy cycles at the slot's nominal clock): ``counters()["kernel_s_simulated"]`` says which.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.harness.memory_path.host import xrt_shim
from agentsparse.harness.operator.host import memory
from agentsparse.harness.operator.model import config, csr

from .session import (
    Backend,
    Buffer,
    CallPlan,
    RuntimeCallError,
    call_timeout,
    no_soft_reset,
    teardown,
)

CARD_LOCK_ENV = "ASP_CARD_LOCK"
LOCK_ENV, XCLBIN_ENV = "ASP_CARD_LOCK_HELD", "ASP_OP_XCLBIN"
SCRATCH_TEST = 0x80000001
_SYNC: Any = None  # libxrt_coreutil xrtBOSync, argument types set once
_TO_DEVICE = _FROM_DEVICE = 0


# what brings a hung kernel back (the session's own reopen does not: module doc)
RECOVER = ("close its sessions, then load another bitstream on the card and this one "
           "again, or reset the card (XRT skips loading the bitstream it already holds, so "
           "reopening it does not reset the kernel); a bitstream built with asp deploy "
           "build --soft-reset aborts a call instead")


class CardLockError(RuntimeError):
    """No card lock file is configured or found: the session refuses to invent one (a
    lock nobody else takes serialises nothing)."""


def default_lock_path() -> str:
    """The card lock file, in order: ``$ASP_CARD_LOCK``; ``site.json`` ``"card_lock"``;
    the workspace default, the ``.card.lock`` of the nearest directory above this package
    that has one (the file shell users ``flock``). With none of these it raises
    :class:`CardLockError` rather than make up a private lock."""
    from agentsparse.hwtools.site import load_site

    env = os.environ.get(CARD_LOCK_ENV, "").strip()
    if env:
        return str(Path(env).expanduser())
    configured = load_site().get("card_lock")
    if configured:
        return str(Path(str(configured)).expanduser())
    for parent in Path(__file__).resolve().parents:
        cand = parent / ".card.lock"
        if cand.exists():
            return str(cand)
    raise CardLockError(
        "no card lock: set $ASP_CARD_LOCK or site.json \"card_lock\" to the file every card "
        "user takes (or create the workspace's .card.lock above the agentsparse checkout); "
        "pass lock_path= to name one for this session")


def _bind_fast_paths() -> Any:
    """Raw entry points with their argument types set once (the vendor wrappers set them
    again on every call)."""
    global _SYNC, _TO_DEVICE, _FROM_DEVICE
    xb = xrt_shim._bindings()
    fn = xb.libcoreutil.xrtBOSync
    fn.restype, fn.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
                                             ctypes.c_size_t]
    _SYNC = fn
    d = xb.xclBOSyncDirection
    _TO_DEVICE = int(d.XCL_BO_SYNC_BO_TO_DEVICE)
    _FROM_DEVICE = int(d.XCL_BO_SYNC_BO_FROM_DEVICE)
    rd = xb.libcore.xclRegRead
    rd.restype, rd.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
                                             ctypes.POINTER(ctypes.c_uint)]
    return xb


def lock_holder(path: str) -> str:
    """Who holds the flock on ``path``: pid, command line and start time from
    ``/proc/locks`` (Linux), or "unknown"."""
    try:
        st = os.stat(path)
        want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        for line in Path("/proc/locks").read_text().splitlines():
            parts = line.split()
            if len(parts) > 5 and parts[1] == "FLOCK" and parts[5] == want:
                pid = int(parts[4])
                proc = Path(f"/proc/{pid}")
                cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
                since = time.strftime("%Y-%m-%d %H:%M:%S",
                                      time.localtime(proc.stat().st_mtime))
                return f"pid {pid} ({cmd[:120]}), since about {since}"
    except (OSError, ValueError):
        pass
    return "unknown"


def take_lock(path: str, timeout_s: float, who: str = "runtime",
              error: type[Exception] = RuntimeError) -> tuple[int, float]:
    """Take the exclusive ``flock`` on ``path`` (created if missing), polling every 0.5 s
    for up to ``timeout_s`` and saying once who holds it (:func:`lock_holder`); then
    raises ``error`` naming the holder. Returns ``(fd, seconds waited)``; closing ``fd``
    releases the lock. The one card-lock loop of the runtime sessions (:class:`_Card`)
    and ``asp xclbin run`` (``foreign/runner.py``)."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    start = time.monotonic()
    told = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd, time.monotonic() - start
        except BlockingIOError:
            if not told:
                print(f"[{who}] card lock {path} is held by {lock_holder(path)}; "
                      f"waiting up to {timeout_s:.0f} s", flush=True)
                told = True
            if time.monotonic() - start > timeout_s:
                os.close(fd)
                raise error(f"card lock {path} still held after {timeout_s:.0f} s by "
                            f"{lock_holder(path)}") from None
            time.sleep(0.5)


def workspace_lock() -> str | None:
    """The host's card lock (:func:`default_lock_path`), or None when it has none."""
    try:
        return default_lock_path()
    except CardLockError:
        return None


def card_locks(named: str | Path | None = None) -> list[str]:
    """The card lock files a card user takes, in the order it takes them.

    Without ``named``: the workspace lock W (:func:`default_lock_path`; raises
    :class:`CardLockError` when the host has none). With a named lock F: F alone when the
    host has no workspace lock or F is W (links resolved), else W first and then F.

    Why both rather than a refusal (found in review, 2026-11-26): with F alone, a run
    under ``--lock F`` did not exclude W's users (a runtime session, a ``--lock``-less
    ``asp xclbin run``, a shell under ``flock W``), so two sessions could drive the one
    card at once. Taking both excludes the users of either file and keeps every existing
    command line working; a refusal would have turned each run naming its own lock on a
    host with a workspace lock (a second card's lock, a test's private file) into an
    error. Fixed order, W first: two users that both take W never hold one lock each while
    waiting for the other; each wait is bounded (:func:`take_locks`)."""
    if named is None:
        return [default_lock_path()]
    f = str(Path(named).expanduser())
    w = workspace_lock()
    if w is None or os.path.realpath(w) == os.path.realpath(f):
        return [f]
    return [w, f]


def lock_held_by_caller() -> bool:
    """``ASP_CARD_LOCK_HELD=1``: the caller (a parent that wraps this command in
    ``flock``) holds the workspace lock for this process. The one reading of the variable,
    for runtime sessions, ``asp xclbin run`` and ``asp deploy run`` alike (found in
    review): exactly ``"1"``; any other value (``0``, ``no``, empty) is ignored. It means the
    workspace lock is not taken again; a named lock (``--lock F``, ``lock_path``) still
    is."""
    return os.environ.get(LOCK_ENV) == "1"


def locks_to_take(named: str | Path | None = None) -> list[str]:
    """:func:`card_locks` less the workspace lock when the caller holds it
    (:func:`lock_held_by_caller`): ``[]`` or ``[F]``, and nothing is asked of a host
    without a workspace lock when none is named."""
    if not lock_held_by_caller():
        return card_locks(named)
    if named is None:
        return []
    f = str(Path(named).expanduser())
    w = workspace_lock()
    return [] if w is not None and os.path.realpath(w) == os.path.realpath(f) else [f]


def _flock_holders(path: str) -> set[int]:
    """The pids ``/proc/locks`` gives for the ``flock`` locks on ``path``'s inode (the
    process that took each; waiters, whose lines carry ``->``, are left out). Empty when
    nobody holds it or ``/proc/locks`` cannot be read."""
    try:
        st = os.stat(path)
        want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        lines = Path("/proc/locks").read_text().splitlines()
    except (OSError, ValueError):
        return set()
    return {int(parts[4]) for parts in (ln.split() for ln in lines)
            if len(parts) > 5 and parts[1] == "FLOCK" and parts[5] == want}


def _parents() -> list[int]:
    """This process's ancestors, its parent first (``/proc/<pid>/stat``)."""
    chain: list[int] = []
    pid = os.getpid()
    while pid > 1:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat.rsplit(")", 1)[1].split()[1])  # the field after state: ppid
        except (OSError, ValueError, IndexError):
            break
        if pid <= 0 or pid in chain:
            break
        chain.append(pid)
    return chain


def held_by_parent(path: str) -> int | None:
    """The pid of an ancestor of this process that holds the ``flock`` on ``path``, or
    None. ``/proc/locks`` names the process that took a ``flock(2)`` lock, which for
    ``flock FILE cmd`` (util-linux) is the ``flock`` process, the parent of ``cmd``; a lock
    whose taker has exited while a child kept the descriptor names a pid that is no
    ancestor, and is then not seen here (the bounded wait still ends it)."""
    holders = _flock_holders(path)
    return next((pid for pid in _parents() if pid in holders), None) if holders else None


def parent_holds(path: str) -> str | None:
    """Why taking ``path`` would wait on this process's own parent, one line naming the
    way out, or None (found in review: ``flock W asp xclbin run --lock F`` waited on its
    parent until the timeout)."""
    pid = held_by_parent(path)
    if pid is None:
        return None
    w = workspace_lock()
    is_w = w is not None and os.path.realpath(w) == os.path.realpath(path)
    way = (f"if it holds it for this command, export {LOCK_ENV}=1 (the workspace lock is "
           "then not taken again; a named lock still is)") if is_w else \
        "do not run the command under flock of the lock it is given"
    return (f"card lock {path} is held by pid {pid}, a parent of this process: taking it "
            f"again would wait on that parent; {way}")


def release_locks(fds: list[int]) -> None:
    """Unlock and close every descriptor of ``fds``, last taken first, each even when an
    earlier one raises; the first error is raised afterwards (found in review)."""
    first: BaseException | None = None
    for fd in reversed(fds):
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        except BaseException as exc:  # noqa: BLE001 - every lock is released first
            first = first or exc
    if first is not None:
        raise first


def take_locks(paths: list[str], timeout_s: float, who: str = "runtime",
               error: type[Exception] = RuntimeError) -> tuple[list[int], float]:
    """Take each lock of ``paths`` in order (:func:`locks_to_take`) with :func:`take_lock`,
    the waits sharing ``timeout_s``; a lock a parent of this process holds is refused at
    once (:func:`parent_holds`), not waited for. Returns ``(fds, seconds waited)``;
    :func:`release_locks` releases them. On a refusal or a timeout the locks taken so far
    are released and ``error`` raised (naming the holder)."""
    fds: list[int] = []
    waited = 0.0
    try:
        for path in paths:
            why = parent_holds(path)
            if why:
                raise error(why)
            fd, w = take_lock(path, max(0.0, timeout_s - waited), who, error)
            fds.append(fd)
            waited += w
    except BaseException:
        release_locks(fds)
        raise
    return fds, waited


LOCK_WAIT_EXIT = 75  # the deploy shell's flock: its wait for a card lock ran out


def flock_prefix(named: str | Path, timeout_s: float = 600.0) -> list[str]:
    """The ``flock`` commands a shell command run under the lock ``named`` is prefixed with
    (``asp deploy run --lock F``): one per lock of :func:`locks_to_take`, the workspace lock
    first, each waiting at most ``timeout_s`` (``-w``) and exiting :data:`LOCK_WAIT_EXIT`
    when the wait runs out. Raises :class:`CardLockError` at once when a parent of this
    process holds one of them (:func:`parent_holds`): the shell would wait on it."""
    out: list[str] = []
    for path in locks_to_take(named):
        why = parent_holds(path)
        if why:
            raise CardLockError(why)
        out += ["flock", "-w", f"{timeout_s:g}", "-E", str(LOCK_WAIT_EXIT), path]
    return out


def lock_wait_note(named: str | Path, timeout_s: float) -> str:
    """What a deploy point whose shell exited :data:`LOCK_WAIT_EXIT` says: which lock was
    not taken in time, and who holds it."""
    held = [f"{p} (held by {lock_holder(p)})" for p in locks_to_take(named)]
    return (f"a card lock was not taken within {timeout_s:g} s: " + "; ".join(held))


_COMPAT: dict[tuple[str, int, int], dict[str, Any]] = {}


def check_compatible(path: Path, card: int) -> dict[str, Any]:
    """Refuse a bitstream whose interface UUIDs are not the card shell's
    (``hwtools.xclbin.compatibility``, by UUID, never by name) before XRT is asked to load
    it; once per xclbin and card in a process. When the card or the file cannot be read
    the verdict is kept and the load goes ahead (XRT's own error then says why).
    ``ASP_CARD_COMPAT=0`` skips the check."""
    if os.environ.get("ASP_CARD_COMPAT", "1") == "0":
        return {"skipped": True}
    key = (str(path.resolve()), path.stat().st_mtime_ns, card)
    if key in _COMPAT:
        return _COMPAT[key]
    from agentsparse.hwtools import xclbin as xb

    try:
        verdict = xb.compatibility(xb.info(path, digest=False), xb.card_state(), card)
    except Exception as exc:  # noqa: BLE001 - an unreadable file or card is not a refusal
        verdict = {"loadable": None, "why": f"compatibility not checked: {exc}"}
    if verdict.get("loadable") is False and verdict.get("card_interface_uuids") \
            and verdict.get("xclbin_interface_uuids"):
        raise RuntimeCallError(f"{path} does not fit card {card}: {verdict['why']}")
    _COMPAT[key] = verdict
    return verdict


class CardBuffer(Buffer):
    def sync_to_device(self, n: int | None = None, offset: int | None = None) -> None:
        self._sync(n, True, offset)

    def sync_from_device(self, n: int | None = None, offset: int | None = None) -> None:
        self._sync(n, False, offset)

    def _sync(self, n: int | None, to: bool, offset: int | None = None) -> None:
        size, off = sync_range(self.nbytes, n, offset)
        if size == 0:
            return
        rc = _SYNC(self.handle, _TO_DEVICE if to else _FROM_DEVICE, size, off)
        if rc:
            raise RuntimeCallError(f"xrtBOSync failed ({rc})")


def sync_range(nbytes: int, n: int | None, offset: int | None = None) -> tuple[int, int]:
    """``(size, offset)`` of one buffer sync: without ``offset``, from the start, ``n``
    rounded up to 4 KiB (whole pages, the measured fast path; within the buffer); with
    ``offset`` (a partial write) exactly ``[offset, offset + n)``, never rounded,
    because rounding would copy the host's stale view of bytes the kernel may have
    written. A negative ``n`` is refused (``xrtBOSync`` takes a ``size_t``: it would wrap).
    CODED, NOT RUN ON THE CARD: a sub-range sync has no card measurement; XRT
    takes any offset and size for a host-mapped buffer per its API, unverified here."""
    if n is not None and n < 0:
        raise RuntimeCallError(f"sync of a negative size ({n} bytes)")
    if offset is None:
        return (nbytes if n is None else min(nbytes, -(-n // 4096) * 4096)), 0
    if offset < 0 or offset > nbytes:
        raise RuntimeCallError(f"sync at {offset} outside a {nbytes}-byte buffer")
    size = nbytes - offset if n is None else n
    if offset + size > nbytes:
        raise RuntimeCallError(f"sync [{offset}, {offset + size}) outside {nbytes} bytes")
    return size, offset


class _Card:
    """One opened card with one bitstream: device, CU context, lock, register cache and
    call count, shared by every session of the process on that bitstream (sessions of
    different units then share card memory: a tensor one unit wrote can be another's
    operand). Opened by the first session, closed with the last. One bitstream per card
    in a process: a second one would be loaded over the first one's live sessions (and
    its lock attempt would wait on the process's own lock), so it is refused."""

    _open: dict[tuple[str, int], _Card] = {}

    @classmethod
    def get(cls, xclbin: Path, card: int, **kw: Any) -> _Card:
        key = (str(xclbin.resolve()), card)
        c = cls._open.get(key)
        if c is None:
            other = [k[0] for k in cls._open if k[1] == card]
            if other:
                raise RuntimeCallError(
                    f"card {card} is already open with {other[0]} in this process; close "
                    f"its sessions before opening {key[0]}")
            # another card on a lock file this process already holds (one per workspace)
            # would wait on the process's own lock: refused too (lock=False, or
            # ASP_CARD_LOCK_HELD=1 under one outer flock, opens it; another lock_path does
            # only on a host without a workspace lock, which every named lock comes with)
            want = set(cls._lock_files(kw.get("lock", True), kw.get("lock_path")))
            held = [o for o in cls._open.values()
                    if want & set(getattr(o, "lock_files", ()))]
            if held:
                both = sorted(want & set(held[0].lock_files))
                raise RuntimeCallError(
                    f"card {card}: the card lock {' and '.join(both)} is already held by "
                    "this process "
                    f"for card {held[0].card} ({held[0].xclbin}); close its sessions first, "
                    "or open this card with lock=False (a named lock_path comes with the "
                    "workspace lock when the host has one)")
            c = cls(xclbin, card, **kw)
            cls._open[key] = c
        elif c.broken:
            raise RuntimeCallError(c.broken)
        c.refs += 1
        return c

    def release(self) -> None:
        self.refs -= 1
        if self.refs <= 0:
            self._open.pop((str(self.xclbin.resolve()), self.card), None)
            self.close()

    @staticmethod
    def _lock_files(lock: bool | str | Path, lock_path: str | Path | None) -> tuple[str, ...]:
        """The lock files a card opened with these options takes, in order, links resolved
        (:func:`locks_to_take`: a named lock with the workspace's first, less the workspace
        lock under ``ASP_CARD_LOCK_HELD=1``); none without the lock."""
        if not lock:
            return ()
        path = lock if isinstance(lock, str | Path) else lock_path
        return tuple(os.path.realpath(p) for p in locks_to_take(path or None))

    def __init__(self, path: Path, card: int, lock: bool | str | Path = True,
                 lock_path: str | Path | None = None, lock_timeout_s: float = 3600.0,
                 slot_overrides: dict[str, Any] | None = None) -> None:
        self.refs = 0
        self.card = card
        if not os.environ.get("XILINX_XRT"):
            raise RuntimeCallError("XILINX_XRT is not set: source /opt/xilinx/xrt/setup.sh "
                                   "in the shell that starts this process")
        from agentsparse.results.card_identity import emulation_refusal

        if why := emulation_refusal():  # an emulator's numbers are never card evidence
            raise RuntimeCallError(why)
        if isinstance(lock, str | Path):
            lock_path = lock
            lock = True
        self.p = config.params(slot_overrides)
        self.xclbin = path
        build = json.loads(path.with_name("build.json").read_text())
        self.units = list(build["units"])
        self.has_soft_reset = bool(build.get("soft_reset"))  # op_soft_reset in the kernel
        self._lock_fds: list[int] = []
        self.dev = None
        self._bos: list[Any] = []
        self._held: dict[int, int] = {}  # bytes this process allocated per channel
        eng = build.get("engines") or {}
        self.engines_n = int(eng.get("n", 0))  # an engine array: its counters and registers
        self.lock_files = self._lock_files(lock, lock_path)  # held while this card is open
        if self.lock_files:
            self._take_locks(self.lock_files, lock_timeout_s)
        try:
            self.compat = check_compatible(path, card)
            self.banks = memory.banks(path)
            self.dev = xrt_shim.Device(card)
            self.dev.load_xclbin(path)
            name = build["name"]
            self.dev.open_cu(f"{name}:{name}_1")
            self._xb = _bind_fast_paths()
            self._rd, self._wr = self._xb.libcore.xclRegRead, self._xb.libcore.xclRegWrite
            self._xcl = self.dev._xcl()
            self._ip = self.dev.ip
            self._word = ctypes.c_uint(0)
            self._wordp = ctypes.byref(self._word)
            magic = self.read(csr.MAGIC)
            if magic not in csr.MAGIC_VALUES:
                raise RuntimeCallError(f"MAGIC {magic:#x}: not the operator kernel")
            self.has_active = magic == csr.MAGIC_VALUE  # OPS1 bitstreams lack ACTIVE
            geom = self.read(csr.GEOMETRY)
            if geom != csr.geometry(self.p, len(build["units"])):
                raise RuntimeCallError(f"GEOMETRY {geom:#x} does not match build.json")
            self.write(csr.SCRATCH, SCRATCH_TEST)
            if self.read(csr.SCRATCH) != SCRATCH_TEST:
                raise RuntimeCallError("register path check failed (bit 31)")
            if self.engines_n:  # the engine array's register bank answers as built
                from agentsparse.harness.operator import engines as eng_mod

                magic = self.read(eng_mod.ENG_MAGIC)
                info = self.read(eng_mod.ENG_INFO)
                if magic != eng_mod.ENG_MAGIC_VALUE or info & 0xFF != self.engines_n:
                    raise RuntimeCallError(
                        f"engine registers: ENG_MAGIC {magic:#x}, ENG_INFO {info:#x}; "
                        f"build.json says {self.engines_n} engines")
            self.regs: dict[int, int] = {}  # the configuration as last written
            # inside the try: a failed read here released nothing before (found in review)
            self.calls_seen = self.read(csr.STATUS) >> csr.CALLS_SHIFT
        except Exception:
            self.close()
            raise
        self.last_raw: dict[str, Any] = {}
        self.calls = 0
        # why every call on this card is refused (a call that timed out without soft reset
        # may still be running); None while the card is usable
        self.broken: str | None = None

    # -- lock and registers ----------------------------------------------------------
    def _take_locks(self, paths: tuple[str, ...], timeout_s: float) -> None:
        self._lock_fds, _ = take_locks(list(paths), timeout_s, "runtime", RuntimeCallError)

    def read(self, offset: int) -> int:
        if self._rd(self._xcl, self._ip, offset, self._wordp) < 0:
            raise RuntimeCallError(f"register read {offset:#x} failed")
        return self._word.value

    def write(self, offset: int, value: int) -> None:
        if self._wr(self._xcl, self._ip, offset, value & 0xFFFFFFFF) < 0:
            raise RuntimeCallError(f"register write {offset:#x} failed")

    # -- memory ----------------------------------------------------------------------
    def alloc(self, nbytes: int, channel: int) -> Buffer:
        bank = memory.channel(self.banks, channel)
        size = max(4096, -(-nbytes // 4096) * 4096)
        bo = self.dev.alloc(size, bank["index"])
        fn = self._xb.libcoreutil.xrtBOMap
        fn.restype, fn.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        ptr = fn(bo.handle)
        if not ptr:
            bo.free()
            raise RuntimeCallError("xrtBOMap returned NULL")
        host = np.frombuffer((ctypes.c_uint8 * size).from_address(ptr), dtype=np.uint8)
        addr = bo.address
        if not bank["base"] <= addr < bank["base"] + bank["size"]:
            bo.free()
            raise RuntimeCallError(f"buffer at {addr:#x} is not in HBM[{channel}]")
        buf = CardBuffer(address=addr, channel=channel, nbytes=size, host=host, handle=bo.handle)
        buf._bo = bo  # type: ignore[attr-defined]
        self._bos.append(bo)
        self._held[channel] = self._held.get(channel, 0) + size
        return buf

    def free(self, buf: Buffer) -> None:
        bo = getattr(buf, "_bo", None)
        if bo is not None and bo in self._bos:
            self._bos.remove(bo)
            self._held[buf.channel] = self._held.get(buf.channel, 0) - buf.nbytes
            buf.host = np.zeros(0, dtype=np.uint8)  # the mapping goes with the buffer
            bo.free()

    def fits(self, sizes: dict[int, list[int]], release: list[Buffer]) -> list[str]:
        gone: dict[int, int] = {}
        for b in release:
            gone[b.channel] = gone.get(b.channel, 0) + b.nbytes
        out = []
        for ch, wanted in sizes.items():
            try:
                bank = memory.channel(self.banks, ch)
            except ValueError as exc:
                out.append(str(exc))
                continue
            need = sum(max(4096, -(-int(n) // 4096) * 4096) for n in wanted)
            free = bank["size"] - self._held.get(ch, 0) + gone.get(ch, 0)
            if bank["size"] and need > free:
                out.append(f"channel {ch}: {need} bytes needed, {free} free of "
                           f"{bank['size'] >> 20} MiB in this process")
        return out

    # -- calls -----------------------------------------------------------------------
    def run(self, plan: CallPlan, unit_index: int, timeout_s: float) -> dict[str, Any]:
        if self.broken:
            raise RuntimeCallError(self.broken)
        t0 = time.perf_counter()
        self._check_idle(plan.unit.name)
        operands = [(b.address if b is not None else 0, n) for b, n in plan.entries]
        regs = csr.call_registers(
            unit_index=unit_index, frames=plan.frames, frame_bytes=plan.frame_bytes,
            cfg_user=plan.cfg_user, out_base=plan.out.address,
            out_bytes=plan.out_region_bytes(plan.frames), operands=operands)
        if plan.engine_tables is not None:  # engine arrays: each engine's operand table
            from agentsparse.harness.operator import engines as eng

            regs.update(eng.table_registers(
                [[(b.address if b is not None else 0, n) for b, n in t]
                 for t in plan.engine_tables]))
        for off, value in regs.items():
            if self.regs.get(off) != value:
                self.write(off, value)
                self.regs[off] = value
        want = (self.calls_seen + 1) & 0xFFFF
        timeout = call_timeout(plan.cfg, timeout_s)
        t1 = time.perf_counter()
        self.write(csr.CTRL, 1)
        polls, status = 0, 0
        deadline = t1 + timeout
        while True:
            status = self.read(csr.STATUS)
            polls += 1
            if (status >> csr.CALLS_SHIFT) == want and not status & csr.BUSY:
                break
            if polls % 1024 == 0 and time.perf_counter() > deadline:
                self.last_raw = {"status": status, "polls": polls, "timed_out": True}
                what = (f"{plan.unit.name} call {self.calls} did not finish in {timeout} s "
                        f"(STATUS {status:#x})")
                if self.has_soft_reset:
                    self.soft_reset()  # idle again, or the card is marked unusable
                    raise RuntimeCallError(
                        f"{what}: aborted by a soft reset; the unit is reset and the "
                        "session is usable, the call's output is not")
                self.broken = (
                    f"{what} on a bitstream without soft reset: the kernel may still be "
                    "running, reading this call's inputs and writing its output, so every "
                    f"call on card {self.card} in this process is refused: {RECOVER}")
                raise RuntimeCallError(self.broken)
        t2 = time.perf_counter()
        self.calls_seen = want
        result = self.read(csr.RESULT)
        expected = plan.out_region_bytes(plan.frames)
        self.calls += 1
        self.last_raw = {"status": status, "result": result, "polls": polls}
        if not status & csr.FEED_IDLE:
            raise RuntimeCallError(f"{plan.unit.name}: the unit left input unread "
                                   f"(STATUS {status:#x}); the shell needs a reset: {RECOVER}")
        if result != expected:
            raise RuntimeCallError(f"{plan.unit.name}: produced {result} output bytes, "
                                   f"expected {expected} ({plan.frames} frames)")
        t3 = time.perf_counter()
        return {"host_s": (t1 - t0) + (t3 - t2), "kernel_s": t2 - t1}

    def _check_idle(self, unit: str) -> None:
        """Before a call's registers and START: the kernel idle and at the call count this
        process last saw. The shell ignores a START while busy (``model/shell.py::control``),
        and a call that ended without this process seeing it leaves the count ahead; either
        way the poll would take another call's end for this one's."""
        status = self.read(csr.STATUS)
        calls = status >> csr.CALLS_SHIFT
        if not status & csr.BUSY and calls == self.calls_seen:
            return
        why = (f"{unit}: the kernel is busy before START (STATUS {status:#x})"
               if status & csr.BUSY else
               f"{unit}: STATUS counts {calls} calls, this process saw {self.calls_seen}: "
               "a call ended that this process did not see end")
        if self.has_soft_reset:
            raise RuntimeCallError(f"{why}; the call is refused (sess.soft_reset() clears it)")
        self.broken = (f"{why}; every call on card {self.card} in this process is refused: "
                       f"{RECOVER}")
        raise RuntimeCallError(self.broken)

    def soft_reset(self, timeout_s: float = 1.0) -> dict[str, Any]:
        """Write SOFT_RESET and wait until the shell is idle (op_soft_reset ends a running
        call with done, so the call count advances by one when a call was running). A
        soft reset that does not reach idle marks the card unusable.
        CODED, NOT RUN ON THE CARD: bitstreams built with op_soft_reset exist, this path
        has not been run on one."""
        if not self.has_soft_reset:
            raise RuntimeCallError(no_soft_reset(str(self.xclbin)))
        before = self.read(csr.STATUS)
        self.write(csr.SOFT_RESET, 1)
        deadline = time.perf_counter() + timeout_s
        status = before
        while time.perf_counter() < deadline:
            status = self.read(csr.STATUS)
            if not status & csr.BUSY:
                break
        else:
            self.broken = (f"soft reset did not finish in {timeout_s} s (STATUS {status:#x}): "
                           f"every call on card {self.card} in this process is refused: "
                           f"{RECOVER}")
            raise RuntimeCallError(self.broken)
        self.calls_seen = status >> csr.CALLS_SHIFT
        self.broken = None  # idle and counted again
        self.regs.clear()  # registers kept their values; rewrite them all next call anyway
        return {"status": status, "calls_before": before >> csr.CALLS_SHIFT,
                "calls_after": status >> csr.CALLS_SHIFT}

    def counters(self) -> dict[str, Any]:
        """The last call's counters, checksum and status (42 register reads, 44 with
        ``res_active_cycles``)."""
        c = {}
        for name in config.COUNTERS:
            off = csr.counter_offset(name)
            c[name] = self.read(off) | self.read(off + 4) << 32
        if self.has_active:
            c["res_active_cycles"] = self.read(csr.ACTIVE) | self.read(csr.ACTIVE + 4) << 32
        out = {"counters": c, "checksum": self.read(csr.CHECKSUM)
               | self.read(csr.CHECKSUM + 4) << 32, **self.last_raw,
               "kernel_s_simulated": False}
        if self.engines_n:  # every engine's counters, as fastsim reads them after ACTIVE
            from agentsparse.harness.operator import engines as eng_mod

            for name, off in eng_mod.counter_reads(self.engines_n):
                c[name] = self.read(off) | self.read(off + 4) << 32
            out["engines"] = eng_mod.engine_counters(c, self.engines_n)
        return out

    def close(self) -> None:
        """Free the buffers, close the device, give the lock back: every step runs even
        when an earlier one raises (the first error is raised afterwards). An unusable
        card (:attr:`broken`) warns first: its kernel may still run and write memory."""
        if getattr(self, "broken", None):
            print(f"[runtime] WARNING: card {self.card} closed while unusable ({self.broken}); "
                  "its kernel may still be running and writing into the buffers freed now",
                  file=sys.stderr, flush=True)
        bos, self._bos = list(self._bos), []
        dev, self.dev = getattr(self, "dev", None), None
        try:
            teardown([bo.free for bo in bos] + ([dev.close] if dev is not None else []))
        finally:  # NOTE: also after a failed dev.close, when the process may still hold
            # a device context: the lock goes back regardless (no retry is possible here)
            fds, self._lock_fds = list(getattr(self, "_lock_fds", [])), []
            release_locks(fds)  # every lock, even when one release raises


class CardBackend(Backend):
    """One session's view of the card: its unit (selected per call by ``UNIT_SEL``) on the
    process's shared :class:`_Card` for the bitstream."""

    name = "card"

    def __init__(self, unit: Any, xclbin: str | Path | None = None, card: int = 0,
                 lock: bool | str | Path = True, lock_path: str | Path | None = None,
                 lock_timeout_s: float = 3600.0, timeout_s: float = 60.0,
                 slot_overrides: dict[str, Any] | None = None,
                 unit_params: dict[str, Any] | None = None) -> None:
        if not os.environ.get("XILINX_XRT"):
            raise RuntimeCallError("XILINX_XRT is not set: source /opt/xilinx/xrt/setup.sh "
                                   "in the shell that starts this process")
        if isinstance(lock, str | Path):
            lock_path = lock
            lock = True
        path = Path(xclbin or os.environ.get(XCLBIN_ENV, ""))
        if not path.is_file():
            raise RuntimeCallError(f"no operator bitstream at {str(path) or '(none given)'}"
                                   f": pass xclbin= or set {XCLBIN_ENV}")
        build = json.loads(path.with_name("build.json").read_text())
        units = build["units"]
        if unit.name not in units:
            raise RuntimeCallError(f"unit {unit.name} is not in {path} ({units})")
        eng = build.get("engines") or {}
        # an engine array: the session places engine k's operands on HBM[pcs[k]] and the
        # call writes every engine's operand table (CallPlan.engine_tables)
        self.engine_spec = ({"n": int(eng["n"]), "pcs": list(eng["pcs"]),
                             **({"dispatch": eng["dispatch"]} if eng.get("dispatch") else {})}
                            if eng.get("unit") == unit.name else None)
        fixed = build.get("unit_params", {}).get(unit.name, {})
        wrong = {k: (v, (unit_params or {}).get(k)) for k, v in fixed.items()
                 if unit_params is not None and (unit_params or {}).get(k) != v}
        if wrong:
            raise RuntimeCallError(f"{unit.name}: the bitstream fixes {wrong} "
                                   "(bitstream value, session value)")
        self.unit_index = units.index(unit.name)
        self.timeout_s = call_timeout({}, timeout_s)  # refused unless positive, as elsewhere
        # a kernel linked with --bind: what each shell master reaches (the session's
        # default placement follows it); None on the default binding
        from agentsparse.harness.operator import memory_plan

        self.port_channels = (memory_plan.port_channels(build, config.params(slot_overrides))
                              if build.get("memory") else None)
        self.card = _Card.get(path, card, lock=lock, lock_path=lock_path,
                              lock_timeout_s=lock_timeout_s, slot_overrides=slot_overrides)
        self.device = self.card  # sessions on one card share its memory
        self._bufs: list[Buffer] = []

    def alloc(self, nbytes: int, channel: int) -> Buffer:
        buf = self.card.alloc(nbytes, channel)
        self._bufs.append(buf)
        return buf

    def free(self, buf: Buffer) -> None:
        if buf in self._bufs:
            self._bufs.remove(buf)
        self.card.free(buf)

    def fits(self, sizes: dict[int, list[int]], release: list[Buffer] | None = None
             ) -> list[str]:
        """Why allocations ``{channel: [nbytes, ...]}`` would not fit: each bank's size in
        the bitstream's topology against what this process holds there (an upper bound:
        fragmentation and other processes are not seen)."""
        return self.card.fits(sizes, release or [])

    def run(self, plan: CallPlan) -> dict[str, Any]:
        return self.card.run(plan, self.unit_index, self.timeout_s)

    def counters(self) -> dict[str, Any]:
        return self.card.counters()

    def reset_unit(self) -> dict[str, Any]:
        return self.card.soft_reset()

    def close(self) -> None:
        if self.card is None:
            return
        card, bufs = self.card, list(self._bufs)
        self.card = None  # type: ignore[assignment]
        self._bufs.clear()
        # every buffer, then the card's reference (with the last one, the card and its
        # lock), even when a free raises; the first error is raised afterwards
        teardown([lambda b=b: card.free(b) for b in bufs] + [card.release])
