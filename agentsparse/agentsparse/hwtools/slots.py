"""Host-wide limits on concurrent heavy jobs: vendor tools, and the ASIC flows.

Several agents, and pools inside one command (``asp sweep -j``, the replay harness's
cost step), can start Vivado at the same time; past a few jobs the host runs out of
memory or licences and every job slows down. Each vendor invocation therefore takes one
of N **slot files** first: ``<dir>/slot-<i>`` held with ``fcntl.flock``. A job that finds
every slot held prints a line to stderr naming the holders, repeats it every
:data:`HEARTBEAT_S` seconds, and polls until one frees (or until its wait bound, below).

Slots come in named **pools** (:data:`POOLS`), each with its own size and slot files, so
OpenROAD/ORFS runs are limited host-wide too without taking Vivado's slots:

- ``vendor`` (Vivado, Vitis HLS, v++): the host has site key ``vendor_jobs`` slots, else
  3; slot files ``slot-<i>``. ``ASP_VENDOR_JOBS`` caps how many of them this process
  holds at once (its threads together), never more than the host has.
- ``asic`` (OpenROAD/ORFS post-route, yosys + OpenSTA on ASAP7): ``asic_jobs`` slots,
  else 2, capped per process by ``ASP_ASIC_JOBS``; slot files ``asic-<i>``.
- ``light`` (short vendor jobs: a Vitis HLS run of C simulation and csynth without
  co-simulation, seconds to a few minutes): ``light_jobs`` slots, else 2, capped per
  process by ``ASP_LIGHT_JOBS``; slot files ``light-<i>``. A C simulation does not queue
  behind an hour of place and route in the ``vendor`` pool. Which launch takes which pool
  is :func:`job_pool` (the callers of ``hwtools.launch`` name their job to it).

- ``0`` (either the environment cap or the site size) means "no limit", not "forbidden":
  a job then runs unthrottled.
- The host's size is a property of the host (the site file every process reads); the
  environment variable is a process's own share. Before 2026-11-23 the variable set the
  size too, so a builder that lowered it to run fewer jobs tried only the lowest slot
  files, the ones every process tries first, and queued there while the host's other
  slots stood free; one that raised it made slot files beyond the host's limit.
- ``<dir>``: ``ASP_SLOTS_DIR``, else site key ``job_slots_dir``, else
  ``$XDG_CACHE_HOME/asp-vendor-jobs/slots`` (``~/.cache/...`` without ``XDG_CACHE_HOME``),
  shared by the pools. Created when missing.
- :func:`limit` is also the size of a caller's own thread pool for those jobs (the replay
  cost step), so no command runs more workers than the host will let start.

A crashed holder cannot leak a slot: the kernel drops a ``flock`` when the last file
descriptor on it closes, which process exit does. The lock belongs to the open file, so
a slot fd handed to a detached child (``pass_fds``) keeps the slot held for the child's
whole life (``acquire`` + :meth:`Slot.detach`; the v++ link uses this; a detached slot no
longer counts against the process's cap). One thread never takes two slots of one pool: a
nested ``vendor_slot`` inside a held one is a no-op, so a wrapper calling another wrapper
cannot deadlock at ``N = 1``. A child forked (``os.fork``, ``multiprocessing``) while its
parent holds slots starts with none: it takes its own (the parent's stay the parent's).

**Who holds a slot.** A holder writes ``pid <pid> <tool> since <HH:MM:SS>`` (with
``procs <n>`` when it declared more processes than one, ``slots <i>/<n>`` when it took
several) into the slot file and clears it on release. A slot handed to a detached child
(:meth:`Slot.detach` with the child's ``pid``) is rewritten with the child's pid, so the
holder named is the one that runs (before 2026-11-24 it named the parent, which exits at
once, e.g. ``asp deploy build`` after starting a link). Every message reads the holder
lines of the slots actually locked, and says when a named pid has exited and which live
processes hold the slot's file now (``/proc/<pid>/fd``).

**Fair queueing.** A job that finds every slot held takes a ticket (``queue/<pool>-<ns>-
<pid>-<thread>``, held with ``flock`` so a crashed waiter's ticket is ignored and
removed) and takes a freed slot only when the live tickets before it, with their slot
counts, leave one: the longest waiter gets the next slot, not the one that happens to poll
first. A job that finds a slot free while others wait queues behind them.

**A job of several steps or processes.** ``vendor_slot(tool, slots=n, procs=p)`` takes
``n`` slots of the pool at once (all or none; at most the host's size) and records ``p``
processes (a ``tapa -j 8`` run: one job, eight HLS processes; ``slots`` is what it takes
from the host). Steps of one job inside one ``vendor_slot`` share it (a nested request of
the same thread is a no-op), and :func:`handoff` gives a detached child the slot its
caller already holds, so ``asp deploy build`` keeps one slot from packaging through the
link. ``asp slots run [--slots N] [--procs P] -- CMD`` holds a slot around any command
(``ASP_SLOT_INHERITED`` tells the ``asp`` commands it starts that their pool is held);
``asp slots`` lists the holders and the queue.

**Memory.** A slot is granted only when the host has the memory the job declares
(2026-11-24: a link lost its synthesis to the host's out-of-memory killer when another
builder's job grew beside it). A job declares a **kind** (``link``, ``impl``, ``synth``,
``hls``, ``asic``; :func:`job_kind` guesses it from the tool's name) and needs that kind's
gigabytes (site key ``slot_mem_gb``, a table by kind, else :data:`MEM_GB`; ``mem_gb=``
or ``ASP_SLOT_MEM_GB`` give a job's own figure, ``0`` declaring none). Its holder line
says ``mem <N>G <kind>``. It is admitted when ``MemAvailable`` (``/proc/meminfo``) less
what the holders of every pool are still owed (each holder's declared memory less what
its process tree uses now, never below zero) leaves its need; the check and the lock are
made under ``<dir>/mem.lock``, so two jobs never both count the same free memory. A job
that waits for memory keeps its place in the queue: its ticket carries the memory it
declares, and a job behind it is admitted only when the memory covers both (a large job
is not starved by small ones); the messages say what is short. A need above 90 % of
the host's memory is lowered to that, with a note. Processes outside the slots are seen
only through ``MemAvailable``: what they use now is counted, not what they will grow to.
So a grant also leaves a **margin** (site key ``slot_mem_margin_gb``, else
:data:`MEM_MARGIN_GB` or 10 % of the host, whichever is less; ``0`` turns it off) above
the job's need: 2026-11-25 a link was granted with the host nearly full, a yosys process
outside the slots grew beside it and the out-of-memory killer took the four-hour link.
Need and margin together never ask more than :data:`IDLE_SHARE` of the host (about what an
idle host offers), so the margin never makes a job that fits an idle host wait for ever.

What a job does when it needs a slot is the **slot policy**, ``ASP_SLOT_POLICY``:

- ``wait`` (default): wait as above; ``ASP_SLOT_WAIT_S`` (seconds) bounds the wait, after
  which :class:`SlotBusyError` names every holder. Unset: no bound.
- ``failfast``: :class:`SlotBusyError` at once when every slot is held.
- ``forbid``: :class:`SlotForbiddenError` at once, before any slot file is touched and
  whatever the pool's limit (also at ``0``). The software test tiers run under it, so a
  test that reaches a vendor tool (or a mocked one behind a real slot) fails in
  milliseconds instead of queueing behind another agent's build (``docs/testing.md``).

Usage::

    from agentsparse.hwtools.slots import vendor_slot

    with vendor_slot("vivado"):
        launch.vivado(tcl, tclargs, log=log)

    with vendor_slot("openroad", pool="asic"):
        asic.route(...)
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, TypeVar

from .site import load_site

F = TypeVar("F", bound=Callable[..., Any])

ENV = "ASP_VENDOR_JOBS"
SITE_LIMIT = "vendor_jobs"
SITE_DIR = "job_slots_dir"
DIR_ENV = "ASP_SLOTS_DIR"
POLICY_ENV = "ASP_SLOT_POLICY"
WAIT_ENV = "ASP_SLOT_WAIT_S"
INHERITED_ENV = "ASP_SLOT_INHERITED"  # pools an ancestor holds for this whole process tree
QUEUE_DIR = "queue"
POLICIES = ("wait", "failfast", "forbid")
DEFAULT_JOBS = 3
POLL_S = 1.0
HEARTBEAT_S = 60.0
MEM_ENV = "ASP_SLOT_MEM_GB"
SITE_MEM = "slot_mem_gb"
MEM_LOCK = "mem.lock"
#: the memory a job of each kind needs (GB), when the site's ``slot_mem_gb`` does not say.
#: Measured peaks (Vivado's "Memory (MB): peak", 2026-11): a v++ link of the U280 operator
#: kernel 15.9 GB in implementation, of a large multi-SLR TAPA kernel 26.3 GB, its kernel
#: synthesis 11.7 GB alone and four at once in a link; an out-of-context synthesis of a
#: 66k-LUT unit 4.8 GB.
MEM_GB: dict[str, float] = {"link": 32.0, "impl": 16.0, "synth": 8.0, "hls": 4.0,
                            "asic": 8.0}
#: kinds whose need is per process (``procs``: a ``tapa -j 8`` runs eight HLS processes)
PER_PROCESS_KINDS = ("synth", "hls")
MEM_CAP = 0.9  # of MemTotal: the most a job may ask for
SITE_MARGIN = "slot_mem_margin_gb"
#: GB a grant leaves free above the job's need, for load outside the slots (simulations,
#: proofs, yosys, test gates, other sessions), when the site's ``slot_mem_margin_gb`` does
#: not say: the ``synth`` kind's figure, about one large synthesis outside the slots, and
#: at most :data:`MARGIN_SHARE` of the host (a review found that on a 16 GB host 8 GB of margin made
#: an 8 GB job wait for ever).
MEM_MARGIN_GB = 8.0
MARGIN_SHARE = 0.1
#: need + margin never asks more than this share of the host, about what an idle host
#: offers: the margin never turns a job that fits an idle host into an endless wait
IDLE_SHARE = 0.8


class SlotError(RuntimeError):
    """Base error for host job-slot policy and wait-bound failures."""


class SlotForbiddenError(SlotError):
    """A slot was requested while ``ASP_SLOT_POLICY=forbid``."""


class SlotBusyError(SlotError):
    """Every slot of a pool stayed held past the wait bound (``ASP_SLOT_WAIT_S``, or at
    once under ``ASP_SLOT_POLICY=failfast``)."""


@dataclass(frozen=True)
class Pool:
    """One named limit: environment variable, site key, default size, slot-file prefix."""

    env: str
    site_key: str
    default: int
    prefix: str


POOLS: dict[str, Pool] = {
    "vendor": Pool(ENV, SITE_LIMIT, DEFAULT_JOBS, "slot"),
    "asic": Pool("ASP_ASIC_JOBS", "asic_jobs", 2, "asic"),
    "light": Pool("ASP_LIGHT_JOBS", "light_jobs", 2, "light"),
}

# The vendor launches by class (docs/tools.md). Everything else that takes a slot is the
# ``vendor`` pool's: Vivado synthesis, place and route, checkpoints, packaging, a v++ link,
# a Vitis run that includes co-simulation. Site key ``light_tools`` (a list of these job
# names) replaces the set, ``[]`` sending every job to the vendor pool.
LIGHT_JOBS = ("vitis_hls csim", "vitis_hls csynth", "vitis_hls csim+csynth")


def job_pool(job: str) -> str:
    """The pool a vendor job takes: ``light`` for the short jobs (:data:`LIGHT_JOBS`, or
    the site's ``light_tools``), else ``vendor``. ``job`` is the tool and its steps as the
    caller names them (``"vitis_hls csim+csynth"``, ``"vivado"``)."""
    site = load_site().get("light_tools")
    light = tuple(site) if isinstance(site, list) else LIGHT_JOBS
    return "light" if job in light else "vendor"

def job_kind(tool: str, pool: str = "vendor") -> str:
    """The memory kind of a job by its tool name: ``asic`` for the ASIC pool, ``link``
    for a v++ link or an ``asp deploy build``, ``hls`` for Vitis HLS / TAPA (and the light
    pool), ``impl`` for a place and route or a checkpoint reading, else ``synth``."""
    t = tool.lower()
    if pool == "asic":
        return "asic"
    if "link" in t or "deploy build" in t or t.startswith("v++"):
        return "link"
    if pool == "light" or "hls" in t or "tapa" in t:
        return "hls"
    if "impl" in t or "route" in t or "place" in t or "checkpoint" in t:
        return "impl"
    return "synth"


def mem_table() -> dict[str, float]:
    """GB per job kind: :data:`MEM_GB` updated by the site's ``slot_mem_gb``."""
    site = load_site().get(SITE_MEM)
    out = dict(MEM_GB)
    if isinstance(site, dict):
        for k, v in site.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"site key {SITE_MEM}.{k} must be a number of GB, got "
                                 f"{v!r}") from None
    return out


def mem_margin(total: int | None = None) -> float:
    """GB a grant leaves above the job's need: site ``slot_mem_margin_gb`` as given (``0``:
    none), else :data:`MEM_MARGIN_GB` or :data:`MARGIN_SHARE` of the host's ``total``
    bytes, whichever is less."""
    site = load_site()
    if SITE_MARGIN not in site:
        return min(MEM_MARGIN_GB, MARGIN_SHARE * total / GB) if total else MEM_MARGIN_GB
    raw = site[SITE_MARGIN]
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"site key {SITE_MARGIN} must be a number of GB, got {raw!r}") \
            from None
    if v < 0:
        raise ValueError(f"site key {SITE_MARGIN} must be >= 0 (0: no margin), got {raw!r}")
    return v


def mem_need(tool: str, pool: str = "vendor", kind: str | None = None,
             mem_gb: float | None = None, procs: int = 1) -> tuple[float, str]:
    """(GB, kind) a job declares: ``ASP_SLOT_MEM_GB`` when set, else ``mem_gb``, else its
    kind's figure (:func:`mem_table`; times ``procs`` for a per-process kind)."""
    k = kind or job_kind(tool, pool)
    raw = os.environ.get(MEM_ENV)
    if raw is not None and raw.strip() != "":
        try:
            v = float(raw)
        except ValueError:
            raise ValueError(f"{MEM_ENV} must be a number of GB, got {raw!r}") from None
        if v < 0:
            raise ValueError(f"{MEM_ENV} must be >= 0 (0: no memory check), got {raw!r}")
        return v, k
    if mem_gb is not None:
        if mem_gb < 0:
            raise ValueError(f"mem_gb must be >= 0, got {mem_gb}")
        return float(mem_gb), k
    per = mem_table().get(k, 0.0)
    return per * max(1, int(procs)) if k in PER_PROCESS_KINDS else per, k


def meminfo() -> dict[str, int]:
    """``MemTotal`` and ``MemAvailable`` of ``/proc/meminfo`` in bytes (``{}`` when it
    cannot be read: no memory check)."""
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("MemTotal", "MemAvailable"):
                out[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return {}
    return out


def _proc_table() -> dict[int, tuple[int, int]]:
    """pid -> (parent pid, resident bytes) of every process this user can read."""
    page = os.sysconf("SC_PAGE_SIZE")
    out: dict[int, tuple[int, int]] = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for d in names:
        if not d.isdigit():
            continue
        try:
            text = Path(f"/proc/{d}/stat").read_text()
        except OSError:
            continue
        f = text[text.rfind(")") + 2:].split()
        try:
            out[int(d)] = (int(f[1]), int(f[21]) * page)
        except (IndexError, ValueError):
            continue
    return out


def tree_rss(pid: int, table: dict[int, tuple[int, int]] | None = None) -> int:
    """Resident bytes of ``pid`` and all its descendants."""
    table = _proc_table() if table is None else table
    kids: dict[int, list[int]] = {}
    for p, (pp, _) in table.items():
        kids.setdefault(pp, []).append(p)
    total, todo, seen = 0, [pid], set()
    while todo:
        p = todo.pop()
        if p in seen or p not in table:
            continue
        seen.add(p)
        total += table[p][1]
        todo += kids.get(p, [])
    return total


_MEM = re.compile(r"\bmem (\d+(?:\.\d+)?)G (\w+)")
GB = 1 << 30


def owed(directory: Path) -> list[dict[str, Any]]:
    """The holders of every pool that declared memory: ``{"line", "mem_gb", "kind",
    "pid", "rss", "owed"}`` (bytes; owed = declared less the holder's process tree now,
    at least 0). A holder whose named pid exited is measured by the live processes that
    hold its slot file."""
    rows = []
    table: dict[int, tuple[int, int]] | None = None
    for name, pl in POOLS.items():
        for p in [directory / f"{pl.prefix}-{i}" for i in range(size(name) or limit(name))]:
            if not p.exists() or not _locked(p):
                continue
            try:
                text = p.read_text().strip()
            except OSError:
                continue
            m = _MEM.search(text)
            if not m:
                continue
            table = _proc_table() if table is None else table
            pm = _PID.match(text)
            pids = [int(pm.group(1))] if pm and int(pm.group(1)) in table else \
                file_holders(p, limit=1)
            rss = sum(tree_rss(q, table) for q in pids)
            need = int(float(m.group(1)) * GB)
            rows.append({"line": text, "mem_gb": float(m.group(1)), "kind": m.group(2),
                         "pid": pids[0] if pids else None, "rss": rss,
                         "owed": max(0, need - rss)})
    return rows


def mem_admit(need_gb: float, directory: Path) -> tuple[bool, str]:
    """Whether a job needing ``need_gb`` fits now, with the margin (:func:`mem_margin`)
    left for load outside the slots: (ok, why) with the figures."""
    if need_gb <= 0:
        return True, ""
    info = meminfo()
    if "MemAvailable" not in info:
        return True, "memory not readable (/proc/meminfo): no memory check"
    total = info.get("MemTotal")
    margin = mem_margin(total)
    rows = owed(directory)
    debt = sum(r["owed"] for r in rows)
    free = info["MemAvailable"] - debt
    want = need_gb + margin
    if total:  # the margin never raises a need past what an idle host offers
        want = min(want, max(need_gb, IDLE_SHARE * total / GB))
    ok = free >= want * GB
    why = (f"needs {need_gb:g} GB"
           + (f" and a margin of {want - need_gb:.3g} GB for jobs outside the slots (site "
              f"{SITE_MARGIN}; 0 turns it off)" if want > need_gb else "")
           + f"; {info['MemAvailable'] / GB:.1f} GB available"
           + (f" less {debt / GB:.1f} GB the holders are still owed ("
              + "; ".join(f"pid {r['pid']} {r['kind']} {r['mem_gb']:g} GB, uses "
                          f"{r['rss'] / GB:.1f}" for r in rows if r["owed"]) + ")"
              if debt else "")
            + f" leaves {free / GB:.1f} GB")
    return ok, why


_local = threading.local()
# Slots this process holds per pool (all threads), and the lock guarding the count.
_counts: dict[str, int] = {}
_count_lock = threading.Lock()
_open: set[int] = set()  # fds of held slots, closed in a forked child


def _after_fork_in_child() -> None:
    """A forked child holds no slot: the parent's fds are closed in it (the parent keeps
    its locks) and its count and thread state start empty."""
    global _count_lock
    for fd in list(_open):
        with contextlib.suppress(OSError):
            os.close(fd)
    _open.clear()
    _counts.clear()
    _count_lock = threading.Lock()
    _local.__dict__.clear()


os.register_at_fork(after_in_child=_after_fork_in_child)


def _pool(pool: str) -> Pool:
    try:
        return POOLS[pool]
    except KeyError:
        raise ValueError(f"no job pool {pool!r}; pools: {', '.join(POOLS)}") from None


def _whole(raw: object, source: str, pool: str) -> int:
    try:
        n = int(raw)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        raise ValueError(f"{source} must be a whole number of {pool} jobs, got {raw!r}") \
            from None
    if n < 0:
        raise ValueError(f"{source} must be >= 0 (0 disables the limit), got {n}")
    return n


def size(pool: str = "vendor") -> int:
    """How many slots of ``pool`` the host has: the site key, else the pool's default
    (0: no host limit). The same for every process on the host."""
    pl = _pool(pool)
    return _whole(load_site().get(pl.site_key, pl.default), f"site key {pl.site_key}", pool)


def limit(pool: str = "vendor") -> int:
    """How many jobs of ``pool`` this process may run at once (0: no limit): its cap
    (``ASP_VENDOR_JOBS`` / ``ASP_ASIC_JOBS``) when set, never above the host's
    :func:`size`; else the host's size."""
    pl = _pool(pool)
    host = size(pool)
    raw = os.environ.get(pl.env)
    if raw is None or raw.strip() == "":
        return host
    cap = _whole(raw, pl.env, pool)
    if cap == 0 or host == 0:
        return cap
    return min(cap, host)


def policy() -> str:
    """The slot policy in effect: ``wait``, ``failfast`` or ``forbid``."""
    raw = (os.environ.get(POLICY_ENV) or "wait").strip().lower()
    if raw not in POLICIES:
        raise ValueError(f"{POLICY_ENV} must be one of {', '.join(POLICIES)}, got {raw!r}")
    return raw


def wait_bound() -> float | None:
    """How long a job may wait for a slot, in seconds (None: no bound)."""
    if policy() == "failfast":
        return 0.0
    raw = os.environ.get(WAIT_ENV)
    if raw is None or raw.strip() == "":
        return None
    try:
        bound = float(raw)
    except ValueError:
        raise ValueError(f"{WAIT_ENV} must be a number of seconds, got {raw!r}") from None
    if bound < 0:
        raise ValueError(f"{WAIT_ENV} must be >= 0, got {raw!r}")
    return bound


def slots_dir() -> Path:
    """The directory holding the slot files (not created here)."""
    env = os.environ.get(DIR_ENV)
    if env:
        return Path(env).expanduser()
    configured = load_site().get(SITE_DIR)
    if configured:
        return Path(configured).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "asp-vendor-jobs" / "slots"


class Slot:
    """One held slot, or several taken together (``slots=n``), or a no-op one when the
    limit is off or the thread already holds a slot. ``fds`` are the locked file
    descriptors (``fd`` the first, None for a no-op slot); ``paths`` their files."""

    def __init__(self, fd: int | None, path: Path | None, *, noop: bool = False,
                 pool: str = "vendor", fds: list[int] | None = None,
                 paths: list[Path] | None = None, tool: str = "", since: str = "",
                 mem_gb: float = 0.0, kind: str = "") -> None:
        self.fds = list(fds) if fds is not None else ([] if fd is None else [fd])
        self.paths = list(paths) if paths is not None else ([] if path is None else [path])
        self.noop = noop
        self.pool = pool
        self.tool = tool
        self.since = since
        self.mem_gb = mem_gb
        self.kind = kind

    @property
    def fd(self) -> int | None:
        return self.fds[0] if self.fds else None

    @property
    def path(self) -> Path | None:
        return self.paths[0] if self.paths else None

    def release(self, *, clear: bool = True) -> None:
        """Give the slot(s) back: the holder line is cleared (``clear``; not when a child
        holds the file now) and the fds closed, which drops the locks."""
        if self.fds:
            for fd in self.fds:
                _open.discard(fd)
                if clear:
                    with contextlib.suppress(OSError):
                        os.ftruncate(fd, 0)
                os.close(fd)  # closing the last fd drops the flock
            with _count_lock:
                _counts[self.pool] = max(0, _counts.get(self.pool, 0) - len(self.fds))
            self.fds = []
        if not self.noop and _held().get(self.pool) is self:
            del _held()[self.pool]

    def detach(self, pid: int | None = None) -> None:
        """Stop holding the slot in this process after its fds were handed to a child
        (``subprocess.Popen(..., pass_fds=slot.fds)``): the child's copies keep it. With
        the child's ``pid`` the holder line names the child (it runs on; this process
        may exit at once)."""
        if pid is not None:
            for i, fd in enumerate(self.fds):
                _write_holder(fd, pid, self.tool or "job", self.since,
                              part=(i, len(self.fds)), note=f"started by pid {os.getpid()}",
                              mem=(self.mem_gb, self.kind) if i == 0 else None)
        self.release(clear=False)


def _held() -> dict[str, Slot]:
    """The slot this thread holds in each pool."""
    if not hasattr(_local, "slots"):
        _local.slots = {}
    return _local.slots


def _try_lock(path: Path) -> int | None:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def _locked(path: Path) -> bool:
    """Whether another open file holds ``path``'s lock (a snapshot)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _write_holder(fd: int, pid: int, tool: str, since: str, *, procs: int = 1,
                  part: tuple[int, int] = (0, 1), note: str = "",
                  mem: tuple[float, str] | None = None) -> None:
    line = f"pid {pid} {tool} since {since}"
    if mem and mem[0] > 0:  # on the job's first slot only: counted once
        line += f" mem {mem[0]:g}G {mem[1] or 'job'}"
    if procs > 1:
        line += f" procs {procs}"
    if part[1] > 1:
        line += f" slots {part[0] + 1}/{part[1]}"
    if note:
        line += f" ({note})"
    with contextlib.suppress(OSError):
        os.ftruncate(fd, 0)
        os.pwrite(fd, (line + "\n").encode(), 0)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return "?"
    words = raw.rstrip(b"\0").split(b"\0")
    return " ".join(w.decode(errors="replace") for w in words)[:80]


def file_holders(path: Path, limit: int = 3) -> list[int]:
    """The live processes with ``path`` open (``/proc/<pid>/fd``; the processes this user
    may read), lowest pid first: who holds a slot whose named holder exited (a detached
    link's tree inherits the slot's fd)."""
    try:
        target = os.stat(path)
    except OSError:
        return []
    found: list[int] = []
    try:
        pids = sorted(int(d) for d in os.listdir("/proc") if d.isdigit())
    except OSError:
        return []
    for pid in pids:
        fd_dir = f"/proc/{pid}/fd"
        try:
            names = os.listdir(fd_dir)
        except OSError:
            continue
        for name in names:
            try:
                st = os.stat(f"{fd_dir}/{name}")
            except OSError:
                continue
            if st.st_ino == target.st_ino and st.st_dev == target.st_dev:
                found.append(pid)
                break
        if len(found) >= limit:
            break
    return found


_PID = re.compile(r"^pid (\d+) ")


def _holders(paths: list[Path], *, scan: bool = True) -> list[str]:
    """The holder lines of the slots of ``paths`` that are locked now (a free slot's old
    line is not a holder). A named pid that has exited is said so, with the live processes
    holding the file (``scan``)."""
    out = []
    for p in paths:
        if not _locked(p):
            continue
        try:
            text = p.read_text().strip()
        except OSError:
            text = ""
        m = _PID.match(text)
        if not text:
            text = f"{p.name}: held, no holder line"
        elif m and not _alive(int(m.group(1))):
            live = file_holders(p) if scan else []
            text += (f" [pid {m.group(1)} has exited; the slot is held by "
                     + (", ".join(f"pid {q} ({_cmdline(q)})" for q in live) if live else
                        "a process it started (not readable here)") + "]")
        out.append(text)
    return out


def _forbidden(tool: str, pool: str) -> SlotForbiddenError:
    return SlotForbiddenError(
        f"{tool!r} asked for a host {pool!r} slot while {POLICY_ENV}=forbid (a software "
        f"test tier, or a run that must not start vendor tools). In a test: mark it "
        f"@pytest.mark.vendor (tier nightly), mock the tool boundary, or give it a private "
        f"slot directory (the isolated_slots fixture in tests/conftest.py); see "
        f"docs/testing.md.")


# ── the queue ────────────────────────────────────────────────────────────────────────────


class _Ticket:
    """A waiter's place in its pool's queue: a file under ``<dir>/queue`` whose name orders
    it (arrival time) and carries its slot count, locked while the waiter lives."""

    def __init__(self, directory: Path, pool: str, need: int, tool: str,
                 mem: float = 0.0) -> None:
        qdir = directory / QUEUE_DIR
        qdir.mkdir(parents=True, exist_ok=True)
        self.name = (f"{pool}-{time.time_ns():020d}-{os.getpid()}-"
                     f"{threading.get_ident() % 100000:05d}-n{need}"
                     + (f"-m{mem:g}" if mem > 0 else ""))
        self.path = qdir / self.name
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        os.write(self.fd, f"pid {os.getpid()} {tool} waits since "
                 f"{time.strftime('%H:%M:%S')}\n".encode())
        _open.add(self.fd)

    def ahead(self) -> int:
        """The slots the live tickets before this one wait for (dead ones removed)."""
        return sum(k for name, k, _line in _queue(self.path.parent, self.name.split("-")[0])
                   if name < self.name)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.path.unlink()
        _open.discard(self.fd)
        with contextlib.suppress(OSError):
            os.close(self.fd)


def _queue(qdir: Path, pool: str) -> list[tuple[str, int, str]]:
    """The live tickets of ``pool`` in arrival order: (name, slots, waiter line); a ticket
    no live waiter holds is removed."""
    out = []
    try:
        names = sorted(n for n in os.listdir(qdir) if n.startswith(pool + "-"))
    except OSError:
        return []
    for name in names:
        path = qdir / name
        if not _locked(path):
            with contextlib.suppress(OSError):
                path.unlink()  # its waiter crashed (or just left)
            continue
        m = re.search(r"-n(\d+)(?:-m[\d.]+)?$", name)
        try:
            line = path.read_text().strip()
        except OSError:
            line = ""
        out.append((name, int(m.group(1)) if m else 1, line))
    return out


def _mem_ahead(directory: Path, pool: str, ticket: _Ticket | None) -> float:
    """GB the live tickets of ``pool`` before ``ticket`` (all of them when it has none)
    declare: memory they are first in line for."""
    total = 0.0
    for name, _, _ in _queue(directory / QUEUE_DIR, pool):
        if ticket is not None and name >= ticket.name:
            continue
        m = re.search(r"-m([\d.]+)$", name)
        total += float(m.group(1)) if m else 0.0
    return total


def _free(paths: list[Path]) -> int:
    return sum(1 for p in paths if not _locked(p))


def acquire(tool: str = "vendor", *, stream: TextIO | None = None,
            poll_s: float = POLL_S, pool: str = "vendor",
            timeout_s: float | None = None, slots: int = 1, procs: int = 1,
            kind: str | None = None, mem_gb: float | None = None) -> Slot:
    """Take ``slots`` slots of ``pool`` (all or none), waiting while too few are free: a
    message to ``stream`` (default stderr) naming the holders, repeated every
    :data:`HEARTBEAT_S` seconds, and a place in the pool's queue (the longest waiter is
    served first). ``procs``: the processes the job runs (recorded in the holder line).
    ``kind`` / ``mem_gb``: the memory it declares (:func:`mem_need`); the slot is taken
    only when the host has it (module docstring, "Memory").

    ``timeout_s`` bounds the wait (default :func:`wait_bound`); past it
    :class:`SlotBusyError` names the holders. Under ``ASP_SLOT_POLICY=forbid``
    :class:`SlotForbiddenError` is raised at once. The caller releases the slot with
    :meth:`Slot.release`; prefer :func:`vendor_slot`.
    """
    pl = _pool(pool)
    if pool in _held():
        return Slot(None, None, noop=True, pool=pool)
    if policy() == "forbid":
        raise _forbidden(tool, pool)
    if pool in _inherited():
        return Slot(None, None, noop=True, pool=pool)  # an ancestor holds it for the tree
    bound = wait_bound() if timeout_s is None else timeout_s
    n = limit(pool)
    if n == 0:
        return Slot(None, None, noop=True, pool=pool)
    stream = stream if stream is not None else sys.stderr
    directory = slots_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[asp] cannot create the vendor slot directory {directory} ({exc}); "
              f"running {tool} without the host-wide limit", file=stream, flush=True)
        return Slot(None, None, noop=True, pool=pool)
    host = size(pool) or n  # the host's slot files: all of them are tried
    need = max(1, int(slots))
    if need > min(host, n):
        print(f"[asp] {tool} asks for {need} {pool} slots; the host has {host} and this "
              f"process may hold {n}: it takes {min(host, n)}", file=stream, flush=True)
        need = min(host, n)
    paths = [directory / f"{pl.prefix}-{i}" for i in range(host)]
    mem, mkind = mem_need(tool, pool, kind, mem_gb, procs)
    total = meminfo().get("MemTotal")
    if total and mem * GB > MEM_CAP * total:
        print(f"[asp] {tool} declares {mem:g} GB; the host has {total / GB:.0f} GB: it "
              f"waits for {MEM_CAP * total / GB:.0f} GB ({MEM_CAP:.0%})", file=stream,
              flush=True)
        mem = round(MEM_CAP * total / GB, 1)
    told = False
    short = ""  # why the memory does not fit, when that is what the job waits for
    ticket: _Ticket | None = None
    started = last_told = time.monotonic()
    try:
        while True:
            capped = False
            short = ""
            with _count_lock:
                mine = _counts.get(pool, 0)
                if mine + need > n:
                    capped = True  # this process holds its share: wait for one of its own
                elif bound == 0.0 or _may_take(directory, pool, ticket, need, paths):
                    got, short = _take(paths, need, mem, mkind, directory, tool, procs,
                                       ahead=0.0 if bound == 0.0 or mem <= 0 else
                                       _mem_ahead(directory, pool, ticket))
                    if got:
                        since = got[0][2]
                        for fd, _, _ in got:
                            _open.add(fd)
                        _counts[pool] = mine + need
                        slot = Slot(None, None, pool=pool, fds=[fd for fd, _, _ in got],
                                    paths=[q for _, q, _ in got], tool=tool, since=since,
                                    mem_gb=mem, kind=mkind)
                        _held()[pool] = slot
                        if told:
                            print(f"[asp] got {pool} slot "
                                  f"{', '.join(q.name for _, q, _ in got)}; starting {tool}",
                                  file=stream, flush=True)
                        return slot
            if ticket is None and not capped and bound != 0.0:
                ticket = _Ticket(directory, pool, need, tool, mem)
            elif ticket is not None and capped:  # waits for its own process, not the host:
                ticket.close()  # its place would hold up the host's queue
                ticket = None
            now = time.monotonic()
            waited = now - started
            why = (f"this process holds {mine} of its {n} {pool!r} slots ({pl.env} = {n})"
                   if capped else f"a {pool!r} slot is free but the memory is short: "
                   f"{short}" if short else f"all {host} {pool!r} slots under {directory} held"
                   if need == 1 else f"fewer than {need} of the {host} {pool!r} slots "
                   f"under {directory} free")
            if bound is not None and waited >= bound:
                who = "; ".join(_holders(paths)) or "holders unknown"
                raise SlotBusyError(
                    f"{tool!r} found {why} for {waited:.0f} s (bound {bound:g} s: "
                    f"{WAIT_ENV} / {POLICY_ENV}): {who}")
            if not told:
                who = "; ".join(_holders(paths))
                print(f"[asp] {tool} waits for {'a' if need == 1 else need} {pool} "
                      f"slot{'s' if need > 1 else ''}: " +
                      (f"this process holds {mine} of its {n} ({pl.env} = {n})" if capped
                       else f"memory: {short}" if short
                       else f"{host - _free(paths)} of {host} held under {directory} "
                       f"(site {pl.site_key} = {host})")
                      + (f": {who}" if who else "")
                      + (f"; {_place(ticket)}" if ticket else ""), file=stream, flush=True)
                told = True
            elif now - last_told >= HEARTBEAT_S:
                who = "; ".join(_holders(paths))
                print(f"[asp] {tool} still waiting ({waited:.0f} s) for a {pool} slot"
                      + (f" (memory: {short})" if short else "")
                      + (f": {who}" if who else "")
                      + (f"; {_place(ticket)}" if ticket else ""), file=stream, flush=True)
                last_told = now
            time.sleep(poll_s if bound is None else max(0.0, min(poll_s, bound - waited)))
    finally:
        if ticket is not None:
            ticket.close()


def _place(ticket: _Ticket) -> str:
    ahead = [t for t in _queue(ticket.path.parent, ticket.name.split("-")[0])
             if t[0] < ticket.name]
    return (f"{len(ahead)} waiter(s) ahead in the queue" if ahead else
            "first in the queue")


def _may_take(directory: Path, pool: str, ticket: _Ticket | None, need: int,
              paths: list[Path]) -> bool:
    """Whether a waiter may take ``need`` slots now: the live tickets before it (all of
    them when it has none yet) leave ``need`` of the free slots."""
    if ticket is None:
        ahead = sum(k for _, k, _ in _queue(directory / QUEUE_DIR, pool))
    else:
        ahead = ticket.ahead()
    if ahead == 0:
        return True
    return _free(paths) - ahead >= need


def _take(paths: list[Path], need: int, mem: float, kind: str, directory: Path,
          tool: str, procs: int, ahead: float = 0.0
          ) -> tuple[list[tuple[int, Path, str]], str]:
    """Lock ``need`` slots and write their holder lines, when the memory ``mem`` (GB) fits
    (:func:`mem_admit`) beside the ``ahead`` GB the waiters before it declared: ([(fd,
    path, since)], "") or ([], why the memory is short). The memory check, the locks and
    the holder lines are made under ``mem.lock``, so the next job's check sees this one's
    declaration."""
    lock_fd = None
    if mem > 0:
        lock_fd = os.open(directory / MEM_LOCK, os.O_RDWR | os.O_CREAT, 0o666)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        if mem > 0 and _free(paths) >= need:
            ok, why = mem_admit(mem + ahead, directory)
            if not ok:
                return [], why + (f" ({ahead:g} GB of the need are the waiters' before it)"
                                  if ahead else "")
        got = _lock_n(paths, need)
        since = time.strftime("%H:%M:%S")
        for i, (fd, _) in enumerate(got):
            _write_holder(fd, os.getpid(), tool, since, procs=procs, part=(i, need),
                          mem=(mem, kind) if i == 0 else None)
        return [(fd, q, since) for fd, q in got], ""
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


def _lock_n(paths: list[Path], need: int) -> list[tuple[int, Path]]:
    """``need`` of ``paths`` locked, or none (what was locked is let go)."""
    got: list[tuple[int, Path]] = []
    for path in paths:
        fd = _try_lock(path)
        if fd is not None:
            got.append((fd, path))
            if len(got) == need:
                return got
    for fd, _ in got:
        os.close(fd)
    return []


def _inherited() -> set[str]:
    return {p.strip() for p in (os.environ.get(INHERITED_ENV) or "").split(",") if p.strip()}


@contextmanager
def vendor_slot(tool: str = "vendor", *, stream: TextIO | None = None,
                poll_s: float = POLL_S, pool: str = "vendor",
                timeout_s: float | None = None, slots: int = 1,
                procs: int = 1, kind: str | None = None,
                mem_gb: float | None = None) -> Iterator[Slot]:
    """Hold ``slots`` host-wide slots of ``pool`` for the duration of the block (see
    :func:`acquire` for the wait, the queue, the memory and the slot policy). Steps of one
    job inside the block share it: the same thread's nested requests are no-ops."""
    slot = acquire(tool, stream=stream, poll_s=poll_s, pool=pool, timeout_s=timeout_s,
                   slots=slots, procs=procs, kind=kind, mem_gb=mem_gb)
    try:
        yield slot
    finally:
        slot.release()


def holding(tool: str, *, pool: str = "vendor", kind: str | None = None) -> Callable[[F], F]:
    """A decorator: the function runs inside :func:`vendor_slot` (one job of several
    vendor steps keeps its slot between them; ``kind``: the memory the whole job
    declares, e.g. ``link`` for ``asp deploy build`` from packaging on)."""
    def wrap(func: F) -> F:
        @functools.wraps(func)
        def run(*args: Any, **kw: Any) -> Any:
            with vendor_slot(tool, pool=pool, kind=kind):
                return func(*args, **kw)
        return run  # type: ignore[return-value]
    return wrap


def handoff(tool: str = "vendor", *, pool: str = "vendor",
            stream: TextIO | None = None, kind: str | None = None) -> Slot:
    """The slot(s) to hand a detached child (``pass_fds=slot.fds``, then
    :meth:`Slot.detach` with its pid): the slot this thread already holds in ``pool``
    (the job's own, e.g. ``asp deploy build`` from packaging to the link: no other job
    takes the slot between its steps), else a new one (:func:`acquire`). An inherited
    pool (``ASP_SLOT_INHERITED``) is not handed on: the ancestor's slot ends with its
    command, the detached child takes its own."""
    held = _held().get(pool)
    if held is not None and held.fds:
        if tool and held.tool != tool:
            held.tool = f"{held.tool}, then {tool}" if held.tool else tool
        return held
    saved = os.environ.pop(INHERITED_ENV, None)
    try:
        return acquire(tool, pool=pool, stream=stream, kind=kind)
    finally:
        if saved is not None:
            os.environ[INHERITED_ENV] = saved


def _margin_or_error(total: int | None) -> float | str:
    """The margin, or the site file's error as text (``asp slots`` is how a bad value is
    found, so it must not fail on it)."""
    try:
        return round(mem_margin(total), 1)
    except ValueError as exc:
        return str(exc)


def status(pool: str | None = None) -> dict[str, Any]:
    """Per pool: its size, the slots held now with their holder lines (exited holders
    said so) and the waiters in queue order (``asp slots``)."""
    directory = slots_dir()
    out: dict[str, Any] = {"dir": str(directory), "pools": {}}
    info = meminfo()
    rows = owed(directory) if directory.is_dir() else []
    out["memory"] = {"total_gb": round(info.get("MemTotal", 0) / GB, 1),
                     "available_gb": round(info.get("MemAvailable", 0) / GB, 1),
                     "owed_gb": round(sum(r["owed"] for r in rows) / GB, 1),
                     "margin_gb": _margin_or_error(info.get("MemTotal")),
                     "per_kind_gb": mem_table(),
                     "holders": [{k: (round(v / GB, 1) if k in ("rss", "owed") else v)
                                  for k, v in r.items() if k != "line"} for r in rows]}
    for name in ([pool] if pool else list(POOLS)):
        pl = _pool(name)
        host = size(name)
        paths = [directory / f"{pl.prefix}-{i}" for i in range(host)]
        out["pools"][name] = {
            "size": host, "held": _holders(paths) if directory.is_dir() else [],
            "free": _free(paths) if directory.is_dir() else host,
            "queue": [line or qname for qname, _, line in _queue(directory / QUEUE_DIR, name)]}
    return out


def run_command(cmd: list[str], *, pool: str = "vendor", slots: int = 1, procs: int = 1,
                name: str | None = None, timeout: float | None = None,
                cwd: str | Path | None = None, kind: str | None = None,
                mem_gb: float | None = None) -> int:
    """``asp slots run``: hold ``slots`` slots of ``pool`` while ``cmd`` runs (output
    passed through), for a vendor job started outside ``asp`` (a TAPA flow, a script of
    several steps). The command's own ``asp`` calls see the pool as held
    (``ASP_SLOT_INHERITED``) instead of queueing behind their parent."""
    from . import launch
    from .site import subprocess_env

    tool = name or " ".join(Path(cmd[0]).name.split()[:1] + cmd[1:3])
    with vendor_slot(tool, pool=pool, slots=slots, procs=procs, kind=kind, mem_gb=mem_gb):
        env = subprocess_env()
        env[INHERITED_ENV] = ",".join(sorted(_inherited() | {pool}))
        try:  # passed through when this process has real streams, else captured
            streams: dict[str, Any] = {"stdout": sys.stdout.fileno(),
                                       "stderr": sys.stderr.fileno()}
        except (AttributeError, OSError, ValueError):
            streams = {}
        r = launch.run(Path(cmd[0]).name, cmd[1:], exe=shutil.which(cmd[0]) or cmd[0],
                       cwd=cwd, env=env, timeout=timeout or launch.LONG_TIMEOUT_S, **streams)
    if not streams:
        sys.stdout.write(r.stdout or "")
        sys.stderr.write(r.stderr or "")
    if r.returncode is None:
        print(f"[asp] {tool}: {r.why()}", file=sys.stderr)
        return 124 if r.timed_out else 127
    return int(r.returncode)


def in_use(pool: str = "vendor") -> int:
    """How many slots of ``pool`` are held right now (a snapshot, for ``asp check`` style
    reports)."""
    pl = _pool(pool)
    n = size(pool) or limit(pool)
    directory = slots_dir()
    if n == 0 or not directory.is_dir():
        return 0
    busy = 0
    for i in range(n):
        path = directory / f"{pl.prefix}-{i}"
        if not path.exists():
            continue
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            busy += 1
        finally:
            os.close(fd)
    return busy


def workers(pool: str = "vendor", jobs: int | None = None) -> int:
    """Threads a command should use for its own ``pool`` jobs: the host-wide limit (at
    least 1), or ``jobs`` (at least 1) when the limit is off; never more than ``jobs``."""
    n = limit(pool)
    if n == 0:
        return max(1, jobs or 1)
    return max(1, min(n, jobs)) if jobs else n
