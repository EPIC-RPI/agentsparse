"""cocotb/Verilator testbench runner with structured results.

Runs a testbench directory laid out per agentsparse-hw-template (a Makefile including
cocotb's Makefile.sim) and returns a JSON-serializable verdict. cocotb's ``make`` can exit
0 even when tests fail, so the verdict is always taken from ``results.xml``, never the exit
code alone.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from agentsparse.memplan.card import CardError as _CardError
from agentsparse.memplan.card import load as _load_card

from . import launch
from ._probe import probe

# The DRAM bank map of one U280 HBM pseudo-channel (row | 16 banks | 1 KiB column, the
# pattern repeating every 16 KiB), from the card's data file (memplan/data/u280.toml).
_U280 = _load_card("u280")
_HBM = _U280.memory("HBM")
if not (_HBM.bank_period and _HBM.bank_page):
    raise _CardError(f"card data {_U280.path}: HBM has no bank_period and bank_page (the "
                     "simulation presets' bank map)")
U280_BANK_MAP = {"row_bytes": _HBM.bank_period, "bank_page_bytes": _HBM.bank_page,
                 "banks": _HBM.bank_period // _HBM.bank_page}

LOG_TAIL_LINES = 40


def check() -> dict[str, Any]:
    """Report tool availability and versions on this host."""
    out: dict[str, Any] = {"ok": True}
    for tool in ("verilator", "make", "cocotb-config"):
        out[tool] = probe(tool)
        out["ok"] = out["ok"] and out[tool]["ok"]
    return out


def provenance() -> dict[str, Any]:
    """Tool versions to stamp into every simulation result."""
    return {tool: probe(tool)["version"] for tool in ("verilator", "cocotb-config")}


# A bench error: a failure whose exception (cocotb's results.xml names its type) is of a
# kind that stops a bench before it compares anything: a file it could not open, an import
# of the golden model, a name or a syntax error. Matched by class (a builtin's subclasses
# included, so FileNotFoundError is an OSError); a name that is no builtin exception (a
# protocol checker's, cocotb's SimFailure when an HDL assertion ends the simulation, the
# harnesses' own AssertionError subclasses) is a failed check. When in doubt, a check.
BENCH_ERRORS = (OSError, ImportError, NameError, SyntaxError)
# ... except a timeout: an OSError to Python, but a bench raises it when the design never
# answers (harness/replay/sim/env.py, "no done after N cycles"): a hang, a failed check
NOT_BENCH_ERRORS = (TimeoutError,)


def failure_kind(type_name: str | None) -> str:
    """``"error"`` for a bench error (:data:`BENCH_ERRORS`), else ``"check"``."""
    import builtins

    cls = getattr(builtins, (type_name or "").rsplit(".", 1)[-1], None)
    return ("error" if isinstance(cls, type) and issubclass(cls, BENCH_ERRORS)
            and not issubclass(cls, NOT_BENCH_ERRORS) else "check")


def bench_error_metrics(verdict: dict[str, Any]) -> dict[str, Any]:
    """The record metrics of a cocotb run's bench errors (results contract, ``sim_rtl``):
    ``tests_errored`` and ``failed`` (the tests that failed a check) when a test broke on a
    bench error, else nothing. Every writer of a cocotb record adds them."""
    errored = int(verdict.get("errored") or 0)
    if not errored:
        return {}
    return {"tests_errored": (errored, "count"),
            "failed": (int(verdict.get("failed") or 0) - errored, "count")}


def parse_results_xml(path: str | Path) -> dict[str, Any]:
    """Parse a cocotb junit results.xml into a verdict dict: ``failed`` counts the failing
    tests, ``errored`` those of them that broke on a bench error only (no failed check;
    :func:`failure_kind`), and each entry of ``failures`` has its ``kind`` (``check`` or
    ``error``)."""
    tree = ET.parse(path)
    cases = tree.findall(".//testcase")
    failures = []
    failing = errored = 0
    for case in cases:
        kinds = []
        for fail in list(case.findall("failure")) + list(case.findall("error")):
            kind = failure_kind(fail.get("type"))  # <failure> and <error> alike
            kinds.append(kind)
            failures.append({
                "test": f"{case.get('classname', '')}.{case.get('name', '')}",
                "message": (fail.get("message") or "")[:500],
                "kind": kind,
            })
        if kinds:
            failing += 1
            errored += "check" not in kinds
    return {
        "ok": bool(cases) and not failures,
        "tests": len(cases),
        "passed": len(cases) - failing,
        "failed": failing,
        "errored": errored,
        "failures": failures,
    }


def run_testbench(
    tb_dir: str | Path, *, sim: str = "verilator", timeout: int = 1200
) -> dict[str, Any]:
    """Run one cocotb testbench directory; verdict from its results.xml."""
    tb_dir = Path(tb_dir)
    if not (tb_dir / "Makefile").exists():
        return {"ok": False, "error": f"no Makefile in {tb_dir}"}

    started = time.monotonic()
    proc = launch.make(["-s", f"SIM={sim}"], cwd=tb_dir, timeout=timeout)
    duration = round(time.monotonic() - started, 2)
    log_tail = "\n".join((proc.output or proc.why()).splitlines()[-LOG_TAIL_LINES:])

    results = sorted(tb_dir.rglob("results.xml"), key=lambda p: p.stat().st_mtime)
    if not results:
        return {
            "ok": False,
            "error": "no results.xml produced (build failure?)",
            "returncode": proc.returncode,
            "duration_s": duration,
            "log_tail": log_tail,
        }
    verdict = parse_results_xml(results[-1])
    verdict.update(
        {
            "ok": verdict["ok"] and proc.returncode == 0,
            "tb_dir": str(tb_dir),
            "duration_s": duration,
            "log_tail": log_tail if not verdict["ok"] else "",
            "tools": provenance(),
        }
    )
    return verdict


# ── Behavioural AXI read memory (T1) ────────────────────────────────────────────────────


class SharedBank:
    """One memory bank several :class:`AxiReadMemory` masters read (a DDR bank bound to
    more than one master: ``operator/memory_plan.py`` ``DDR_SHARE``). Each burst a master
    accepts is served when it is ready and the bank is free; it then holds the bank for
    ``beat`` cycles per beat, plus ``switch`` cycles when the bank last served another
    master (the cost of turning between two masters' streams), a turn costing at most
    ``turn_beat`` cycles per beat of the burst (a short burst's turn is cheaper), and for
    at least ``floor`` cycles in all. The first beat of the burst is due at that service
    start (the master's own port still gives at most one beat a cycle). A bank of one
    master is never built: its model is the master's alone. ``turn_beat`` = :data:`NO_CAP`
    and ``floor`` = 0 are the two-constant form (beat, switch)."""

    NO_CAP = 1e30

    def __init__(self, beat: float, switch: float, turn_beat: float = NO_CAP,
                 floor: float = 0.0) -> None:
        self.beat, self.switch = float(beat), float(switch)
        self.turn_beat, self.floor = float(turn_beat), float(floor)
        self.free = 0.0
        self.last: int | None = None
        self.bursts = 0
        self.switches = 0

    def serve(self, who: int, ready: float, beats: int) -> float:
        start = max(float(ready), self.free)
        turn = self.last is not None and self.last != who
        cost = beats * self.beat + (min(self.switch, self.turn_beat * beats) if turn else 0.0)
        self.free = start + max(cost, self.floor)
        self.switches += int(turn)
        self.bursts += 1
        self.last = who
        return start


class AxiReadMemory:
    """Cycle-stepped behavioural model of an AXI read slave with HBM-like response behaviour.

    Pure Python, no simulator dependency: a driver (the template's cocotb
    ``flavors/rtl/tb/common/axi_mem_model.py``, or plain Python in a unit test) calls
    :meth:`begin_cycle` to get the slave's outputs for the cycle, samples the master, and
    calls :meth:`end_cycle` with the master's AR/R handshake inputs.

    - Per-ID response queues: same-ID bursts return strictly in order (the AXI guarantee a
      single-ID-per-stream gather relies on); ACROSS IDs, ready bursts are picked at random
      and may interleave mid-burst with probability ``interleave_p`` (legal AXI, worst
      case for a gather).
    - ``latency`` + ``jitter`` cycles from AR acceptance to the first beat; ``ar_ready_p``
      AR-ready stalls; ``r_offer_p`` R-offer gaps; ``max_outstanding`` caps accepted bursts
      (AR-ready drops at the cap — the platform's own acceptance queue).
    - Checks every AR: beat-aligned, mapped, at most ``max_burst_beats``, never across a
      ``page_bytes`` boundary.
    - Ground truth: per-cycle bus occupancy (``occ_history``), the AR log
      ``(id, addr, beats)``, R-beat cycle stamps, and :meth:`stats`.

    - Locality (``row_bytes``, ``row_hit_saving``): a burst that starts in the same aligned
      ``row_bytes`` row as the previously accepted burst is ready ``row_hit_saving`` cycles
      earlier (``row_hits`` in :meth:`stats`).
    - Banks (``bank_page_bytes``, ``banks``, ``bank_cycle``): addresses map row | bank |
      column; a burst to a bank whose open row differs re-opens it, and one bank re-opens
      at most once per ``bank_cycle`` cycles, so the burst waits (``activations``,
      ``bank_wait_cycles``). With ``row_open`` the bank stays busy after a re-open for at
      least ``row_open + beats x dram_beat`` cycles (``beats`` the burst's beats in that
      bank): activate, read and precharge of a long burst outlast the row cycle. All are
      off by default; :meth:`preset` ``hbm_u280_banks`` sets the first two,
      ``hbm_u280_banks2`` all three.

    :meth:`hbm_u280` is the preset calibrated on measured U280 HBM2 behaviour (one
    pseudo-channel through the Vitis platform at 300 MHz: at most 17 outstanding read
    bursts, an 86-cycle round trip — the constants behind the ``axi3_hbm_pc_256`` profile of
    :mod:`agentsparse.estimators.hbm_pricing`, whose run-length table it reproduces within
    5 %); it is the harness default and reproduces every earlier result. ``hbm_u280_banks``
    adds the bank structure measured on the card (above). Memory-model numbers are T1:
    label them so, never "silicon".
    """

    HBM_U280 = {
        "beat_bytes": 32,
        "latency": 86,
        "jitter": 8,
        "max_outstanding": 17,
        "max_burst_beats": 16,
        "calibration": {
            "source": "earlier unpublished in-house measurements on this card: a fetch "
            "engine on the U280, sink mode, 32k vectors, 300 MHz (2026-07): port "
            "efficiency 54.5 / 95.5 / 99.6 / 98.5 % at same-tier run length 1 / 4 / 8 / 32; "
            "occ_max 17 at every credit depth",
            "runlength_efficiency": {1: 0.545, 4: 0.955, 8: 0.996, 32: 0.985},
        },
    }

    def __init__(
        self,
        mem: dict[int, bytes],
        *,
        beat_bytes: int = 32,
        n_ids: int = 1,
        latency: int = 100,
        jitter: int = 0,
        max_outstanding: int | None = None,
        ar_ready_p: float = 1.0,
        r_offer_p: float = 1.0,
        interleave_p: float = 0.0,
        max_burst_beats: int = 16,
        page_bytes: int = 4096,
        row_bytes: int | None = None,
        row_hit_saving: int = 0,
        bank_page_bytes: int | None = None,
        banks: int = 16,
        bank_cycle: int = 0,
        row_open: float = 0.0,
        dram_beat: float = 0.0,
        seed: int = 0,
        calibration: dict[str, Any] | None = None,
    ) -> None:
        import random
        from collections import deque

        self.mem = mem
        self.beat_bytes = beat_bytes
        self.latency = latency
        self.jitter = jitter
        self.max_outstanding = max_outstanding
        self.ar_ready_p = ar_ready_p
        self.r_offer_p = r_offer_p
        self.interleave_p = interleave_p
        self.max_burst_beats = max_burst_beats
        self.page_bytes = page_bytes
        self.row_bytes = row_bytes
        self.row_hit_saving = row_hit_saving
        self.calibration = calibration
        self.bank_page_bytes = bank_page_bytes
        self.banks = banks
        self.bank_cycle = bank_cycle
        self.row_open = row_open
        self.dram_beat = dram_beat
        self._open_row: int | None = None  # row window of the last accepted burst
        self.row_hits = 0
        self._bank_row: dict[int, int] = {}  # bank -> its open row
        self._bank_free: dict[int, int] = {}  # bank -> first cycle it can open another row
        self.activations = 0
        self.bank_wait_cycles = 0
        self.rng = random.Random(seed)
        self.queues: dict[int, Any] = {i: deque() for i in range(n_ids)}
        self.occupancy = 0
        self.occ_history: list[int] = []
        self.ar_log: list[tuple[int, int, int]] = []
        self.r_beat_cycles: list[int] = []
        self.cycle = 0
        self._cur_id: int | None = None
        self._arready = False
        # (bank, this master's index): a bank shared with other masters (SharedBank)
        self.share: tuple[SharedBank, int] | None = None

    # hbm_u280 plus the DRAM's bank structure, calibrated on the memory-path example's card
    # sweep (2026-11-20). Structure read off the stride sweep and the window shuffles: row |
    # 16 banks | 1 KiB column (16 KiB strides serialize on one bank, 8 KiB strides on two;
    # random order is fast inside a 16 KiB window and slow across 64 KiB). Two constants
    # fitted, one point each: row_hit_saving on stride-2 4-beat blocks, bank_cycle on
    # 16 KiB-stride 4-beat blocks; 40 card points held out (harness memory_path/README.md,
    # *Locality*). Not explained and not modelled: single-beat requests are 9-15 cycles
    # faster per request on the card than longer ones.
    HBM_U280_BANKS = {
        **{k: v for k, v in HBM_U280.items() if k != "calibration"},
        "row_bytes": U280_BANK_MAP["row_bytes"],
        "row_hit_saving": 24,
        "bank_page_bytes": U280_BANK_MAP["bank_page_bytes"],
        "banks": U280_BANK_MAP["banks"],
        "bank_cycle": 16,
        "calibration": {
            "source": "memory-path example (mp_index_gather, mp_passthrough) on the U280, "
            "sink mode, 300 MHz, 2026-11-20: row_hit_saving fitted on stride-2 4-beat "
            "(card 0.873), bank_cycle on 16 KiB-stride 4-beat (card 0.251); held out: 40 "
            "points, mean |model/card - 1| 0.019, worst scattered 1-beat 0.864",
        },
    }

    # hbm_u280_banks plus a bank busy time that grows with the burst, from the multi-stream
    # bank sweep on the card (2026-11-20, harness memory_path/README.md, *Several streams
    # and banks*): one bank re-opened on every request (16 KiB stride) serves a request
    # per 15.9 cycles at 1-4 beats, 16.7 at 8 beats and 22.3 at 16 beats. A re-open holds
    # the bank for max(bank_cycle, row_open + beats x dram_beat): dram_beat = 2/3 is the
    # pseudo-channel's data rate over the port's (14.4 / 9.6 GB/s), not fitted; row_open
    # (activate + read-to-precharge + precharge, 11.3 cycles = 38 ns) fitted on the 8- and
    # 16-beat points. NOT modelled: streams whose regions start on the same bank lose
    # 1-14 % on the card with 16-beat requests (2 to 8 streams), which neither this preset
    # nor any controller reorder window tried reproduces; harness sim warns about it.
    HBM_U280_BANKS2 = {
        **{k: v for k, v in HBM_U280_BANKS.items() if k != "calibration"},
        "row_open": 11.3,
        "dram_beat": 2 / 3,
        "calibration": {
            "source": "hbm_u280_banks; row_open fitted on the memory-path bank sweep on the "
            "U280 (mp_index_gather, 16 KiB stride, 8- and 16-beat requests: card 0.480, "
            "0.717), dram_beat = 9.6 / 14.4 GB/s; held out: harness README, *Several "
            "streams and banks*",
        },
    }

    PRESETS: dict[str, dict[str, Any]] = {"hbm_u280": HBM_U280,
                                          "hbm_u280_banks": HBM_U280_BANKS,
                                          "hbm_u280_banks2": HBM_U280_BANKS2}

    @classmethod
    def preset(cls, name: str, mem: dict[int, bytes], **overrides: Any) -> AxiReadMemory:
        """A named preset (:attr:`PRESETS`); keyword overrides win."""
        if name not in cls.PRESETS:
            raise KeyError(f"unknown memory preset {name!r}; known: {sorted(cls.PRESETS)}")
        kw = dict(cls.PRESETS[name])
        kw.update(overrides)
        return cls(mem, **kw)

    @classmethod
    def hbm_u280(cls, mem: dict[int, bytes], **overrides: Any) -> AxiReadMemory:
        """The measured-U280 preset; keyword overrides win (e.g. ``n_ids=3, seed=1``)."""
        return cls.preset("hbm_u280", mem, **overrides)

    # ---- one cycle ----
    def begin_cycle(self) -> dict[str, Any]:
        """Slave outputs for this cycle: arready, rvalid, rdata (int), rid, rlast."""
        at_cap = self.max_outstanding is not None and self.occupancy >= self.max_outstanding
        self._arready = (not at_cap) and self.rng.random() < self.ar_ready_p
        if self._cur_id is None:
            eligible = [
                i for i, q in self.queues.items() if q and q[0]["ready_time"] <= self.cycle
            ]
            if eligible and self.rng.random() < self.r_offer_p:
                self._cur_id = self.rng.choice(eligible)
        if self._cur_id is not None:
            burst = self.queues[self._cur_id][0]
            addr = burst["beats"][burst["idx"]]
            return {
                "arready": self._arready,
                "rvalid": True,
                "rdata": int.from_bytes(self.mem[addr], "little"),
                "rid": self._cur_id,
                "rlast": burst["idx"] == len(burst["beats"]) - 1,
            }
        return {"arready": self._arready, "rvalid": False, "rdata": 0, "rid": 0, "rlast": False}

    def end_cycle(
        self, arvalid: bool, arid: int, araddr: int, arlen: int, rready: bool
    ) -> None:
        """Apply the master's handshakes sampled at the end of the cycle, then advance."""
        self.occ_history.append(self.occupancy)
        if arvalid and self._arready:
            self.accept_ar(arid, araddr, arlen + 1)
        if self._cur_id is not None and rready:
            burst = self.queues[self._cur_id][0]
            burst["idx"] += 1
            self.r_beat_cycles.append(self.cycle)
            if burst["idx"] == len(burst["beats"]):
                self.queues[self._cur_id].popleft()
                self.occupancy -= 1
                self._cur_id = None
            elif self.rng.random() < self.interleave_p:
                self._cur_id = None  # mid-burst switch to another ID
        self.cycle += 1

    def accept_ar(self, rid: int, addr: int, beats: int) -> None:
        bpb = self.beat_bytes
        if addr % bpb:
            raise AssertionError(f"unaligned AR addr {addr:#x}")
        if not 1 <= beats <= self.max_burst_beats:
            raise AssertionError(f"burst len {beats} beats")
        if (addr % self.page_bytes) + beats * bpb > self.page_bytes:
            raise AssertionError(f"burst at {addr:#x} len {beats} crosses a page")
        beat_addrs = [addr + bpb * k for k in range(beats)]
        for a in beat_addrs:
            if a not in self.mem:
                raise AssertionError(f"read of unmapped address {a:#x}")
        if rid not in self.queues:
            raise AssertionError(f"AR on unknown ID {rid}")
        start = self.cycle
        if self.bank_page_bytes:
            start = self._open_banks(addr, beats * bpb)
        ready = start + self.latency + (self.rng.randint(0, self.jitter) if self.jitter else 0)
        if self.row_bytes:
            row = addr // self.row_bytes
            if row == self._open_row:
                self.row_hits += 1
                ready = max(start + 1, ready - self.row_hit_saving)
            self._open_row = row
        if self.share is not None:  # a bank other masters read too
            bank, who = self.share
            ready = bank.serve(who, ready, beats)
        self.queues[rid].append({"beats": beat_addrs, "idx": 0, "ready_time": ready})
        self.ar_log.append((rid, addr, beats))
        self.occupancy += 1

    def _open_banks(self, addr: int, nbytes: int) -> int:
        """Bank serialization: the burst's bytes map row | bank | column (``banks`` banks of
        ``bank_page_bytes`` pages). A bank whose open row differs is re-opened, at most once
        per ``bank_cycle`` cycles; returns the cycle the last bank the burst needs is open."""
        bp = self.bank_page_bytes or 1
        stripe = bp * self.banks
        start = self.cycle
        for a in range(addr - addr % bp, addr + nbytes, bp):
            bank, row = (a // bp) % self.banks, a // stripe
            if self._bank_row.get(bank) == row:
                continue
            t = max(self.cycle, self._bank_free.get(bank, 0))
            self.bank_wait_cycles += t - self.cycle
            busy: float = self.bank_cycle
            if self.row_open:  # the burst's beats in this bank page
                n = (min(addr + nbytes, a + bp) - max(addr, a)) // self.beat_bytes
                busy = max(busy, self.row_open + n * self.dram_beat)
            self._bank_free[bank] = t + busy
            self._bank_row[bank] = row
            self.activations += 1
            start = max(start, t)
        return start

    # ---- ground truth ----
    def window_efficiency(self) -> float:
        """Beats per cycle over the first-to-last R-beat window."""
        if not self.r_beat_cycles:
            return 0.0
        window = self.r_beat_cycles[-1] - self.r_beat_cycles[0] + 1
        return len(self.r_beat_cycles) / window

    def stats(self) -> dict[str, Any]:
        beats = len(self.r_beat_cycles)
        reqs = len(self.ar_log)
        return {
            "tier": "T1-memory-model",
            "beats": beats,
            "requests": reqs,
            "row_hits": self.row_hits,
            "activations": self.activations,
            "bank_wait_cycles": self.bank_wait_cycles,
            "beats_per_request": beats / reqs if reqs else 0.0,
            "window_efficiency": self.window_efficiency(),
            "cycles": self.cycle,
            "occ_max": max(self.occ_history, default=0),
            "occ_mean": (sum(self.occ_history) / len(self.occ_history))
            if self.occ_history
            else 0.0,
            "settings": {
                "beat_bytes": self.beat_bytes,
                "latency": self.latency,
                "jitter": self.jitter,
                "max_outstanding": self.max_outstanding,
                "ar_ready_p": self.ar_ready_p,
                "r_offer_p": self.r_offer_p,
                "interleave_p": self.interleave_p,
                "row_bytes": self.row_bytes,
                "row_hit_saving": self.row_hit_saving,
                "bank_page_bytes": self.bank_page_bytes,
                "banks": self.banks,
                "bank_cycle": self.bank_cycle,
                "row_open": self.row_open,
                "dram_beat": self.dram_beat,
            },
            "calibration": self.calibration,
        }
