"""Throughput from a cocotb testbench: ``from agentsparse.flow.tb import report``.

A testbench measures what only simulation can (cycles from first input to last output,
latency of one item) and hands it to the driver::

    from agentsparse.flow.tb import report

    report(cycles=n_cycles, elems=len(values), vectors=len(values), latency_cycles=1)

Each call appends one JSON line to the file named by ``ASP_TB_REPORT`` (set by
``asp regress`` per testbench); outside the flow (plain ``make``, no variable) the call is
a no-op, so a testbench never depends on the driver to run. The driver folds the calls of
one testbench into one ``sim_rtl`` record (:func:`fold`; ``docs/testbench.md``, "Reporting
from several tests"):

- **counts add:** ``cycles``, ``elems`` and ``vectors`` are summed;
- **ratios are recomputed from the summed counts, never summed:** ``cycles_per_elem`` is
  the summed ``cycles`` over the summed ``elems``. So ``cycles`` and ``elems`` come
  together: when any call reports ``elems``, a call that reports one of the two without
  the other is refused (``ReportError``; the testbench's run fails and no record is
  written). Before 2026-11-27 a call with ``elems`` and no ``cycles`` diluted the ratio
  (a lane bench recorded 0.2291 cycles per element). A bench does not report
  ``cycles_per_elem`` itself beside ``cycles`` and ``elems`` (refused too);
- **the largest is kept:** ``latency_cycles``;
- **a declared fold:** a call may say how one of its other metrics folds,
  ``report(..., fold={"bytes_read": "sum", "port_efficiency": ("mean", cycles)})``: a
  ``sum`` adds it (a count), a ``("mean", weight)`` takes the weight-weighted mean (a
  ratio weighted by its denominator is then the summed numerator over the summed
  denominator, as ``cycles_per_elem`` is). Every call that reports the metric declares
  the same kind. The operator harness's ``report_traffic`` declares its traffic metrics so;
- **every other metric must agree** (contract harness.md, adopted 2026-11-27): a metric
  whose calls give different values is refused (``ReportError``, no record), so a
  per-call figure is never presented as the testbench's. Values are compared exactly (a
  last-bit difference of a float is a difference); NaN agrees with NaN, and a bare value
  with the same value given with a unit. Report such a metric once, or declare its fold.
  Before 2026-11-27 the record kept the last call's value with a note.

Pass a bare number for a contract metric name, or ``(value, "unit")`` for a new one.

The cocotb helpers below (:class:`Bench`, :func:`pattern`) drive clock, reset,
ready/valid streams and on-grid combinational reads (:meth:`Bench.peek`). Every
simulation of the flow starts from a seeded random state
(``agentsparse.hwtools.sim_init``), so a testbench shows that the reset works by using it:
:meth:`Bench.reset_mid_activity` resets the design in the middle of a job, checks the
outputs show their reset values, and requires the next job to be bit-exact. Back-pressure
is tested with :func:`pattern` gap and stall lists passed to :meth:`Bench.send` and
:meth:`Bench.receive`; fixed patterns make the transfer cycles predictable, so they can be
compared with a timing golden function (``Golden-timing:`` in the module header).

**Protocol monitor, on by default.** Every stream :meth:`Bench.send` or
:meth:`Bench.receive` drives is watched by the handshake rules of
``agentsparse.harness.lib.protocol`` (V1 valid dropped without a transfer, V2 payload
changed while ``valid && !ready``, V3 ``last`` changed while stalled), sampled at the
settled point of every cycle until the test ends; the payload is the fields the call
names (``receive(fields=("data", "keep"))``, the keys of ``send``'s dicts, else
``data``). The first violation fails the test at its cycle (``ProtocolError: V2 cycle 5
dut.out: payload changed while stalled``). This is what catches an output whose payload
depends on its own ready (``out_data = out_ready ? data_q : '0``) as long as the bench
stalls the output. ``Bench(dut, protocol=False)`` turns it off; ``bench.monitor`` is the
running :class:`~agentsparse.harness.lib.monitor.Monitor` (``None`` before the first
stream call).

**Don't-care inputs carry random values, on by default.** The simulator's random start
(``sim_init``) covers the design's own registers, not what the bench drives: a bench that
holds every input at zero while ``rst_n`` is low and leaves the last payload on a stream
while its valid is low lets a design that captures an input in reset, or uses a payload
nobody offered, simulate as if it were correct (a mutation run's survivor in
``asp_mac_lanes``: the operand stage's valid reset to 1 turned the reset-time inputs into
a beat, invisible while they were zero). So :meth:`Bench.start` and
:meth:`Bench.reset_mid_activity` drive the payload of every input stream they are given
(``<p>_data``, ``<p>_last``, ... beside a ``<p>_valid`` held low; :func:`junk_inputs`) to a
random value while ``rst_n`` is low and put the idle values back at release;
:meth:`Bench.send` drives random payload in a gap (valid low). Inputs outside a stream
(a ``clear``, a ``start``, a configuration word) keep their idle values in reset: given
random values there, a ``clear`` does the reset's work and hides a missing one (measured:
the histogram cell's mutant without its reset survived that way). The values come from
their own generator seeded by ``ASP_SEED`` (the simulator's seed; the bench's own
stimulus is not disturbed), so a failure reproduces with the same seed.
``Bench(dut, scramble=False)`` or ``ASP_TB_SCRAMBLE=0`` turns it off (for a demonstration
of what it hides; never for a regression).

**Transaction markers.** :meth:`Bench.mark` (``bench.mark("first transfer",
cycle=stamps[0])``) writes ``{"mark", "cycle", "time_ns", "period_ns"}`` to the same report
file, so a tool can window a waveform on a named event (``asp doc --waves``, a reviewer
opening the VCD). Markers are not metrics: :func:`summarize` skips them and
``flow.rtl.run_cocotb`` returns them as ``marks``; :func:`marks` reads them back.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

ENV = "ASP_TB_REPORT"
SCRAMBLE_ENV = "ASP_TB_SCRAMBLE"  # "0": inputs keep their idle values (hwtools.sim_init notes it)
_FIXED = re.compile(r"(valid|ready|vld|rdy)$|(^|_)(clk|clock|rst|rst_n|rst_ni|rstn|reset|"
                    r"reset_n|aresetn|areset)(_|$)|rst_n|resetn", re.IGNORECASE)


def scrambled(name: str) -> bool:
    """Whether ``name`` may carry a random value while it is a don't-care: not a handshake,
    a clock or a reset."""
    return not _FIXED.search(name)


def junk_inputs(names: Sequence[str]) -> list[str]:
    """The inputs among ``names`` that are stream payload: ``<p>...`` beside a
    ``<p>valid`` in ``names`` (``in_a`` with ``in_valid``, ``s_axis_tdata`` with
    ``s_axis_tvalid``), not a handshake, clock or reset. These are don't-cares while the
    valid is low, in reset included."""
    prefixes = [n[: -len("valid")] for n in names if n.lower().endswith("valid")]
    return [n for n in names if scrambled(n) and any(p and n.startswith(p) for p in prefixes)]


def report(*, cycles: int | None = None, vectors: int | None = None,
           latency_cycles: int | None = None, elems: int | None = None,
           fold: dict[str, Any] | None = None, **metrics: Any) -> None:
    """One call's metrics (module docstring). ``fold`` declares how a metric of this call
    folds with the bench's other calls, when it is neither a count nor latency:
    ``"sum"`` (a count: bytes, requests; refused for a ratio's unit), ``"max"`` or
    ``"min"`` (an error metric: the worst call's, never averaged), or ``("mean", weight)``
    (a ratio or a per-item figure: the folded value is the weight-weighted mean over the
    calls, which for a ratio ``x / d`` weighted by ``d`` is the summed numerator over the
    summed denominator, as ``cycles_per_elem`` is; the weight is finite and >= 0). Beyond
    that a declaration is trusted as declared. An undeclared metric must agree across the
    calls."""
    path = os.environ.get(ENV)
    if not path:
        return
    entry: dict[str, Any] = {k: v for k, v in (("cycles", cycles), ("vectors", vectors),
                             ("latency_cycles", latency_cycles), ("elems", elems))
                             if v is not None}
    for name, value in metrics.items():
        entry[name] = list(value) if isinstance(value, tuple) else value
    if fold:
        entry[FOLD] = {k: list(v) if isinstance(v, tuple) else v for k, v in fold.items()}
    with open(path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


MARK = "mark"  # the key of a transaction-marker line in the report file
FOLD = "fold"  # the key of a report line's fold declarations (report(fold=...))


class ReportError(ValueError):
    """A testbench's ``report()`` calls cannot be folded into one record without a wrong
    number (:func:`fold`)."""


COUNTS = ("cycles", "elems", "vectors")  # summed over the calls
RATIOS = {"cycles_per_elem": ("cycles", "elems")}  # recomputed from the summed counts
LARGEST = ("latency_cycles",)  # the largest call's


def fold(lines: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Fold the report lines of one testbench into record metrics and notes (markers are
    skipped; the module docstring states the rule): counts summed, ``cycles_per_elem``
    from the summed counts, ``latency_cycles`` the largest, a metric with a declared fold
    (``report(fold=...)``) summed or weight-averaged, every other metric the value its
    lines agree on (NaN agrees with NaN; a bare value with the same value and a unit).
    Raises :class:`ReportError` for a fold that would give a wrong number: a line with
    ``cycles`` or ``elems`` but not both when some line reports ``elems``, a
    ``cycles_per_elem`` reported beside them, a fold declared by some calls only or in
    two ways, or another metric whose lines disagree. The notes are empty since every
    disagreement is refused (kept for the callers, which add them to the run's notes)."""
    rows = [e for e in lines if e and MARK not in e]
    out: dict[str, Any] = {}
    notes: list[str] = []
    sums = dict.fromkeys(COUNTS, 0)
    seen: set[str] = set()
    latency: int | None = None
    values: dict[str, list[Any]] = {}
    decl: dict[str, list[Any]] = {}  # metric -> each carrying line's declaration (or None)
    for entry in rows:
        folds = entry.get(FOLD) or {}
        for key, value in entry.items():
            if key == FOLD:
                continue
            if key in sums:
                sums[key] += int(value)
                seen.add(key)
            elif key in LARGEST:
                latency = int(value) if latency is None else max(latency, int(value))
            else:
                values.setdefault(key, []).append(tuple(value) if isinstance(value, list)
                                                  else value)
                d = folds.get(key)
                decl.setdefault(key, []).append(tuple(d) if isinstance(d, list) else d)
    if "elems" in seen:
        half = [i + 1 for i, e in enumerate(rows) if ("cycles" in e) != ("elems" in e)]
        if half:
            raise ReportError(
                f"report() call(s) {', '.join(map(str, half))} of {len(rows)} give cycles or "
                "elems without the other: cycles_per_elem is the summed cycles over the summed "
                "elems, so every call that reports either reports both. A count with no rate "
                "(the items a test checked) goes in vectors=, e.g. report(vectors=n), not in "
                "elems=")
        if "cycles_per_elem" in values:
            raise ReportError("report() gives cycles_per_elem beside cycles and elems: the "
                              "driver computes it from their sums; drop it")
    declared = {k: ds for k, ds in decl.items() if any(d is not None for d in ds)}
    for key, ds in declared.items():
        out[key] = _declared_fold(key, values[key], ds)
    plain = {k: vals for k, vals in values.items() if k not in declared}
    differ = {k: vals for k, vals in plain.items()
              if any(not _agree(v, vals[0]) for v in vals[1:])}
    if differ:
        what = "; ".join(f"{k} = {', '.join(map(_shown, vals[:4]))}"
                         f"{' ...' if len(vals) > 4 else ''}" for k, vals in differ.items())
        raise ReportError(
            f"report() calls disagree on {', '.join(differ)} ({what}): one call's figure is "
            "not the testbench's (values are compared exactly; a last-bit difference is a "
            "difference). Fix the bench: report the metric from one test only, or fold it "
            "in the bench (the largest error over its tests, reported once), or declare how "
            "it folds: report(..., fold={'<name>': 'sum'}) for a count, "
            "fold={'<name>': ('mean', <weight>)} for a ratio weighted by its denominator")
    for key, vals in plain.items():
        out[key] = _agreed(vals)
    for key in ("cycles", "vectors"):
        if key in seen:
            out[key] = sums[key]
    if "cycles" in seen and sums["elems"]:
        out["cycles_per_elem"] = round(sums["cycles"] / sums["elems"], 4)
    if latency is not None:
        out["latency_cycles"] = latency
    return out, notes


def _split(value: Any) -> tuple[Any, str | None]:
    """A reported value as (number, unit): ``(v, "unit")`` or a bare ``v`` (no unit)."""
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
        return value[0], value[1]
    return value, None


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _agree(a: Any, b: Any) -> bool:
    """Two calls' values of one metric agree: equal numbers (exactly; NaN with NaN), and
    equal units where both give one (a bare value agrees with the same value and a unit)."""
    (va, ua), (vb, ub) = _split(a), _split(b)
    return _same(va, vb) and (ua is None or ub is None or ua == ub)


def _agreed(vals: list[Any]) -> Any:
    """The value calls agree on, with its unit when any call gave one."""
    with_unit = [v for v in vals if _split(v)[1] is not None]
    return with_unit[-1] if with_unit else vals[-1]


def _declared_fold(key: str, vals: list[Any], decls: list[Any]) -> Any:
    """A metric whose calls declare how it folds (:func:`report`'s ``fold``): ``sum``,
    ``max``, ``min``, or ``("mean", weight)`` per call; every call that carries it declares
    the same kind (:data:`FOLD_KINDS`)."""
    kinds = {d if isinstance(d, str) else (d[0] if isinstance(d, tuple) and d else d)
             for d in decls}
    if None in kinds or len(kinds) != 1 or not kinds <= set(FOLD_KINDS):
        raise ReportError(
            f"report() calls give {key} with different fold declarations ({decls}): every "
            "call that reports it declares the same fold, 'sum', 'max', 'min' or ('mean', "
            "weight)")
    units = {u for u in (_split(v)[1] for v in vals) if u is not None}
    if len(units) > 1 or (units and any(_split(v)[1] is None for v in vals)):
        raise ReportError(f"report() calls give {key} in different units: "
                          f"{', '.join(map(_shown, vals[:4]))}")
    nums = [_split(v)[0] for v in vals]
    if any(isinstance(x, bool) or not isinstance(x, int | float) for x in nums):
        raise ReportError(f"report() declares a fold for {key}, which is not a number")
    (kind,) = kinds
    unit = next(iter(units)) if units else None
    if kind == "sum" and unit is not None and _is_ratio_unit(unit):
        raise ReportError(f"report() declares fold 'sum' for {key} in {unit!r}, a ratio's "
                          "unit: a ratio is not added; declare ('mean', <its denominator>)")
    if kind in ("max", "min"):  # an error metric: its worst call, never an average
        total: Any = (math.nan if any(isinstance(x, float) and math.isnan(x) for x in nums)
                      else (max if kind == "max" else min)(nums))
    elif kind == "sum":
        total = sum(nums)
    else:
        weights = [d[1] if len(d) > 1 else None for d in decls]
        if any(isinstance(w, bool) or not isinstance(w, int | float) or not math.isfinite(w)
               or w < 0 for w in weights):
            raise ReportError(f"report() declares fold ('mean', weight) for {key} without a "
                              "finite weight >= 0 in every call")
        wsum = sum(weights)
        if wsum:
            total = sum(x * w for x, w in zip(nums, weights, strict=True)) / wsum
        elif all(_same(x, nums[0]) for x in nums):
            total = nums[0]
        else:
            raise ReportError(f"report() calls give {key} with weights that are all 0 and "
                              "values that differ: nothing to weight them by")
    return (total, unit) if unit is not None else total


# the kinds of a declared fold (report(fold=...)): add a count; the largest or smallest
# call's (an error metric folds by max: its worst test, never averaged away); the
# weight-weighted mean (a ratio by its denominator). Otherwise a declaration is trusted as
# declared: the fold cannot tell a count from a figure that must not be added, beyond the
# ratio units it refuses to add.
FOLD_KINDS = ("sum", "max", "min", "mean")


def _is_ratio_unit(unit: str) -> bool:
    """A unit that names a ratio (``fraction``, ``ratio``, ``x/y``): never added."""
    u = unit.strip().lower()
    return u in ("fraction", "ratio", "percent", "%") or "/" in u


def _shown(value: Any) -> str:
    """A reported value as the refusal names it (``0.5``, ``7 count``)."""
    if isinstance(value, tuple):
        return " ".join(str(v) for v in value)
    return str(value)


def summarize(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The metrics of :func:`fold` (its notes dropped)."""
    return fold(lines)[0]


def read(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    try:
        with open(path) as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def marks(lines_or_path: list[dict[str, Any]] | str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The transaction markers of a report (its lines, or the ``tb_report.jsonl`` path), in
    the order they were written: ``[{"mark", "cycle", "time_ns", "period_ns"}]``."""
    lines = lines_or_path if isinstance(lines_or_path, list) else read(lines_or_path)
    return [e for e in lines if MARK in e]


def write_mark(label: str, cycle: int, time_ns: float, period_ns: float) -> None:
    """Append one marker line to the report file (a no-op outside the flow, as
    :func:`report`)."""
    path = os.environ.get(ENV)
    if not path:
        return
    entry = {MARK: str(label), "cycle": int(cycle), "time_ns": time_ns, "period_ns": period_ns}
    with open(path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


_JUNK_RNG: random.Random | None = None


def drive_reset_junk(dut: Any, idle: Mapping[str, int]) -> None:
    """For a bench that drives its own reset (``harness.operator.tb.common.start``): put
    random values on the stream payload among ``idle`` (:func:`junk_inputs`), as
    :meth:`Bench.start` does in each reset cycle; a no-op with ``ASP_TB_SCRAMBLE=0``. The
    caller drives the idle values back before releasing reset. One generator per process,
    seeded by ``ASP_SEED``."""
    global _JUNK_RNG
    if os.environ.get(SCRAMBLE_ENV, "1") == "0":
        return
    if _JUNK_RNG is None:
        _JUNK_RNG = random.Random(int(os.environ.get("ASP_SEED", "1") or 1) * 7919 + 13)
    for name in junk_inputs(list(idle)):
        sig = getattr(dut, name)
        sig.value = _JUNK_RNG.getrandbits(len(sig))


# ── cocotb helpers (imported lazily: this module must stay importable without cocotb) ────


def clean_start(clk: Any) -> bool:
    """The start-of-simulation rule: at time 0, drive ``clk`` to 0 at once, before the
    simulator's first evaluation, and start the clock afterwards. Returns whether it did
    (False after time 0, where it does nothing).

    Pitfall encoded: with the random initial state (``hwtools.sim_init``) the top's clock
    input and every module's own copy of it start at random values, and Verilator decides
    an edge in the first evaluation by comparing the copy each sensitivity list keeps with
    the input. A cocotb write at time 0 lands only after that evaluation, so when the input
    starts at 1 some processes see a rising edge at time 0 and others do not (measured: a
    reset bridge's checker counted it and the flop it checks did not, ``spa_dot`` at
    ``ASP_SEED=2``; property files were patched to check from the third edge). Driven to 0
    before the first evaluation, no process sees a rising edge there, and the clock's own
    first rising edge, at time 0 when the clock starts high, is seen by every process.

    Seed 1 (the default) starts a port named ``clk`` at 0, so its runs already had that
    real edge at time 0: they keep every cycle. On a seed that started ``clk`` at 1 the
    bench's reset loop counted one edge fewer before (cocotb missed the phantom edge) and
    released the reset one cycle later; absolute cycle stamps of such a run move one
    cycle earlier, differences between stamps do not change."""
    from cocotb.handle import Immediate
    from cocotb.utils import get_sim_time

    if get_sim_time() != 0:
        return False
    clk.set(Immediate(0))
    return True


class Bench:
    """Clock, reset and ready/valid stream drivers for one cocotb testbench.

    Timing discipline, the one that avoids the stale-handshake race: every driver writes
    its signals just after the falling edge, then waits for ``ReadOnly`` (all
    combinational paths settled, including a ready that depends on another driver's
    write in the same cycle) and only then decides whether a transfer happens at the next
    rising edge. Sampling right after a rising edge, or reading ready in the same delta as
    another coroutine changes it, re-drives or drops beats. Cycle stamps are taken at that
    ``ReadOnly`` point, so ``stamp_out - stamp_in`` is a latency in clock cycles.
    """

    def __init__(self, dut: Any, *, clk: str = "clk", rst_n: str = "rst_n",
                 period_ns: int = 10, protocol: bool = True,
                 scramble: bool | None = None) -> None:
        self.dut = dut
        if scramble is None:
            scramble = os.environ.get(SCRAMBLE_ENV, "1") != "0"
        self.scramble = scramble  # don't-care inputs random (module docstring)
        seed = int(os.environ.get("ASP_SEED", "1") or 1)
        self._junk = random.Random(seed * 7919 + 13)  # never the bench's own rng
        self.clk = getattr(dut, clk)
        self.rst_n = getattr(dut, rst_n) if rst_n else None
        self.period_ns = period_ns
        self.epoch = 0  # bumped by reset_mid_activity(): running drivers then stop
        self.marks: list[dict[str, Any]] = []  # mark() calls of this bench, in order
        self.protocol = protocol  # watch every stream send()/receive() drives
        self.monitor: Any = None  # harness.lib.monitor.Monitor, from the first stream call

    def watch(self, prefix: str, fields: Sequence[str] = ("data",)) -> None:
        """Put the stream ``prefix`` (payload ``<prefix>_<field>`` for ``fields``) under the
        protocol monitor, starting it on first use; :meth:`send` and :meth:`receive` call
        this themselves. A no-op with ``protocol=False``."""
        if not self.protocol:
            return
        from agentsparse.harness.lib.monitor import Monitor

        if self.monitor is None:
            self.monitor = Monitor(self.clk, self.rst_n, strict=True)
        self.monitor.watch(self.dut, prefix, list(fields))
        self.monitor.start()

    def cycle(self) -> int:
        from cocotb.utils import get_sim_time

        return int(get_sim_time(unit="ns") // self.period_ns)

    def mark(self, label: str, *, cycle: int | None = None) -> int:
        """Record a named event in the run's report, for a tool to window a waveform on.

        Without ``cycle`` the event is now (the current :meth:`cycle`, at the current
        simulation time). With ``cycle`` it is that cycle in the numbering of the
        :meth:`send` / :meth:`receive` stamps (``bench.mark("first transfer",
        cycle=in_stamps[0])``); a stamp is taken just after the cycle's falling edge, so
        ``time_ns`` is ``(cycle + 0.5) * period_ns`` and the transfer itself happens at the
        rising edge half a period later. Returns the cycle. Markers are kept in
        ``self.marks`` as well; outside the flow the report write is a no-op."""
        if cycle is None:
            from cocotb.utils import get_sim_time

            time_ns = float(get_sim_time(unit="ns"))
            cycle = int(time_ns // self.period_ns)
        else:
            time_ns = (int(cycle) + 0.5) * self.period_ns
        self.marks.append({MARK: str(label), "cycle": int(cycle), "time_ns": time_ns,
                           "period_ns": self.period_ns})
        write_mark(label, int(cycle), time_ns, self.period_ns)
        return int(cycle)

    async def start(self, *, reset_cycles: int = 3, idle: dict[str, int] | None = None) -> None:
        """Start the clock, hold ``rst_n`` low for ``reset_cycles`` with ``idle`` values
        on the named inputs, release it, and return just after a falling edge."""
        import cocotb
        from cocotb.clock import Clock
        from cocotb.triggers import FallingEdge, RisingEdge

        clean_start(self.clk)  # no edge at time 0 that only some processes see
        cocotb.start_soon(Clock(self.clk, self.period_ns, unit="ns").start())
        self._drive(idle or {})
        if self.rst_n is not None:
            from agentsparse.harness import reset

            reset.follow(self.dut, self.clk._name, self.rst_n._name)  # rst_ni as a shell drives it
            self.rst_n.value = 0
            for _ in range(reset_cycles):
                self._drive_junk(idle or {})  # a new don't-care value every reset cycle
                await RisingEdge(self.clk)
            self._drive(idle or {})
            self.rst_n.value = 1
        await FallingEdge(self.clk)

    def _drive(self, values: Mapping[str, int]) -> None:
        for name, value in values.items():
            getattr(self.dut, name).value = value

    def _drive_junk(self, values: Mapping[str, int]) -> None:
        """Random values on the stream payload among ``values`` (:func:`junk_inputs`),
        while ``self.scramble``; the others get their value from ``values``."""
        junk = set(junk_inputs(list(values))) if self.scramble else set()
        for name, value in values.items():
            sig = getattr(self.dut, name)
            if name in junk:
                sig.value = self._junk.getrandbits(len(sig))
            else:
                sig.value = value

    async def send(self, prefix: str, items: list[int] | list[dict[str, int]], *,
                   idle_p: float = 0.0, rng: Any = None, width: int | None = None,
                   gaps: Sequence[bool] | None = None) -> list[int]:
        """Drive ``<prefix>_valid`` / ``<prefix>_data`` (or one signal per dict key) until
        every item is accepted; returns the cycle stamp of each transfer.

        Input gaps, two ways: ``idle_p`` with ``rng`` withholds valid at random, or
        ``gaps`` (see :func:`pattern`) withholds it in the cycles where ``gaps[k]`` is true,
        ``k`` counted from the first cycle of this call (past its end: no gap). A fixed
        pattern makes the transfer cycles predictable, so a testbench can compare them with
        a timing golden function. A gap only ever drops valid between items: a valid item
        is held until accepted (the ready/valid rule)."""
        from cocotb.triggers import FallingEdge, ReadOnly

        self._check_grid("send")
        valid = getattr(self.dut, f"{prefix}_valid")
        ready = getattr(self.dut, f"{prefix}_ready")
        if items:
            self.watch(prefix, tuple(items[0]) if isinstance(items[0], dict) else ("data",))
        stamps: list[int] = []
        epoch = self.epoch
        held = False  # an item offered and not yet accepted stays offered
        i = k = 0
        while i < len(items) and self.epoch == epoch:
            gap = bool(gaps[k]) if gaps is not None and k < len(gaps) else (
                bool(idle_p and rng is not None and rng.random() < idle_p))
            if gap and not held:
                valid.value = 0
                if self.scramble and items:  # the payload is a don't-care in a gap
                    names = items[i] if isinstance(items[i], dict) else {"data": 0}
                    for name in names:
                        sig = getattr(self.dut, f"{prefix}_{name}")
                        sig.value = self._junk.getrandbits(width or len(sig))
            else:
                fields = items[i] if isinstance(items[i], dict) else {"data": items[i]}
                for name, value in fields.items():
                    sig = getattr(self.dut, f"{prefix}_{name}")
                    bits = width or len(sig)
                    sig.value = int(value) & ((1 << bits) - 1)
                valid.value = 1
            await ReadOnly()
            held = bool(int(valid.value))
            if held and int(ready.value):
                stamps.append(self.cycle())
                i += 1
                held = False
            await FallingEdge(self.clk)
            k += 1
        valid.value = 0
        return stamps

    async def receive(self, prefix: str, n: int, *, fields: tuple[str, ...] = ("data",),
                      signed: tuple[str, ...] = (), stall_p: float = 0.0, rng: Any = None,
                      stalls: Sequence[bool] | None = None,
                      timeout_cycles: int = 100_000) -> tuple[list[dict[str, int]], list[int]]:
        """Drive ``<prefix>_ready`` and collect ``n`` transfers of ``fields``; returns the
        values and the cycle stamp of each transfer.

        Back-pressure, two ways: ``stall_p`` with ``rng`` drops ready at random, or
        ``stalls`` (see :func:`pattern`) drops it in the cycles where ``stalls[k]`` is
        true, ``k`` counted from the first cycle of this call (past its end: ready)."""
        from cocotb.triggers import FallingEdge, ReadOnly

        self._check_grid("receive")
        valid = getattr(self.dut, f"{prefix}_valid")
        ready = getattr(self.dut, f"{prefix}_ready")
        self.watch(prefix, fields)
        got: list[dict[str, int]] = []
        stamps: list[int] = []
        epoch = self.epoch
        for k in range(timeout_cycles):
            if len(got) == n or self.epoch != epoch:
                break
            if stalls is not None:
                stall = k < len(stalls) and bool(stalls[k])
            else:
                stall = bool(stall_p and rng is not None and rng.random() < stall_p)
            ready.value = 0 if stall else 1
            await ReadOnly()
            if int(valid.value) and int(ready.value):
                item = {}
                for name in fields:
                    item[name] = value_of(getattr(self.dut, f"{prefix}_{name}"),
                                          signed=name in signed)
                got.append(item)
                stamps.append(self.cycle())
            await FallingEdge(self.clk)
        else:
            raise AssertionError(f"{prefix}: {len(got)} of {n} transfers in {timeout_cycles} "
                                 "cycles")
        ready.value = 0
        return got, stamps

    async def peek(self, drive: Mapping[str, int], read: str, *, signed: bool = False) -> int:
        """Read the combinational output ``read`` for the inputs ``drive``, on the grid.

        Call it just after a falling edge (where :meth:`start` and every driver of this
        class return). It drives ``drive`` ({signal: value}), waits for ``ReadOnly`` (every
        combinational path settled for those inputs), reads ``read`` and returns on the
        next falling edge, so whatever the testbench drives next is on the grid again. One
        clock per read: take a throughput's cycles from the testbench, not the design.
        Never read with ``Timer`` steps instead: they leave the grid, and a clocked input
        driven afterwards can be missed (``docs/testbench.md``)."""
        return (await self.peek_many(drive, (read,), signed=(read,) if signed else ()))[read]

    async def peek_many(self, drive: Mapping[str, int], reads: Sequence[str], *,
                        signed: Sequence[str] = ()) -> dict[str, int]:
        """:meth:`peek` of several outputs in the same ``ReadOnly`` (all settled there):
        ``{name: value}``, still one clock."""
        from cocotb.triggers import FallingEdge, ReadOnly

        for name, value in drive.items():
            getattr(self.dut, name).value = value
        await ReadOnly()
        got = {name: value_of(getattr(self.dut, name), signed=name in signed)
               for name in reads}
        await FallingEdge(self.clk)
        return got

    async def reset_mid_activity(self, job: Callable[[], Awaitable[Any]], *,
                                 after_cycles: int, idle: dict[str, int],
                                 inputs: dict[str, int] | None = None,
                                 reset_cycles: int = 2) -> Any:
        """Assert reset while ``job`` is in flight, check the outputs are idle, and run
        ``job`` again from the start; returns the second run's result.

        ``job`` is a coroutine function that runs one complete job and checks it against
        the golden model (the testbench's own stream helper, for example
        ``lambda: _stream(dut, bench, values, threshold)``). It is started, and after
        ``after_cycles`` cycles ``rst_n`` is pulled low for ``reset_cycles`` cycles: the
        first run is abandoned (its drivers stop and release valid and ready), ``inputs``
        are driven to their idle values, and every output named in ``idle`` must show that
        value during the last reset cycle and in the first cycle after release (the
        registers really reset: a design that only looks idle because its registers
        started at zero fails here, since the simulator starts them at random). Then
        ``job`` runs again and must be bit-exact: nothing of the abandoned job may leak
        into it. Choose ``after_cycles`` so the job is mid-stream, with data held in the
        design (an output stall helps)."""
        import cocotb
        from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge

        if self.rst_n is None:
            raise ValueError("reset_mid_activity needs a reset signal")
        first = cocotb.start_soon(job())
        await ClockCycles(self.clk, after_cycles)
        if first.done():
            raise AssertionError(f"the job finished within {after_cycles} cycles: reset it "
                                 "earlier, or stall its output, so the reset hits it mid-stream")
        await FallingEdge(self.clk)
        self.epoch += 1  # drivers started before this point stop at their next cycle
        first.cancel()
        self.rst_n.value = 0
        for _ in range(reset_cycles):
            self._drive_junk(inputs or {})  # don't-care values while in reset
            await RisingEdge(self.clk)
        await ReadOnly()
        self._check_idle(idle, "during reset")
        await FallingEdge(self.clk)
        self._drive(inputs or {})
        self.rst_n.value = 1
        await ReadOnly()
        self._check_idle(idle, "in the first cycle after reset")
        await FallingEdge(self.clk)
        return await job()

    def _check_grid(self, what: str) -> None:
        """Pitfall encoded here: a driver called while the clock is high (after a rising
        edge, before the falling edge; for example where a coroutine on another clock
        returned) samples ready at once and then waits for the falling edge, so it counts
        a transfer that no rising edge makes: an item is lost or repeated. Measured on a
        two-clock bench (2026-11-22, one item of 200 lost). Await
        ``FallingEdge(clk)`` first."""
        if value_of(self.clk) == 1:
            raise RuntimeError(f"Bench.{what} called while the clock is high: await "
                               "FallingEdge(clk) first (the drivers start just after a "
                               "falling edge)")

    def _check_idle(self, idle: dict[str, int], when: str) -> None:
        for name, want in idle.items():
            got = value_of(getattr(self.dut, name))
            assert got == want, f"{name} = {got} {when}, expected the reset value {want}"


def pattern(rng: Any, n: int, p: float) -> list[bool]:
    """``n`` per-cycle flags, each true with probability ``p``, from ``rng`` (anything with
    ``random()``: ``random.Random``, ``agentsparse.verify.cases.Cases().rng`` or a NumPy
    generator). For :meth:`Bench.send` ``gaps`` and :meth:`Bench.receive` ``stalls``."""
    return [rng.random() < p for _ in range(n)]


def value_of(handle: Any, *, signed: bool = False) -> int:
    """Integer value of a signal: one-bit signals are ``Logic``, wider ones ``LogicArray``."""
    v = handle.value
    if hasattr(v, "to_unsigned"):
        return v.to_signed() if signed else v.to_unsigned()
    return int(v)
