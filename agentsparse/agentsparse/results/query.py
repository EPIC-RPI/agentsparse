"""Queries over records: filtering, baseline ratios, tier fidelity, markdown tables.

Pairing rules (docs/contracts/results.md):

- ``vs_baseline`` pairs every candidate with the baseline of the same study, harness,
  workload, tier and params (and, for projection records, the same projection: model,
  upstream model and stated inputs, :func:`projection_key`). Only ``ok`` records take
  part. A baseline of the candidate's own unit is preferred (per-module records of a
  baseline that is a point of the same unit pair module by module); otherwise any unit
  at the point. When a point has several baseline records the one at the candidate's own
  revision is used (latest among them), else the latest (by ``ts``); ``baseline_rule``
  says which, ``baseline_n`` how many there were.
- ``fidelity`` pairs the same metric of the same study, unit, variant, role, harness,
  workload and params at a lower and a higher tier, latest record at each tier.
  ``ratio`` is low over high: 1.0 is a perfect lower tier, above 1 means it overestimates.
  A ``params`` key in ``MODEL_PARAMS`` (``memory``: the simulated memory preset) names the
  model a tier ran on, not the design point: records that both carry it pair on equal
  values; a lower-tier record carrying it pairs with a higher-tier record that has none
  (the card); a lower-tier record without it (a projection) pairs with the latest
  higher-tier record of each model, one row each (results.md, "Points and pairing").
  Clock and kind are compared on both sides, except an untimed ``est_fpga`` record pairs
  across target clocks of ``synth_fpga`` / ``route_fpga``. A caller that can tell design
  revisions apart passes ``revision`` (record -> revision): records of two revisions
  never pair, so a ratio is never a simulation of one design over the card run of
  another (the dossier and ``asp results fidelity`` pass ``dossier.staleness.revisions``).
- Retracted records (``asp results retract``), the retraction records themselves, and
  migration head records are skipped by ``select`` and so by ``vs_baseline`` and
  ``fidelity``, unless ``include_retracted`` (:func:`agentsparse.results.retracts.active`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any

from .retracts import active

Row = dict[str, Any]


def _matches(actual: Any, wanted: Any) -> bool:
    if isinstance(wanted, list | tuple | set | frozenset):
        return any(_matches(actual, w) for w in wanted)
    # CLI filters arrive as strings; "32" matches 32 and "true" matches True.
    return actual == wanted or _text(actual) == _text(wanted)


def matches(actual: Any, wanted: Any) -> bool:
    """``select``'s value match (a string filter matches the value it spells)."""
    return _matches(actual, wanted)


def _text(v: Any) -> str:
    return json.dumps(v) if isinstance(v, bool) or v is None else str(v)


def cost_violation(r: Row) -> str | None:
    """Why a cost record misses setup or hold timing or violates DRC at its own clock, or
    ``None`` (results contract, ``ok``: "timing missed" is not ok). Older route and
    synthesis records, the replay harness's FPGA records and ``asp fit`` before 2026-11-24
    wrote ``ok: true`` whenever the flow finished, so the rule is applied at read time:
    :func:`select` with ``ok`` (and so ``vs_baseline`` and ``fidelity``) and the dossier
    read such a record as failed."""
    if r.get("link") != "cost":
        return None
    for m in ("wns_ps", "wns_ns", "whs_ps", "whs_ns"):
        v = value(r, m)
        if isinstance(v, int | float) and not isinstance(v, bool) and v < 0:
            return f"{m} = {v:g}"
    drc = value(r, "drc_violations")
    if isinstance(drc, int | float) and not isinstance(drc, bool) and drc > 0:
        return f"drc_violations = {drc:g}"
    return None


# a cost record's timing (and its run time): never what makes it a measurement of the
# design besides its timing (timing_miss); the endpoint-group slacks included
TIMING_ONLY = frozenset({"wns_ps", "wns_ns", "whs_ps", "whs_ns", "tns_ps", "tns_ns",
                         "ths_ps", "fmax_mhz", "fmax_implied_mhz", "period_ps", "seconds",
                         "slack_reg2reg_ps", "slack_in2reg_ps", "slack_reg2out_ps",
                         "slack_in2out_ps", "datapath_slack_ps", "fmax_datapath_mhz",
                         "worst_is_datapath", "recovery_ps", "removal_ps",
                         "est_wns_ns", "est_fmax_mhz", "logic_levels"})
# the ASIC flow's checks and bookkeeping counts (asic/records.py): what the run checked or
# inserted, not a measurement of the design either (a run whose metrics are timing and
# these alone measured nothing besides its timing); plus every ``activity_*`` count
BOOKKEEPING = frozenset({"drc_violations", "antenna_nets", "antenna_pins", "hold_buffers",
                         "async_flops", "gate_bit_exact", "gate_mismatched_cycles"})


def _measures_the_design(metric: str) -> bool:
    return not (metric in TIMING_ONLY or metric in BOOKKEEPING
                or metric.startswith("activity_"))


def timing_miss(r: Row) -> str | None:
    """Why a cost record that finished missed setup or hold at its own clock, or ``None``:
    :func:`cost_violation` on its slack (not DRC), and the flow measured the design besides
    its timing (an area, resource or power metric; not :data:`BOOKKEEPING`). Only such a
    baseline is the baseline's answer at a point, a negative result (results.md, amended
    2026-11-29); any other failed run (a crash, a DRC failure, a run with nothing
    measured) is no evidence."""
    why = cost_violation(r)
    if not why or why.startswith("drc"):
        return None
    drc = value(r, "drc_violations")
    if isinstance(drc, int | float) and not isinstance(drc, bool) and drc > 0:
        return None  # missed timing and failed DRC: a broken run, no answer at the point
    route_ok = value(r, "route_ok")
    if route_ok is not None and not isinstance(route_ok, str) and not route_ok:
        return None  # the route did not finish (False, or 0): its slack is no measurement
    measured = [k for k in (r.get("metrics") or {})
                if _measures_the_design(k) and isinstance(value(r, k), int | float)
                and not isinstance(value(r, k), bool)]
    return why if measured else None


FABRIC_METRICS = ("lut", "lut_logic", "lut_as_memory", "carry", "ff")


def dsp_differs(cand: Row, base: Row | None, metric: str) -> str:
    """How candidate and baseline map to DSPs differently when ``metric`` counts fabric
    (LUTs, carries, flops), else ``""``: a product one maps to a DSP and the other builds
    from LUTs makes the LUT ratio compare unlike things (2026-11-29, a fresh-user study:
    "22x the LUTs" against an exact multiplier that had become one DSP)."""
    if base is None or metric not in FABRIC_METRICS:
        return ""
    c, b = value(cand, "dsp"), value(base, "dsp")
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in (c, b)) \
            or c == b:
        return ""
    return (f"DSP {c:g} against {b:g}: logic one maps to a DSP the other builds from "
            f"fabric, so the {metric} ratio compares unlike mappings")


def formal_verdict(r: Row) -> str | None:
    """The verdict a ``formal`` record (``asp prove``, ``asp equiv``) holds, from its count
    metrics: ``proven``, ``vacuity_unchecked``, ``counterexample`` or ``unknown``; None for
    another tier or a record with no verdict count set. A record written before the
    vacuity rule (2026-11-24: no ``vacuity_unchecked`` and no ``assumptions`` metric) that
    is ``proven`` with ``covers_reached`` 0 is ``vacuity_unchecked``: whether it had
    assumptions is not on record (an ``asp equiv`` record has no cover count and keeps its
    verdict)."""
    if r.get("tier") != "formal":
        return None
    m = r.get("metrics") or {}

    def val(k: str) -> Any:
        v = m.get(k)
        return v.get("value") if isinstance(v, dict) else v

    for k in ("counterexample", "unknown", "vacuity_unchecked"):
        if val(k):
            return k
    if val("proven"):
        old = "vacuity_unchecked" not in m and "assumptions" not in m
        no_cover = "covers_reached" in m and not val("covers_reached")
        return "vacuity_unchecked" if old and no_cover else "proven"
    return None


def failure(r: Row) -> str | None:
    """Why a record stamped ``ok: true`` is read as failed, or ``None``: a cost record that
    missed timing or DRC (:func:`cost_violation`), or a ``formal`` record without a verdict
    (``unknown``: a proof that timed out or whose covers were not reached; before
    2026-11-24 ``asp prove`` wrote ``ok: true`` for it) or with a counterexample."""
    why = cost_violation(r)
    if why:
        return why
    verdict = formal_verdict(r)
    if verdict == "unknown":
        return "formal: no verdict (unknown)"
    if verdict == "counterexample":
        return "formal: counterexample"
    return None


def passed(r: Row) -> bool:
    """``ok`` as read: true, and not failed by :func:`failure` (timing or DRC missed, a
    proof without a verdict). A ``vacuity_unchecked`` proof passes: it finished and its
    assertions hold under its assumptions, as its record's ``ok: true`` says; it is not
    *proven*, and a reader that asks whether a property is proven reads
    :func:`formal_verdict` (the dossier marks such a record wherever it shows it)."""
    return bool(r.get("ok")) and failure(r) is None


def select(
    rows: Iterable[Row],
    *,
    link: Any = None,
    tier: Any = None,
    role: Any = None,
    variant: Any = None,
    unit: Any = None,
    study: Any = None,
    workload: Any = None,
    ok: bool | None = None,
    include_retracted: bool = False,
    include_superseded: bool = False,
    **param_filters: Any,
) -> list[Row]:
    """Records matching every given field. A field may be one value or a collection of
    accepted values. Extra keywords filter on ``params`` (a record lacking the parameter
    does not match). Records retracted within ``rows``, and the retraction records, are
    left out unless ``include_retracted``; records superseded by a later design revision
    unless ``include_superseded``."""
    fields = {
        "link": link,
        "tier": tier,
        "role": role,
        "variant": variant,
        "unit": unit,
        "study": study,
        "workload": workload,
    }
    out = []
    for rec in active(rows, include_retracted=include_retracted,
                      include_superseded=include_superseded):
        if any(w is not None and not _matches(rec.get(k), w) for k, w in fields.items()):
            continue
        if ok is not None and passed(rec) != bool(ok):
            continue
        params = rec.get("params", {})
        if all(k in params and _matches(params[k], w) for k, w in param_filters.items()):
            out.append(rec)
    return out


def value(rec: Row, metric: str) -> Any:
    """The value of ``metric`` in ``rec``, or ``None`` when it was not recorded."""
    m = rec.get("metrics", {}).get(metric)
    return None if m is None else m.get("value")


MODEL_PARAMS = ("memory",)  # params naming the model a lower tier ran on (fidelity)


def _canon_param(v: Any) -> Any:
    if isinstance(v, float) and not isinstance(v, bool) and math.isfinite(v) and v.is_integer():
        return int(v)
    return v


def _params_key(rec: Row, drop: tuple[str, ...] = ()) -> str:
    return json.dumps({k: _canon_param(v) for k, v in (rec.get("params") or {}).items()
                       if k not in drop}, sort_keys=True)


def _when(rec: Row) -> datetime:
    try:
        return datetime.strptime(rec["ts"], "%Y-%m-%dT%H:%M:%S%z")
    except (KeyError, ValueError):
        return datetime.fromisoformat(rec.get("ts", "1970-01-01T00:00:00+00:00"))


def _ratio(num: Any, den: Any) -> float | None:
    numeric = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (num, den))
    return num / den if numeric and den != 0 else None


def _latest_row(rows: list[Row]) -> Row:
    return max(enumerate(rows), key=lambda ir: (_when(ir[1]), ir[0]))[1]


def _latest(group: dict[tuple, list[Row]], key: tuple) -> tuple[Row | None, int]:
    found = group.get(key, [])
    return (_latest_row(found) if found else None), len(found)


def projection_key(rec: Row) -> tuple:
    """What makes two projection records the same projection: the model, the upstream
    model it consumed, and its stated inputs (``tools.projection_label``: an explicit
    ``--label``, else derived from the stated settings). Empty for any other link."""
    if rec.get("link") != "projection":
        return ()
    tools = rec.get("tools") or {}
    return (tools.get("projection", ""), tools.get("projection_of", ""),
            tools.get("projection_label", ""))


def profile_of(rec: Row) -> str:
    """The memory-port profile a model-tier pricing record was priced with
    (``tools.profile``, or the ``hbm_pricing:<profile>`` form of ``tools.estimator``), ""
    for any other record: two profiles at one point are two points, as two memory presets
    are."""
    tools = rec.get("tools") or {}
    if tools.get("profile"):
        return str(tools["profile"])
    est = str(tools.get("estimator", ""))
    return est.split(":", 1)[1] if est.startswith("hbm_pricing:") else ""


CLOCK_PARAMS = ("clk_mhz", "CLK_MHZ")


def clock_of(rec: Row) -> float | None:
    """The clock a record was taken at, in MHz (docs/contracts/results.md, "Kinds and the
    clock"): ``params.clk_mhz``, else ``params.CLK_MHZ`` (the memory-path and stream
    harnesses' kernel clock parameter). ``None`` when the record names none (a clock search
    names a bracket, not a clock)."""
    if kind_of(rec) == "clock_search":
        return None
    params = rec.get("params") or {}
    for k in CLOCK_PARAMS:
        v = params.get(k)
        if isinstance(v, int | float) and not isinstance(v, bool):
            return float(v)
    return None


PORT_TIMED_TIERS = ("synth_fpga", "route_fpga")  # the tiers whose ports may be timed
IO_PARAM = "io_delay_ns"  # params.io_delay_ns = "IN/OUT" on a record with timed ports


def port_delays(rec: Row) -> tuple[float, float] | None:
    """The input and output delays a synthesis record's ports were timed with
    (``params.io_delay_ns``, "IN/OUT" in ns), ``None`` for untimed ports (results.md,
    "Kinds and the clock"; a record from before 2026-11-27 without the key was untimed)."""
    raw = (rec.get("params") or {}).get(IO_PARAM)
    if raw is None:
        return None
    try:
        inp, out = (float(x) for x in str(raw).split("/"))
    except ValueError:
        return None
    return inp, out


# The sources a record's tools.io_timing names for delays a person stated (flow.rtl): on
# the command line, or in study.toml. Any other source of a timed record is a shell's
# measured figures (asp synth --shell-io).
IO_SOURCE_OPTION = "stated with --io-delay"
IO_SOURCE_STUDY = "study.toml [target] io_delay_ns"


def shell_timed(rec: Row) -> bool:
    """A record whose ports were timed with a shell's measured delays (``--shell-io``):
    timed, and its ``tools.io_timing`` names neither stated source (a timed record written
    before ``io_timing`` existed came from ``--shell-io``, the only way then)."""
    if port_delays(rec) is None:
        return False
    text = str((rec.get("tools") or {}).get("io_timing") or "")
    return not any(f"({src})" in text for src in (IO_SOURCE_OPTION, IO_SOURCE_STUDY))


def ports_timed_otherwise(rec: Row, declared: tuple[float, float] | None) -> bool:
    """A ``synth_fpga`` or ``route_fpga`` cost record whose ports were not timed as the
    study declares (study.md, ``[target] io_delay_ns``; ``declared`` None: none): an
    untimed record of a study that declares delays, one timed with other delays, or one
    timed with stated delays (``--io-delay``) in a study that declares none. A record timed
    with the shell's measured delays (``--shell-io``) in a study that declares none is not
    (the shell's figures are a measurement, not a mismatch)."""
    if rec.get("link") != "cost" or rec.get("tier") not in PORT_TIMED_TIERS:
        return False
    have = port_delays(rec)
    if declared is None:
        return have is not None and not shell_timed(rec)
    if have is None:
        return True
    return any(abs(a - b) > 1e-9 for a, b in zip(have, declared, strict=True))


def timing_text(delays: tuple[float, float] | None) -> str:
    """``untimed`` or ``in 1.5 ns / out 2.2 ns``, as a mark's explanation says it."""
    return "untimed" if delays is None else f"in {delays[0]:g} ns / out {delays[1]:g} ns"


KINDS = ("measurement", "clock_search", "mutation", "retraction", "migration")


def kind_of(rec: Row) -> str:
    """What kind of evidence a record is (docs/contracts/results.md, "Kinds and the clock"):
    ``migration``, ``mutation``, ``retraction``, ``clock_search`` (``tools.clock_search`` or
    ``params.SEARCH = "fmax"``), or ``measurement`` (everything else). Records of different
    kinds are different points: one never shadows or pairs with another."""
    metrics = rec.get("metrics") or {}
    if any(str(a).startswith("migrates:") for a in rec.get("artifacts") or []):
        return "migration"
    if "mutants_total" in metrics:
        return "mutation"
    if any(str(a).startswith("retracts:") for a in rec.get("artifacts") or []):
        return "retraction"
    params = rec.get("params") or {}
    if "clock_search" in (rec.get("tools") or {}) or params.get("SEARCH") == "fmax":
        return "clock_search"
    return "measurement"


def point_key(rec: Row) -> tuple:
    """The one design point a record is about, for "the latest record of a point"
    (results.md, "Points and pairing"): unit, variant, role, harness, workload, params,
    projection, the clock (:func:`clock_of`) and the kind (:func:`kind_of`). A clock search
    or a mutation run at a point is its own point, so it never hides the measurement there;
    two runs at different clocks are two points. ``params`` include ``params.memory``: two
    memory presets are two points; only :func:`fidelity` looks across them, to the card.
    The pricing profile (:func:`profile_of`) too: two profiles are two points."""
    return (rec.get("unit"), rec.get("variant", ""), rec.get("role"), rec.get("harness"),
            rec.get("workload", ""), _params_key(rec), projection_key(rec), clock_of(rec),
            kind_of(rec), profile_of(rec))


#: ``tools`` key of a candidate saying why no baseline can exist at its point (the
#: ``vs_baseline`` row's ``unpaired``); results.md, "Points and pairing"
NO_BASELINE = "no_baseline"
#: the reason of a whole-model engine run's record (``bridge.engine_run``, ``tools.engine_run``)
#: imported before the record said so itself
ENGINE_RUN_NO_BASELINE = (
    "no whole-model dense run exists: the engine ran the model's own (sparse) frames; the "
    "dense mode ran only on the frames of the run's dense_layers, paired in the behaviour "
    "records at workload <workload>:layers=<list>")
UNPAIRED = "no baseline record at this point"


def no_baseline(rec: Row) -> str:
    """Why ``rec`` (a candidate) can have no baseline, when it says so: ``tools
    .no_baseline``, or for the whole-run ``function`` record of a model run with the engine
    in the loop (``tools.engine_run``) :data:`ENGINE_RUN_NO_BASELINE`; else ``""``."""
    tools = rec.get("tools") or {}
    if tools.get(NO_BASELINE):
        return str(tools[NO_BASELINE])
    if tools.get("engine_run") and rec.get("link") == "function":
        return ENGINE_RUN_NO_BASELINE
    return ""


def ran_on(rec: Row) -> str:
    """The bitstream an engine run's record ran on (``tools.xclbin_sha256`` of a record of
    ``bridge.engine_run``), ``""`` for any other record: a candidate never pairs with the
    dense baseline of another bitstream at the same params and clock."""
    tools = rec.get("tools") or {}
    return str(tools.get("xclbin_sha256", "")) if tools.get("engine_run") else ""


#: ``tools`` keys that name a tool's version: two records whose versions differ were made
#: by different tools (a baseline made by another Vivado is not "the same job")
VERSION_TOOLS = ("vivado", "yosys", "verilator", "cocotb-config", "sby", "vitis_hls", "v++",
                 "xrt", "openroad", "opensta", "torch", "transformers", "lm_eval",
                 "torch_model_injector", "python")


def tools_differ(a: Row, b: Row) -> list[str]:
    """The :data:`VERSION_TOOLS` both records name with different versions."""
    ta, tb = a.get("tools") or {}, b.get("tools") or {}
    return [k for k in VERSION_TOOLS if k in ta and k in tb and ta[k] != tb[k]]


def framework_of(rec: Row) -> str:
    """The framework revision a record's measurement ran on: ``tools.framework_ran`` when
    an import knows it, else ``source.package``, as its commit (the local part, ``.dirty``
    left out) or the whole version when it has no local part."""
    pkg = str((rec.get("tools") or {}).get("framework_ran")
              or (rec.get("source") or {}).get("package") or "")
    local = pkg.partition("+")[2]
    return local.partition(".")[0] if local else pkg


#: how ``vs_baseline`` chose a baseline among several at a point (``baseline_rule``)
BASELINE_RULES = ("only", "same revision", "same framework", "same design", "latest")


def vs_baseline(rows: Iterable[Row], metric: str, tier: str | None = None, *,
                include_retracted: bool = False, include_superseded: bool = False,
                revision: Callable[[Row], Any] | None = None) -> list[Row]:
    """One row per candidate record carrying ``metric``: candidate value, the paired
    baseline value (``None`` when no baseline exists at that point) and their ratio;
    ``unpaired`` says why a row has no baseline (the candidate's own reason,
    :func:`no_baseline`, else :data:`UNPAIRED`), ``""`` when it has one.

    Which baseline, when several are recorded at the point (amended 2026-11-25): the one
    measured at the candidate's own revision, latest among them. ``baseline_rule`` says
    which rule picked it: ``only`` (one baseline), ``same revision`` (the candidate's
    framework revision, :func:`framework_of`, and, given ``revision``, design revision, as
    ``fidelity`` pairs; not for an engine run, whose point names its bitstream:
    :func:`ran_on`), ``same framework``, ``same design``, else ``latest`` (no baseline
    at the candidate's revision: the latest at the point). ``baseline_id``,
    ``baseline_variant``; of how many at the point: ``baseline_n`` and ``baseline_ids``;
    ``baselines_differ`` names what the baselines the rule chose among differ in (variant,
    a tool version, the metric's value), ``""`` when they agree (then any stands for the
    others); ``cross_revision`` is true when the baseline ran on another framework or
    design revision than the candidate (a reader marks such a ratio); ``tools_differ`` the
    tool versions candidate and baseline differ in."""
    all_rows = list(rows)
    cand_units = {r.get("unit") for r in select(all_rows, ok=True,
                                                include_retracted=include_retracted,
                                                include_superseded=include_superseded)
                  if r.get("role") == "candidate"}
    usable = [r for r in select(all_rows, ok=True, tier=tier,
                                include_retracted=include_retracted,
                                include_superseded=include_superseded)
              if value(r, metric) is not None]

    def point(r: Row) -> tuple:
        # link, clock and kind too (results.md): never cross-pair function with behaviour,
        # never a 300 MHz candidate against a 250 MHz baseline, never a clock search
        return (r["study"], r.get("link"), r["harness"], r.get("workload"), r["tier"],
                _params_key(r), projection_key(r), clock_of(r), kind_of(r), profile_of(r),
                ran_on(r))

    rev = revision or (lambda r: None)
    baselines: dict[tuple, list[Row]] = {}
    for r in usable:
        if r["role"] == "baseline":
            baselines.setdefault(point(r), []).append(r)
    # A baseline that missed timing at the point (setup, hold or DRC: cost_violation) is
    # measured but failed: never a ratio's denominator (only ok records pair: a failed
    # run's numbers are no measurement of the design at its clock), but it is the
    # baseline's answer at that point, a negative result: the candidate's row names it
    # instead of reading as unpaired (2026-11-29: the decisive delay pair of a study read
    # "unpaired" because the exact baseline missed 1500 MHz)
    missed: dict[tuple, list[Row]] = {}
    for r in select(all_rows, ok=False, tier=tier, include_retracted=include_retracted,
                    include_superseded=include_superseded):
        if r.get("role") == "baseline" and timing_miss(r) and value(r, metric) is not None:
            missed.setdefault(point(r), []).append(r)
    out = []
    for r in usable:
        if r["role"] != "candidate":
            continue
        pt = point(r)
        group = [b for b in baselines.get(pt, []) if b["unit"] == r["unit"]]
        if not group:
            # Cross-unit fallback is only for dedicated reference baselines (never another
            # candidate unit's own baseline in a multi-unit or submodule study).
            group = [b for b in baselines.get(pt, [])
                     if b["unit"] not in cand_units
                     or str(r["unit"]).startswith(str(b["unit"]) + "_")]
        # an engine run's point holds its bitstream (ran_on): candidate and baseline ran on
        # one card image, so the design revision (another key per engine run of another
        # unit revision) is not compared
        by_design = revision is not None and not ran_on(r)
        design = rev(r) if by_design else None
        fw = framework_of(r)
        same_fw = [b for b in group if framework_of(b) == fw]
        same_design = [b for b in group if by_design and rev(b) == design]
        both = [b for b in same_fw if b in same_design]
        rule, among = ("only", group) if len(group) <= 1 else \
            ("same revision", both) if both and by_design else \
            ("same framework", same_fw) if same_fw else \
            ("same design", same_design) if same_design else ("latest", group)
        base = _latest_row(among) if among else None
        n = len(group)
        cand_v = value(r, metric)
        base_v = None if base is None else value(base, metric)
        differ = []
        if len(among) > 1:
            if len({b.get("variant", "") for b in among}) > 1:
                differ.append("variant " + "/".join(sorted({str(b.get("variant", "") or "-")
                                                             for b in among})))
            differ += [f"{k} " + "/".join(sorted({str((b.get("tools") or {}).get(k))
                                                  for b in among}))
                       for k in VERSION_TOOLS
                       if len({(b.get("tools") or {}).get(k) for b in among}) > 1]
            if len({json.dumps(value(b, metric)) for b in among}) > 1:
                differ.append(f"{metric} " + "/".join(sorted({cell(value(b, metric))
                                                               for b in among})))
        cross = base is not None and (framework_of(base) != fw
                                      or (by_design and rev(base) != design))
        out.append(
            {
                "unit": r["unit"],
                "variant": r.get("variant", ""),
                "tier": r["tier"],
                "params": r.get("params", {}),
                "workload": r.get("workload", ""),
                "metric": metric,
                "candidate": cand_v,
                "baseline": base_v,
                "ratio": _ratio(cand_v, base_v),
                "baseline_unit": "" if base is None else base["unit"],
                "baseline_variant": "" if base is None else base.get("variant", ""),
                "baseline_n": n,
                "candidate_id": r["id"],
                "baseline_id": "" if base is None else base["id"],
                "baseline_ids": [b["id"] for b in group],
                "baseline_rule": "" if base is None else rule,
                "baselines_differ": "; ".join(differ),
                "cross_revision": cross,
                "tools_differ": ", ".join(tools_differ(r, base)) if base is not None else "",
                "unpaired": "" if base is not None else (no_baseline(r) or UNPAIRED),
                "baseline_missed": "",
                "dsp_differs": dsp_differs(r, base, metric),
            }
        )
        miss = [b for b in missed.get(pt, []) if b["unit"] == r["unit"]] if base is None \
            else []
        if miss:
            m = _latest_row(miss)
            out[-1]["baseline_missed"] = m["id"]
            out[-1]["unpaired"] = (f"the baseline at this point missed timing "
                                   f"({timing_miss(m)}, {m['id']}): a negative result, "
                                   "no ratio")
    return out


def fidelity(rows: Iterable[Row], metric: str, low: str, high: str, *,
             include_retracted: bool = False, include_superseded: bool = False,
             revision: Callable[[Row], Any] | None = None,
             apart: list[Row] | None = None) -> list[Row]:
    """One row per design point measured at both tiers: low value, high value, low/high.
    ``revision``: the design revision a record measured (module docs); records of two
    revisions are two points. ``apart``: a list that receives, with ``revision``, one
    pair (as it would be without revisions) per design point left unpaired because its
    records measured different revisions."""
    if low == high:
        raise ValueError("fidelity needs two different tiers")
    usable = [r for r in select(rows, ok=True, tier=(low, high),
                                include_retracted=include_retracted,
                                include_superseded=include_superseded)
              if value(r, metric) is not None]
    out = _pairs(usable, metric, low, high, revision)
    if revision is not None and apart is not None:
        have = {_pair_point(p) for p in out}
        seen: set[tuple] = set()
        for p in _pairs(usable, metric, low, high, None):
            k = _pair_point(p)
            if k not in have and k not in seen:
                seen.add(k)
                apart.append(p)
    return out


def _pair_point(p: Row) -> tuple:
    """The design point of a fidelity pair, whichever records make it."""
    return (p.get("study"), p.get("unit"), p.get("variant"), p.get("workload"),
            json.dumps(p.get("params") or {}, sort_keys=True, default=str))


def _pairs(usable: list[Row], metric: str, low: str, high: str,
           revision: Callable[[Row], Any] | None) -> list[Row]:
    """The pairs of :func:`fidelity` over its usable records."""
    cross_proj = "projection" in (low, high)

    def point(r: Row, drop: tuple[str, ...] = (), *, with_clock: bool = True) -> tuple:
        return (
            r["study"],
            "" if cross_proj else r.get("link"),
            r["unit"],
            r.get("variant", ""),
            r["role"],
            r["harness"],
            r.get("workload"),
            # the clock is its own key (clock_of reads clk_mhz or the legacy CLK_MHZ), so
            # a record carrying both keys pairs with one carrying clk_mhz alone
            _params_key(r, (*drop, *CLOCK_PARAMS)),
            clock_of(r) if with_clock else None,
            kind_of(r),
            revision(r) if revision is not None else None,
        )

    by_tier: dict[str, dict[tuple, list[Row]]] = {low: {}, high: {}}
    for r in usable:
        by_tier[r["tier"]].setdefault(point(r), []).append(r)

    def has_model(r: Row) -> bool:
        return any(k in (r.get("params") or {}) for k in MODEL_PARAMS)

    # the other tier's records of one design point, MODEL_PARAMS left out of the key
    stripped: dict[str, dict[tuple, list[Row]]] = {low: {}, high: {}}
    unclocked_high: dict[tuple, list[Row]] = {}
    for r in usable:
        stripped[r["tier"]].setdefault(point(r, MODEL_PARAMS), []).append(r)
        if low == "est_fpga" and r["tier"] == high:
            unclocked_high.setdefault(point(r, (*MODEL_PARAMS, *CLOCK_PARAMS),
                                            with_clock=False), []).append(r)
    out = []
    for key in by_tier[low]:
        lo, _ = _latest(by_tier[low], key)
        if lo is None:
            continue
        his = []
        hi, _ = _latest(by_tier[high], key)
        if hi is not None:
            his = [hi]
        elif low == "est_fpga" and clock_of(lo) is None:
            # Yosys synth_xilinx (est_fpga) is untimed: clockless est_fpga records pair
            # against each target clock recorded at synth_fpga / route_fpga.
            cands = unclocked_high.get(
                point(lo, (*MODEL_PARAMS, *CLOCK_PARAMS), with_clock=False), []
            )
            by_clk: dict[str, list[Row]] = {}
            for r in cands:
                by_clk.setdefault(_params_key(r), []).append(r)
            his = [_latest_row(g) for _, g in sorted(by_clk.items())]
        else:
            others = stripped[high].get(point(lo, MODEL_PARAMS), [])
            if has_model(lo):  # a simulated model against the card: high without one
                cand = [r for r in others if not has_model(r)]
                his = [_latest_row(cand)] if cand else []
            else:  # a model-free prediction against each simulated model's latest
                by_model: dict[str, list[Row]] = {}
                for r in others:
                    by_model.setdefault(_params_key(r), []).append(r)
                his = [_latest_row(g) for _, g in sorted(by_model.items())]
        for hi in his:
            out.append(_fidelity_row(lo, hi, metric, low, high))
    return out


def _fidelity_row(lo: Row, hi: Row, metric: str, low: str, high: str) -> Row:
    """One fidelity pair; ``params`` are the low record's plus the model or target clock a
    high record alone names (so pairs against two simulated models or clocks stay apart)."""
    lo_v, hi_v = value(lo, metric), value(hi, metric)
    extra_keys = (*MODEL_PARAMS, *(CLOCK_PARAMS if low == "est_fpga" and clock_of(lo) is None
                                   else ()))
    model = {k: v for k, v in (hi.get("params") or {}).items() if k in extra_keys}
    return {
        "study": lo["study"],
        "unit": lo["unit"],
        "variant": lo.get("variant", ""),
        "params": {**(lo.get("params") or {}), **model},
        "workload": lo.get("workload", ""),
        "metric": metric,
        "low": low,
        "high": high,
        "low_value": lo_v,
        "high_value": hi_v,
        "ratio": _ratio(lo_v, hi_v),
        "low_id": lo["id"],
        "high_id": hi["id"],
    }


def fidelity_summary(pairs: Iterable[Row]) -> Row:
    """Spread of the low/high ratios: count, geometric mean, min, max (positive ratios
    only; ``n_unusable`` counts pairs whose ratio is undefined or not positive)."""
    pairs = list(pairs)
    ratios = [p["ratio"] for p in pairs if isinstance(p.get("ratio"), float) and p["ratio"] > 0]
    out: Row = {"n": len(ratios), "n_unusable": len(pairs) - len(ratios)}
    if ratios:
        out.update(
            geomean=math.exp(sum(math.log(x) for x in ratios) / len(ratios)),
            min=min(ratios),
            max=max(ratios),
        )
    return out


def cell(v: Any) -> str:
    if isinstance(v, dict):
        if set(v) == {"value", "unit"}:
            return cell(v["value"])
        return " ".join(f"{k}={cell(x)}" for k, x in v.items())
    if isinstance(v, bool) or v is None:
        return "" if v is None else str(v).lower()
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, list):
        return ", ".join(cell(x) for x in v)
    return str(v).replace("|", "\\|").replace("\n", " ")


def _lookup(row: Row, col: str) -> Any:
    if col in row:
        return row[col]
    if "." in col:
        cur: Any = row
        for part in col.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur
    if col in row.get("metrics", {}):
        return row["metrics"][col]["value"]
    return row.get("params", {}).get(col)


def default_columns(rows: list[Row]) -> list[str]:
    if rows and all("metrics" in r for r in rows):
        metrics = sorted({m for r in rows for m in r["metrics"]})
        return ["unit", "variant", "role", "tier", "params", *metrics]
    cols: list[str] = []
    for r in rows:
        cols.extend(k for k in r if k not in cols)
    return cols


def table(rows: Iterable[Row], columns: list[str] | None = None) -> str:
    """A markdown table. A column is a field name, a dotted path (``params.K``,
    ``metrics.lut.unit``), or a bare metric or parameter name of a record."""
    rows = list(rows)
    cols = list(columns) if columns else default_columns(rows)
    if not cols:
        return ""
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(_lookup(r, c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
