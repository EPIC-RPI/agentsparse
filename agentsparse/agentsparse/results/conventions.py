"""Record conventions a JSON schema cannot state (docs/contracts/results.md, "Conventions").

The schema (``schema.json``) fixes a record's shape; these rules fix the meaning of shared
metric names, ``tools`` keys, ``params`` keys and ``workload`` forms:

- **bands**: ``<metric>_low`` / ``<metric>_high`` beside ``<metric>`` (the nominal) bound
  it, ``low <= nominal <= high``; one never comes without the other. ``inconclusive``
  (bool) on a record with a ratio band (``end_to_end_speedup``, else ``speedup``) says the
  band contains 1, and must agree with it (touching 1 is inconclusive).
- **sizing statistics**: ``acc_bits``, ``acc_abs_sum_bits``, ``acc_hwm_bits``,
  ``acc_bound_bits`` in ``bits`` (whole numbers >= 1), ``saturated`` a ``count`` >= 0.
- **landing spots**: ``tools.spot`` (spot name), ``tools.spot_ref`` (the reference as
  given, ``NAME`` or ``NAME[coef=value,...]``), ``tools.spot_status`` (``reference`` or
  ``provisional``), ``tools.spot_band`` (JSON), and ``tools.projection_fidelity``
  (``low``, ``medium``, ``high``), on projection records only.
- **power activity**: a record with a power metric names its activity source in
  ``workload``: ``default-activity`` or ``<rtl|gate>:<vector set>``; ``activity_coverage``
  (fraction 0..1 of the annotated pins or nets) belongs to an ``rtl:``/``gate:`` record.
- **memory model**: a result of the HBM model (:func:`on_memory_model`: a ``behaviour``
  record of a memory-model harness, ``MEMORY_HARNESSES`` = memory-path, stream, operator,
  at ``sim_rtl``, or at ``model`` priced by ``hbm_pricing``) names its preset in
  ``params.memory`` (a non-empty string); the ``model`` one may name its pricing profile
  in ``tools.profile`` instead (an estimator run on a profile, not a simulation on a
  preset).

:func:`problems` lists the violations of one record. ``results.append`` refuses any
violation; ``results.load`` checks the schema only, and ``asp results validate`` reports
convention findings across a file.
"""

from __future__ import annotations

import json
import re
from typing import Any

Row = dict[str, Any]

SIZING_METRICS: dict[str, str] = {
    "acc_bits": "bits",
    "acc_abs_sum_bits": "bits",
    "acc_hwm_bits": "bits",
    "acc_bound_bits": "bits",
    "saturated": "count",
}
POWER_METRICS = ("power_dyn_w", "power_leak_w", "power_total_w")
RATIO_BANDS = ("end_to_end_speedup", "speedup")
SPOT_STATUSES = ("reference", "provisional")
FIDELITIES = ("low", "medium", "high")
ACTIVITY_SOURCES = ("rtl", "gate")
DEFAULT_ACTIVITY = "default-activity"
_SPOT_REF = re.compile(r"^[a-z0-9_]+(\[.*\])?$")
# The relative slack allowed when checking low <= nominal <= high (float noise).
_EPS = 1e-9


def _val(rec: Row, name: str) -> Any:
    m = rec.get("metrics", {}).get(name)
    return m.get("value") if isinstance(m, dict) else None


def _num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def bands(rec: Row) -> dict[str, tuple[Any, Any, Any]]:
    """``{metric: (low, nominal, high)}`` for every band in ``rec`` (nominal may be
    ``None`` when only the bounds were recorded)."""
    m = rec.get("metrics", {})
    out = {}
    for name in m:
        if name.endswith("_low"):
            base = name[: -len("_low")]
            out[base] = (_val(rec, name), _val(rec, base), _val(rec, base + "_high"))
    for name in m:
        if name.endswith("_high") and name[: -len("_high")] not in out:
            base = name[: -len("_high")]
            out[base] = (None, _val(rec, base), _val(rec, name))
    return out


def power_source(rec: Row) -> tuple[str, str]:
    """``(source, vector set)`` of a power record: ``("default", "")``, ``("rtl", set)``,
    ``("gate", set)``, or ``("unstated", "")`` when ``workload`` names no valid activity
    source."""
    w = str(rec.get("workload") or "")
    if w == DEFAULT_ACTIVITY:
        return "default", ""
    head, sep, rest = w.partition(":")
    if sep and head in ACTIVITY_SOURCES:
        return head, rest
    return "unstated", ""


def is_power(rec: Row) -> bool:
    return any(k in rec.get("metrics", {}) for k in POWER_METRICS)


MIGRATION_SCRIPT = "scripts/migrate_records_v1.py"


class UnmigratedRecords(ValueError):
    """A records file a reader cannot read: it predates the 1.0 contracts and was never
    migrated (the readers no longer carry the legacy readings)."""


def require_migrated(rows: list[Row], where: object = "the records file") -> None:
    """Refuse, with one message naming the migration script, a file holding a power
    record whose ``workload`` names no activity source (rule M5 of the migration): the
    pre-1.0 form readers once read as default activity."""
    bad = [r for r in rows if is_power(r) and power_source(r)[0] == "unstated"]
    if bad:
        raise UnmigratedRecords(
            f"{where}: {len(bad)} power record(s) name no activity source in `workload` "
            f"(first: {bad[0].get('id')}): the file predates the 1.0 contracts and was "
            f"never migrated. Migrate it once with `python {MIGRATION_SCRIPT} STUDY_DIR` "
            "from an agentsparse checkout (results.md, Migration), then run again.")


def problems(rec: Row) -> list[str]:
    """Every convention ``rec`` breaks (empty when none)."""
    out: list[str] = []
    m = rec.get("metrics", {})
    for name, (lo, nom, hi) in bands(rec).items():
        if lo is None or hi is None:
            out.append(f"metrics.{name}: a band needs both {name}_low and {name}_high")
            continue
        if not (_num(lo) and _num(hi)):
            out.append(f"metrics.{name}_low/_high must be numbers")
            continue
        slack = _EPS * max(abs(lo), abs(hi), 1.0)
        if lo > hi + slack:
            out.append(f"metrics.{name}: band low {lo} > high {hi}")
        if _num(nom) and not (lo - slack <= nom <= hi + slack):
            out.append(f"metrics.{name}: nominal {nom} outside its band {lo} .. {hi}")
    if "inconclusive" in m:
        v = _val(rec, "inconclusive")
        if not isinstance(v, bool):
            out.append("metrics.inconclusive must be a boolean (unit bool)")
        else:
            ratio = next((r for r in RATIO_BANDS if f"{r}_low" in m and f"{r}_high" in m),
                         None)
            if ratio is not None:
                lo, hi = _val(rec, f"{ratio}_low"), _val(rec, f"{ratio}_high")
                if _num(lo) and _num(hi) and v != (lo <= 1.0 <= hi):
                    out.append(f"metrics.inconclusive is {v} but the {ratio} band {lo} .. "
                               f"{hi} {'contains' if lo <= 1.0 <= hi else 'excludes'} 1")
    for name, unit in SIZING_METRICS.items():
        if name not in m:
            continue
        v, u = _val(rec, name), m[name].get("unit")
        if u != unit:
            out.append(f"metrics.{name}: unit must be {unit!r}, got {u!r}")
        if not (_num(v) and float(v).is_integer()) or v < (1 if unit == "bits" else 0):
            out.append(f"metrics.{name}: must be a whole number "
                       f"{'>= 1' if unit == 'bits' else '>= 0'}, got {v!r}")
    tools = rec.get("tools", {})
    spot_keys = [k for k in tools if k.startswith("spot")]
    if (spot_keys or "projection_fidelity" in tools) and rec.get("link") != "projection":
        out.append("tools.spot* and tools.projection_fidelity belong to projection records")
    if "spot_status" in tools and tools["spot_status"] not in SPOT_STATUSES:
        out.append(f"tools.spot_status must be one of {SPOT_STATUSES}")
    if "projection_fidelity" in tools and tools["projection_fidelity"] not in FIDELITIES:
        out.append(f"tools.projection_fidelity must be one of {FIDELITIES}")
    if "spot_ref" in tools:
        ref = str(tools["spot_ref"])
        if not _SPOT_REF.match(ref) or ("spot" in tools and
                                         ref.split("[", 1)[0] != tools["spot"]):
            out.append(f"tools.spot_ref {ref!r} must be NAME or NAME[coef=value,...] of "
                       "tools.spot")
    if "spot_band" in tools:
        try:
            json.loads(tools["spot_band"])
        except (TypeError, ValueError):
            out.append("tools.spot_band must be JSON")
    if is_power(rec):
        src, vectors = power_source(rec)
        if src == "unstated":
            out.append("power without an activity source in workload ('default-activity' or "
                       "'<rtl|gate>:<vector set>')")
        elif src in ACTIVITY_SOURCES and not vectors:
            out.append(f"workload {rec.get('workload')!r}: name the vector set after "
                       f"'{src}:'")
    if "activity_coverage" in m:
        v = _val(rec, "activity_coverage")
        if not (_num(v) and 0.0 <= v <= 1.0) or m["activity_coverage"].get("unit") != \
                "fraction":
            out.append("metrics.activity_coverage must be a fraction 0..1 (unit fraction)")
        if power_source(rec)[0] not in ACTIVITY_SOURCES:
            out.append("metrics.activity_coverage belongs to an rtl: or gate: power record")
    if on_memory_model(rec):
        mem = (rec.get("params") or {}).get("memory")
        profile = (rec.get("tools") or {}).get("profile") if rec.get("tier") == "model" \
            else None
        if (not isinstance(mem, str) or not mem) and not (isinstance(profile, str) and profile):
            out.append(f"params.memory: a {rec['harness']} {rec['tier']} record names the "
                       "memory preset it ran on (results.md)"
                       + ("; a model-tier record priced by hbm_pricing may name its pricing "
                          "profile in tools.profile instead" if rec.get("tier") == "model"
                          else ""))
    return out


FORMAL_VERDICTS = ("proven", "vacuity_unchecked", "counterexample", "unknown")
#: ``tools`` markers of the record kinds whose ``ok`` is a judgment over several checks
SCENARIO_MARK, PROGRAM_MARK = "scenario_run", "program_run"
SYSTEM_MARK = "system_check"  # bridge.system.record (docs/system-check.md: a proposal)


def _bookkeeping(rec: Row) -> bool:
    return any(str(a).startswith(("retracts:", "migrates:")) for a in rec.get("artifacts") or [])


def kind_problems(rec: Row) -> list[tuple[bool, str]]:
    """Where ``rec``'s ``ok`` contradicts its own evidence, by the rules of its kind
    (results.md: ``formal`` tier, "Scenario runs", "Program runs", "Card runs", ``asp
    fit``'s records, setup and hold at read time), as ``(misread, text)``: ``misread`` is
    true when every reader (``results.query.passed``) would read the record as passed
    although its evidence says it failed, so ``asp results validate`` counts it as an
    error; the rest are warnings (a reader corrects it, or it errs on the side of failed,
    or a record written before the rule lacks a field). Bookkeeping records (retractions,
    migrations) have none. Reported by ``validate`` only: producers are not refused."""
    if _bookkeeping(rec) or "mutants_total" in (rec.get("metrics") or {}):
        return []
    out: list[tuple[bool, str]] = []
    ok = rec.get("ok") is True
    m = rec.get("metrics") or {}
    tools = rec.get("tools") or {}
    if rec.get("tier") == "formal":
        set_ = [k for k in FORMAL_VERDICTS if _val(rec, k)]
        if not set_:
            out.append((ok, "formal record with no verdict (none of " + ", ".join(
                FORMAL_VERDICTS) + " is 1)" + (": read as passed" if ok else "")))
        elif len(set_) > 1:
            out.append((False, f"formal record with {len(set_)} verdicts ({', '.join(set_)}); "
                        "one of them is 1"))
        failing = [k for k in set_ if k in ("counterexample", "unknown")]
        if ok and failing:
            out.append((False, f"formal verdict {failing[0]} stamped ok: true (read as failed)"))
        if not ok and set_ and not failing:
            out.append((False, f"formal verdict {set_[0]} stamped ok: false"))
    if rec.get("link") == "cost" and ok:
        for k in ("wns_ps", "wns_ns", "whs_ps", "whs_ns"):
            v = _val(rec, k)
            if _num(v) and v < 0:
                out.append((False, f"{k} = {v:g} (timing missed) stamped ok: true (read as "
                            "failed)"))
                break
        drc = _val(rec, "drc_violations")
        if _num(drc) and drc > 0:
            out.append((False, f"drc_violations = {drc:g} stamped ok: true (read as failed)"))
    if "fit" in tools and rec.get("link") == "cost" and ok and _val(rec, "routed") is not True:
        out.append((True, "asp fit record stamped ok: true whose kernel did not route "
                    "(metrics.routed is not true)"))
    if str(tools.get(SCENARIO_MARK, "")) == "1":
        if not tools.get("scenario_sha256"):
            out.append((False, "scenario run without tools.scenario_sha256 (names no scenario)"))
        if ok and tools.get("control"):
            if _val(rec, "control_caught") is not True:
                out.append((True, "control scenario stamped ok: true whose control was not "
                            "caught (metrics.control_caught is not true)"))
        elif ok:
            for k in ("bit_exact", "end_bit_exact"):
                if k in m and _val(rec, k) is not True:
                    out.append((True, f"scenario run stamped ok: true with {k} false"))
            for done, of in (("calls_equal", "calls_judged"), ("images_equal", "image_checks")):
                a, b = _val(rec, done), _val(rec, of)
                if _num(a) and _num(b) and a < b:
                    out.append((True, f"scenario run stamped ok: true with {done} {a:g} of "
                                f"{of} {b:g}"))
    if str(tools.get(PROGRAM_MARK, "")) == "1":
        if not tools.get("program_sha256"):
            out.append((False, "program run without tools.program_sha256 (names no program)"))
        if ok:
            if tools.get("halt") not in (None, "HALT"):
                out.append((True, f"program run stamped ok: true that halted {tools['halt']} "
                            "(not HALT)"))
            for done, of in (("calls", "calls_planned"), ("hashes_equal", "hashes_checked"),
                             ("outputs_equal", "outputs_checked")):
                a, b = _val(rec, done), _val(rec, of)
                if _num(a) and _num(b) and a < b:
                    out.append((True, f"program run stamped ok: true with {done} {a:g} of "
                                f"{of} {b:g}"))
            if "bit_exact" in m and _val(rec, "bit_exact") is not True:
                out.append((True, "program run stamped ok: true with bit_exact false"))
    if str(tools.get(SYSTEM_MARK, "")) == "1":
        if not tools.get("manifest_sha256"):
            out.append((False, "system check without tools.manifest_sha256 (names no "
                        "manifest)"))
        if ok:
            if _num(_val(rec, "judgments")) and _val(rec, "judgments") == 0:
                out.append((True, "system check stamped ok: true that judged nothing"))
            for k in ("blocks_failed", "tokens_failed", "guard_bytes_changed"):
                if _num(_val(rec, k)) and _val(rec, k) > 0:
                    out.append((True, f"system check stamped ok: true with {k} "
                                f"{_val(rec, k):g}"))
            a, b = _val(rec, "divergences_explained"), _val(rec, "divergences")
            if _num(a) and _num(b) and a < b:
                out.append((True, "system check stamped ok: true with an unexplained "
                            "divergence"))
            if "bit_exact" in m and tools.get("rung") == "4b" and _val(rec, "bit_exact") \
                    is not True:
                out.append((True, "system check (pair) stamped ok: true with bit_exact "
                            "false"))
    from .card_identity import is_card_run  # (a run on the card: fpga, not cost)

    if is_card_run(rec) and not tools.get("xclbin_sha256") and \
            not tools.get("identity_unverified"):
        out.append((False, "card run that names no bitstream (no tools.xclbin_sha256 and no "
                    "identity_unverified saying why; results.md, Card runs)"))
    return out


MEMORY_HARNESSES = ("memory-path", "stream", "operator")  # as records.MEMORY_HARNESSES
MEMORY_TIERS = ("sim_rtl", "model")


def on_memory_model(rec: Row) -> bool:
    """Whether ``rec`` is a result of the HBM memory model (results.md, "Conventions"): a
    ``behaviour`` record of a memory-model harness at ``sim_rtl`` (the kernel simulation),
    or at ``model`` priced by ``hbm_pricing`` (``tools.estimator``). A study's own
    model-tier record (request counts from its golden model) is not."""
    if rec.get("harness") not in MEMORY_HARNESSES or rec.get("link") != "behaviour":
        return False
    if rec.get("tier") == "sim_rtl":
        return True
    return rec.get("tier") == "model" and str(
        (rec.get("tools") or {}).get("estimator", "")).startswith("hbm_pricing")
