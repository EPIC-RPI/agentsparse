"""How the dossier presents a metric: one place for display name, unit, precision, which
direction is better and how a value is set against the baseline.

Metric names are the record names of the results contract (``results.md``, "Metric
names"); nothing here adds a record field. Every table of the brief formats a metric
through :func:`value_text` and :func:`ratio_text`, so a number reads the same wherever it
appears.

- ``ratio = "x"``: candidate ÷ baseline as an x-fold (``×1.49``), for counts, areas,
  cycles, bytes and power: "1.49 times the baseline".
- ``ratio = "pct"``: the change against the baseline in percent (``+77.2 %``), for task
  metrics where the difference is the point (perplexity, an error rate).
- ``ratio = "pp"``: the difference in percentage points, for a fraction shown in percent
  (accuracy, port efficiency): ``-1.2 pp``.
- ``ratio = ""``: no comparison (a slack, or a metric that already is a ratio such as a
  projected speedup).

``better`` is ``lower``, ``higher`` or ``""`` (no preferred direction). The brief's header
says it with an arrow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Metric:
    name: str  # the record's metric name
    label: str  # display name
    unit: str = ""  # display unit (after ``scale``)
    group: str = ""  # task | fpga | asic | behaviour | projection
    better: str = ""  # lower | higher | ""
    ratio: str = "x"  # x | pct | pp | ""
    digits: int = 4  # significant digits of a non-integer value
    scale: float = 1.0  # display = record value * scale (W -> mW, fraction -> %)
    priority: int = 50  # lower first, when columns must be dropped

    def header(self, tier: str = "") -> str:
        arrow = {"lower": " ↓", "higher": " ↑"}.get(self.better, "")
        unit = f" ({self.unit})" if self.unit and self.unit != "×" else ""
        return f"{self.label}{unit}{arrow}"


# The headline metrics a brief may show, in column order within each group. ``group``
# decides the column block: task metric, FPGA routed cost, ASAP7 routed cost, behaviour in
# the harness, projection.
METRICS: tuple[Metric, ...] = (
    # task: the accuracy link first, then the error metrics of an arithmetic unit
    Metric("ppl", "Perplexity", "", "task", "lower", "pct", 4, priority=0),
    Metric("accuracy", "Accuracy", "%", "task", "higher", "pp", 3, 100.0, priority=0),
    Metric("mred", "Mean rel. error", "%", "task", "lower", "", 3, 100.0, priority=1),
    Metric("med", "Mean error distance", "lsb", "task", "lower", "", 4, priority=2),
    Metric("error_rate", "Error rate", "%", "task", "lower", "", 3, 100.0, priority=3),
    # FPGA cost (routed where it exists)
    Metric("lut", "LUT", "", "fpga", "lower", "x", priority=10),
    Metric("ff", "FF", "", "fpga", "lower", "x", priority=12),
    Metric("bram_tiles", "BRAM", "", "fpga", "lower", "x", priority=14),
    Metric("dsp", "DSP", "", "fpga", "lower", "x", priority=14),
    Metric("wns_ns", "WNS", "ns", "fpga", "higher", "", 3, priority=13),
    # ASAP7 cost
    Metric("area_um2", "Area", "µm²", "asic", "lower", "x", priority=11),
    Metric("power_dyn_w", "Dyn. power", "mW", "asic", "lower", "x", 3, 1000.0, priority=15),
    Metric("fmax_mhz", "fmax", "MHz", "asic", "higher", "x", 4, priority=20),
    # the datapath's (in2reg, reg2reg) fmax, beside the worst path's (2026-11-29): implied
    # at the run's clock, with the input delay a share of the period, so it moves with
    # the clock (asic.reports.group_timing); columns compare one clock only
    Metric("fmax_datapath_mhz", "fmax (datapath, at its clock)", "MHz", "asic", "higher",
           "x", 4, priority=21),
    # behaviour in the harness (or the unit's own simulation)
    Metric("port_efficiency", "Port efficiency", "%", "behaviour", "higher", "x", 3, 100.0,
           priority=5),
    Metric("cycles_per_elem", "Cycles / elem", "", "behaviour", "lower", "x", 4, priority=6),
    Metric("latency_cycles", "Latency", "cycles", "behaviour", "lower", "x", priority=7),
    Metric("cycles", "Cycles", "", "behaviour", "lower", "x", priority=7),
    Metric("time_us", "Time", "µs", "behaviour", "lower", "x", 4, priority=7),
    Metric("bytes_read", "Bytes read", "", "behaviour", "lower", "x", priority=8),
    Metric("gbps", "Bandwidth", "GB/s", "behaviour", "higher", "x", 4, priority=9),
    # projection: already ratios against the baseline
    Metric("speedup", "Unit speedup, projected", "×", "projection", "higher", "", 3,
           priority=4),
    Metric("end_to_end_speedup", "End-to-end speedup, projected", "×", "projection",
           "higher", "", 3, priority=4),
)

BY_NAME: dict[str, Metric] = {m.name: m for m in METRICS}

GROUPS = ("task", "fpga", "asic", "behaviour", "projection")

GROUP_TITLES = {"task": "task metric", "fpga": "FPGA cost", "asic": "ASAP7 cost",
                "behaviour": "behaviour", "projection": "projection"}

# At most this many metrics of one group become columns (the first present, in order);
# the cycles family counts as one (the first present of cycles_per_elem, latency, cycles).
GROUP_LIMIT = {"task": 1, "fpga": 5, "asic": 2, "behaviour": 3, "projection": 2}
CYCLE_FAMILY = ("cycles_per_elem", "latency_cycles", "cycles", "time_us")

# Tiers a cost column prefers, best first (routed before synthesised before estimated).
TIER_PREFERENCE = {
    "fpga": ("fpga", "route_fpga", "synth_fpga", "est_fpga", "est_hls"),
    "asic": ("route_asic", "synth_asic"),
}

MARKERS = {
    "estimated": ("~", "estimated: modelled or a stand-in, not measured"),
    "provisional": ("‡", "provisional: priced at a provisional landing spot"),
    "failed": ("✗", "failed run (ok: false) the author cites as a negative result"),
    "stale": ("†", "stale: an input the record consumed changed since"),
    "dirty": ("°", "recorded from a modified working tree (no commit holds its source)"),
    "unlike": ("≠", "its ratio divides by a baseline recorded differently (tool or framework "
                    "version, workload or parameters; listed below the table)"),
    "spread": ("≈", "within flow spread: an ASAP7 routed area less than 2 % from the "
                    "baseline is the flow's run-to-run floorplan noise (docs/asic.md), not "
                    "a difference"),
    "ports": ("⊥", "ports timed otherwise than the study declares (study.toml [target] "
                   "io_delay_ns; absent: untimed): untimed, or other delays (listed below "
                   "the table)"),
    "point": ("·", "a projection quoted as one value: the record states no band, so its "
                     "uncertainty is not quantified"),
}
NOT_MEASURED = "not measured"

# The flow's stated run-to-run spread of a metric at a tier, as a relative difference: a
# ratio closer to 1 than this is marked "within flow spread" (``spread``). Only spreads
# the documentation states are listed: ASAP7 routed area, "treat routed area differences
# under ~1-2 % as floorplan noise" (docs/asic.md, section 3, rule for studies; measured
# 0.4-1.1 % over utilization and net-renaming runs). No spread is recorded for the FPGA
# flow, power, timing or the pre-layout ASIC tier, so nothing else is marked.
FLOW_SPREAD: dict[tuple[str, str], float] = {("route_asic", "area_um2"): 0.02}


def within_spread(metric: str, tier: str, ratio: float | None) -> bool:
    """Candidate ÷ baseline ``ratio`` of ``metric`` at ``tier`` lies inside the flow's
    stated run-to-run spread (:data:`FLOW_SPREAD`)."""
    spread = FLOW_SPREAD.get((tier, metric))
    return spread is not None and ratio is not None and abs(ratio - 1.0) < spread


def metric(name: str) -> Metric:
    """The presentation of ``name``; a metric not listed reads as its own name."""
    return BY_NAME.get(name) or Metric(name, name.replace("_", " "), "", "", "", "x")


def _number(v: float, digits: int) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer() and abs(v) >= 100):
        return f"{int(v):,}"
    if not isinstance(v, int | float) or math.isnan(v) or math.isinf(v):
        return str(v)
    if v == 0:
        return "0"
    mag = math.floor(math.log10(abs(v)))
    if abs(v) >= 1e6:
        return f"{v:.{max(digits - 1, 1)}e}".replace("e+0", "e").replace("e+", "e")
    decimals = max(digits - 1 - mag, 0)
    text = f"{v:,.{decimals}f}"
    if "." in text:  # 0.5 and 7.72, not 0.5000 and 7.720
        text = text.rstrip("0").rstrip(".")
    return text


def value_text(name: str, v: Any) -> str:
    """A record value of metric ``name`` as the brief prints it (scaled, rounded)."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    m = metric(name)
    if not isinstance(v, int | float):
        return str(v)
    shown = v * m.scale if m.scale != 1.0 else v
    if m.name == "wns_ns":
        return f"{shown:+.3f}"
    return _number(shown, m.digits) + ("×" if m.unit == "×" else "")


def ratio_value(name: str, cand: Any, base: Any) -> float | None:
    """What :func:`ratio_text` shows, as a number (``None`` when it shows nothing)."""
    m = metric(name)
    if not m.ratio or not all(isinstance(x, int | float) and not isinstance(x, bool)
                              for x in (cand, base)):
        return None
    if m.ratio == "x":
        return cand / base if base else None
    if m.ratio == "pct":
        return (cand - base) / base * 100.0 if base else None
    if m.ratio == "pp":
        return (cand - base) * 100.0
    return None


def ratio_text(name: str, cand: Any, base: Any) -> str:
    """The candidate against the baseline, as metric ``name`` states it (``×1.49``,
    ``+77.2 %``, ``-1.2 pp``), or "" when it has no comparison."""
    return format_ratio(name, ratio_value(name, cand, base))


def format_ratio(name: str, r: float | None) -> str:
    """A ratio :func:`ratio_value` computed, as metric ``name`` states it."""
    if r is None:
        return ""
    style = metric(name).ratio
    if style == "x":  # two decimals below 10, so a column of ratios lines up
        if r >= 1000:
            return f"×{r:.2e}".replace("e+0", "e").replace("e+", "e")
        if r < 1:
            return f"×{r:#.3g}"  # three digits below 1: ×0.125, ×0.900
        return f"×{r:.2f}" if r < 10 else f"×{r:.1f}" if r < 100 else f"×{r:.0f}"
    if style == "pct":
        if abs(r) >= 1000:  # a collapse: say how many times the baseline it is
            return f"×{r / 100 + 1:.2g}".replace("e+0", "e").replace("e+", "e")
        return f"{r:+.{1 if abs(round(r, 2)) >= 1 else 2}f} %"
    return f"{r:+.1f} pp"


def better_word(name: str) -> str:
    """``lower is better`` / ``higher is better`` / ""."""
    b = metric(name).better
    return f"{b} is better" if b else ""


def rules_table() -> list[list[str]]:
    """The presentation rules as table rows (for docs and the audit)."""
    rows = []
    for m in METRICS:
        how = {"x": "candidate ÷ baseline (×)", "pct": "change in %",
               "pp": "difference in percentage points", "": "none"}[m.ratio]
        rows.append([f"`{m.name}`", m.label, m.unit or "", GROUP_TITLES[m.group],
                     better_word(m.name), how,
                     f"×{m.scale:g}" if m.scale != 1.0 else ""])
    return rows
