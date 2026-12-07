"""Cheap early warnings that a unit may not route in a link, from one out-of-context
synthesis (``asp synth``) and read again by ``asp lint``. Advisory: each states its
threshold, where the threshold comes from (the calibration links of ``docs/fit.md``) and
the reading; none fails a step and none prescribes a design change.

From the synthesis's own reports in its Vivado work directory:

- **an address shared by a wide distributed-RAM buffer**: a net driving
  :data:`LUTRAM_LOADS` or more LUTRAM cells (``synth_fanout.tsv``, written by
  ``vivado_ooc.tcl``);
- **a wide net**: fan-out of :data:`FANOUT` or more (any driver);
- **the unit's share of the region the shell leaves it**: its LUTs over the slice
  capacity of the platform region left to a kernel (the region model ``asp fit`` uses,
  :data:`agentsparse.flow.fit.REGION_FILE`), above :data:`REGION_SHARE`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# The thresholds and what the calibration (flow/fit.py CALIBRATION, docs/fit.md) counted at
# them: each warning states the count, built from the rows, never a single case. A warning
# says "this structure was as large in kernels whose links were counted", not "this kernel
# will fail": some kernels above each threshold linked at their clock.
LUTRAM_LOADS = 512
FANOUT = 5000
REGION_SHARE = 0.25


def _counted(rows: list[dict[str, Any]], what: str) -> str:
    from .fit import _count, _outcomes

    if not rows:
        return f"no calibration kernel {what}"
    return f"of the {_count(rows)} calibration kernels {what}, {_outcomes(rows)}"


def case_line(key: str, threshold: float, label: str) -> str:
    """The threshold and what the calibration's linked kernels at and below it did, counted
    (``key``: a CALIBRATION column; ``label``: the threshold as the warning names it)."""
    from .fit import linked_rows

    rows = [c for c in linked_rows() if c.get(key) is not None]
    above = [c for c in rows if c[key] >= threshold]
    below = [c for c in rows if c[key] < threshold]
    return (f"threshold {label}: {_counted(above, 'at or above it')}; "
            f"{_counted(below, 'below it')} (docs/fit.md)")


def region_case(capacity: int | None) -> str:
    """The region-share threshold, counted on the calibration kernels' synthesized LUT over
    the region model's capacity."""
    from .fit import linked_rows

    cap = capacity or 0
    rows = [{**c, "share": c["lut"] / cap} for c in linked_rows() if cap]
    above = [c for c in rows if c["share"] >= REGION_SHARE]
    below = [c for c in rows if c["share"] < REGION_SHARE]
    return (f"threshold {100 * REGION_SHARE:.0f} %: {_counted(above, 'at or above it')}; "
            f"{_counted(below, 'below it')} (docs/fit.md)")


def case_lutram() -> str:
    return case_line("synth_lutram_loads", LUTRAM_LOADS, f"{LUTRAM_LOADS} LUTRAM loads")


def case_fanout() -> str:
    return case_line("synth_fanout", FANOUT, f"fan-out {FANOUT:,}")


def case_share(capacity: int | None) -> str:
    return region_case(capacity)


def read_fanout(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.is_file():
        return rows
    for ln in path.read_text(errors="replace").splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        if len(parts) in (5, 6):  # 5: before the reset-pin column
            rows.append({"fanout": int(parts[0]), "driver": parts[1],
                         "lutram_loads": int(parts[2]), "ce_loads": int(parts[3]),
                         "sr_loads": int(parts[4]) if len(parts) == 6 else 0,
                         "net": parts[-1]})
    return rows


def buffer_of(net: str) -> str:
    """The instance holding a distributed-RAM address net: the net's path without its
    last part, and without a RAM cell's name (``mem_q_reg_0_15_98_111/ADDRH1``) or a
    register's (``rd_data_q_reg[253]_1[0]``)."""
    parts = net.split("/")[:-1]
    while parts and re.search(r"_reg(\b|_|\[)", parts[-1]):
        parts = parts[:-1]
    return "/".join(parts) or net


def region_capacity(region: dict[str, Any] | None) -> int | None:
    """LUTs the region model leaves a kernel: its slice capacity minus the prohibited
    sites (8 LUT per slice), as recorded with the model."""
    if not region:
        return None
    cap = region.get("free_lut")
    return int(cap) if cap else None


def warnings(workdir: str | Path, *, stage: str = "synth", lut: int | None = None,
             region: dict[str, Any] | None = None, harness: str | None = None
             ) -> list[str]:
    """The advisory lines for the Vivado run in ``workdir`` (``asp synth``'s
    ``build/<point>/synth/vivado``)."""
    work = Path(workdir)
    out: list[str] = []
    fan = read_fanout(work / f"{stage}_fanout.tsv")
    # one line per buffer: the address nets of one LUTRAM buffer (its write and read
    # addresses, each seen through the RAM cells it reaches) are one finding
    by_buf: dict[str, dict[str, Any]] = {}
    for r in fan:
        if r["lutram_loads"] >= LUTRAM_LOADS:
            buf = buffer_of(r["net"])
            if buf not in by_buf or r["lutram_loads"] > by_buf[buf]["lutram_loads"]:
                by_buf[buf] = r
    groups: dict[str, list[str]] = {}  # generate indices folded: one line per family
    for buf in by_buf:
        groups.setdefault(re.sub(r"\[\d+\]", "[*]", buf), []).append(buf)
    for fam, bufs in sorted(groups.items(),
                            key=lambda kv: -max(by_buf[b]["lutram_loads"] for b in kv[1])):
        r = max((by_buf[b] for b in bufs), key=lambda x: x["lutram_loads"])
        many = f" ({len(bufs)} buffers)" if len(bufs) > 1 else ""
        out.append(f"placement warning: an address of `{fam}`{many} drives "
                   f"{r['lutram_loads']} distributed-RAM cells (fan-out {r['fanout']}, "
                   f"{r['driver']}; {case_lutram()})")
    # a reset is a wide net by nature (and replicated or put on a clock buffer by the
    # tools): only data and enable nets are counted
    wide = [r for r in fan if r["fanout"] >= FANOUT and r["lutram_loads"] < LUTRAM_LOADS
            and r["sr_loads"] < r["fanout"] / 2]
    if wide:
        top = ", ".join(f"`{r['net']}` {r['fanout']:,} ({r['driver']}"
                        + (", clock enables" if r["ce_loads"] > r["fanout"] / 2 else "")
                        + ")" for r in wide[:3])
        out.append(f"placement warning: {len(wide)} net(s) with fan-out of {FANOUT:,} or more: "
                   f"{top}{' ...' if len(wide) > 3 else ''} ({case_fanout()})")
    from .fit import FIT_HARNESSES

    cap = region_capacity(region)
    if lut and cap and harness in ("operator", "memory-path", "stream"):
        share = lut / cap
        if share >= REGION_SHARE:
            out.append(f"placement warning: the unit's {lut:,} LUT are {100 * share:.0f} % of "
                       f"the {cap:,} LUT the platform region leaves a kernel "
                       f"({case_share(cap)}); "
                       + ("run asp fit before asp deploy build" if harness in FIT_HARNESSES
                          else f"asp fit cannot build the {harness} harness's kernel: the "
                          "link is the first placement in the region"))
    return out


def load_region_quiet() -> dict[str, Any] | None:
    from .fit import FitError, load_region

    try:
        return load_region()
    except (OSError, ValueError, FitError):
        return None
