"""``asp regress --coverage``: Verilator's own coverage of the testbenches, read with
``verilator_coverage`` (no report or renderer of ours).

Each testbench is built with ``--coverage-line --coverage-toggle --coverage-user`` and
writes its ``coverage.dat``; :func:`summarize` merges them (``verilator_coverage
--write``), writes the tool's summary and hierarchy report and an annotated copy of every
source (``--annotate``: uncovered lines marked), and takes the tool's per-design-unit
summary as the numbers per module: line, toggle, branch and ``user`` (the cover statements
of the property files, ``verify/props``). A floor is advisory: modules under it are named,
nothing fails.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path

FLOOR = 0.9  # advisory line-coverage floor (a module under it is named, never failed)
KINDS = ("line", "toggle", "branch", "user")
_UNIT = re.compile(r"^  (\S+)$")
_ROW = re.compile(r"^    (\w+)\s*:\s*[\d.]+%\s*\(\s*(\d+)/\s*(\d+)\)")


def parse_units(report: str) -> dict[str, dict[str, list[int]]]:
    """``{module: {kind: [hit, total]}}`` from the "Design Unit Coverage Summary" section of
    ``verilator_coverage --report``; the parameter suffix Verilator gives a specialised
    module (``asp_stream_in_chk__W10_WB3``) is dropped and its counts added."""
    units: dict[str, dict[str, list[int]]] = {}
    section, cur = False, None
    for line in report.splitlines():
        if line.startswith("Design Unit Coverage Summary"):
            section = True
            continue
        if section and line and not line.startswith(" "):
            break
        if not section:
            continue
        m = _UNIT.match(line)
        if m:
            cur = units.setdefault(m.group(1).split("__", 1)[0], {})
            continue
        m = _ROW.match(line)
        if m and cur is not None and m.group(1) in KINDS:
            got = cur.setdefault(m.group(1), [0, 0])
            got[0] += int(m.group(2))
            got[1] += int(m.group(3))
    return units


def summarize(dat_files: Iterable[Path], design: Iterable[str], out_dir: Path,
              floor: float = FLOOR) -> dict[str, Any]:
    """Merge the testbenches' coverage, write the tool's reports under ``out_dir`` and
    return ``{"modules": {name: {kind: [hit, total]}}, "checkers": {...}, "under_floor",
    "artifacts"}`` (``skipped`` when verilator_coverage is absent)."""
    exe = tool_path("verilator_coverage")
    dats = [str(d) for d in dat_files if Path(d).is_file()]
    if exe is None:
        return {"skipped": True, "error": "verilator_coverage not found"}
    if not dats:
        return {"skipped": True, "error": "no testbench wrote coverage data"}
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = out_dir / "coverage.dat"
    for args in (["--write", str(merged), *dats],
                 ["--annotate", str(out_dir / "annotated"), "--annotate-min", "1",
                  str(merged)]):
        p = launch.tool("verilator_coverage", args, exe=exe, timeout=600)
        if not p.ran:
            return {"skipped": True, "error": f"verilator_coverage did not run: {p.why()}"}
        if p.returncode != 0:
            return {"skipped": True, "error": f"verilator_coverage failed: {p.stderr[-300:]}"}
    p = launch.tool("verilator_coverage", ["--report", "summary,hier", str(merged)], exe=exe,
                    timeout=600)
    if not p.ran:
        return {"skipped": True, "error": f"verilator_coverage did not run: {p.why()}"}
    (out_dir / "report.txt").write_text(p.stdout)
    units = parse_units(p.stdout)
    names = set(design)
    modules = {k: v for k, v in sorted(units.items()) if k in names}
    checkers = {k: v for k, v in sorted(units.items()) if k not in names}
    under = sorted(k for k, v in modules.items() if "line" in v and v["line"][1]
                   and v["line"][0] / v["line"][1] < floor)
    doc = {"modules": modules, "checkers": checkers, "floor": floor, "under_floor": under,
           "artifacts": {"merged": str(merged), "report": str(out_dir / "report.txt"),
                         "annotated": str(out_dir / "annotated")}}
    (out_dir / "coverage.json").write_text(json.dumps(doc, indent=2) + "\n")
    doc["json"] = str(out_dir / "coverage.json")
    return doc


def pct(pair: list[int] | None) -> str:
    if not pair or not pair[1]:
        return "-"
    return f"{100 * pair[0] / pair[1]:.1f}% ({pair[0]}/{pair[1]})"


def lines(doc: dict[str, Any]) -> list[str]:
    """The per-module table printed by ``asp regress --coverage``."""
    out = [f"   {'module':<24} {'line':<18} {'toggle':<20} {'branch':<16} cover"]
    for name, v in doc["modules"].items():
        out.append(f"   {name:<24} {pct(v.get('line')):<18} {pct(v.get('toggle')):<20} "
                   f"{pct(v.get('branch')):<16} {pct(v.get('user'))}")
    user = [v["user"] for v in doc["checkers"].values() if "user" in v]
    if user:
        hit, tot = sum(u[0] for u in user), sum(u[1] for u in user)
        out.append(f"   property cover statements hit in simulation: {hit}/{tot}")
    if doc["under_floor"]:
        out.append(f"   advisory: line coverage under {doc['floor']:.0%} in "
                   + ", ".join(doc["under_floor"]) + f" (uncovered lines marked in "
                   f"{doc['artifacts']['annotated']})")
    return out
