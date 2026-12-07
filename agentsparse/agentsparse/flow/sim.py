"""``asp sim <module>``: one module's testbench, without the rest of the regression.

The inner loop of RTL work: the bench of ``tb/<module>/`` against the study's sources
(the property files bound as live assertions, as in ``asp regress``), at the default point
or a ``--set`` point, optionally only the tests a regular expression selects (``--test``;
any characters: the makefile quotes the filter).

It is honest about what it is not: the result line names what ran (one bench, which
tests, which point and seed) and what did not (the golden tests, lint, the other benches,
the proofs, synthesis), and it writes no record: ``asp regress`` is the verdict and the
evidence. ``--trace-on-fail``: when a test fails, the failing tests run again with a VCD
of their own (a separate build, so the plain one stays cached) and the ``asp trace``
command that shows the signals around the failure is printed.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentsparse import study as study_mod
from agentsparse.study import build_root

from . import params, regress, rtl

NOT_RUN = "golden tests, lint, the other modules' benches, the proofs, synthesis"


def _times(results: Path) -> dict[str, str]:
    """The simulated time at the end of each test of a cocotb results.xml, with its unit
    (``"80.0ns"``; cocotb 2 writes ``sim_time_stop`` and ``sim_time_unit`` properties)."""
    try:
        cases = ET.parse(results).findall(".//testcase")
    except (OSError, ET.ParseError):
        return {}
    out = {}
    for c in cases:
        props = {p.get("name"): p.get("value") for p in c.findall("./properties/property")}
        stop, unit = props.get("sim_time_stop"), props.get("sim_time_unit") or "ns"
        if stop is None and c.get("sim_time_ns"):
            stop, unit = c.get("sim_time_ns"), "ns"
        if stop is not None:
            out[c.get("name", "")] = f"{float(stop):g}{unit}"
    return out


def run(module: str, *, root: str | Path | None = None,
        overrides: dict[str, Any] | None = None, test: str | None = None,
        trace_on_fail: bool = False, seed: int | None = None,
        echo: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Run ``tb/<module>/test_<module>.py`` at one point; returns the bench's verdict with
    ``ran`` / ``not_run`` and, after a traced re-run, ``trace`` and ``trace_cmd``."""
    say = echo or (lambda s: None)
    st = study_mod.load(root)
    if st.flavor != "rtl":
        raise ValueError("asp sim runs the cocotb benches of an rtl-flavor study")
    root_p = st.root
    benches = rtl.testbenches(root_p, st.top)
    if module not in benches:
        raise ValueError(f"no testbench tb/{module}/test_{module}.py (benches: "
                         f"{', '.join(benches) or 'none'})")
    tools = rtl.sim_tools()
    if not tools["ok"]:
        return {"ok": True, "skipped": True, "error": f"missing {tools['missing']}",
                "ran": "nothing", "not_run": f"tb/{module}, {NOT_RUN}"}
    ov = dict(overrides or {})
    point = params.point_name(ov)
    build = build_root(root_p) / point
    gen = root_p / params.HEADER["rtl"].parent if not ov else build / "gen"
    values = params.mirror_check(root_p, "rtl", ov, gen)
    committed = root_p / params.HEADER["rtl"].parent
    incdirs = [gen, *([committed] if gen != committed else [])]
    from agentsparse.verify import prove

    srcs = regress.design_sources(root_p)
    srcs = srcs + prove.sim_sources(srcs, root_p)
    env = {"ASP_SEED": str(seed)} if seed is not None else {}
    say(f"── sim {module} (study {st.name}, point {point}"
        + (f", tests matching {test!r}" if test else "") + (f", seed {seed}" if seed else "")
        + ")")
    r = rtl.run_cocotb(root_p, module, srcs, incdirs, build, values, echo=echo,
                       test_filter=test, extra_env=env)
    r["ran"] = (f"tb/{module} at {point}: {r.get('tests', 0)} test(s)"
                + (f" matching {test!r}" if test else ""))
    r["not_run"] = NOT_RUN
    if test and r.get("tests", 0) == 0 and not r.get("error"):
        r["ok"] = False
        r["error"] = f"no test of tb/{module} matches {test!r}"
    if not r["ok"] and trace_on_fail and r.get("failures"):
        names = [f["test"].rsplit(".", 1)[-1] for f in r["failures"]]
        import re

        # cocotb matches the filter against a test's full name (test_<module>.<name>)
        pattern = r"(^|\.)(" + "|".join(re.escape(n) for n in names) + ")$"
        tbuild = build / "trace"  # its own build and results, the plain run's kept
        vcd = tbuild / "sim" / module / "fail.vcd"
        vcd.parent.mkdir(parents=True, exist_ok=True)
        vcd.unlink(missing_ok=True)
        say(f"   failed: {', '.join(names)}; again with a VCD ({vcd})")
        t = rtl.run_cocotb(root_p, module, srcs, incdirs, tbuild, values, echo=echo,
                           test_filter=pattern, trace=vcd, extra_env=env)
        if vcd.is_file():
            ends = _times(tbuild / "sim" / module / "results.xml")
            first = names[0]
            around = ends.get(first) or "end"
            r["trace"] = str(vcd)
            r["trace_cmd"] = f"asp trace {vcd} --around {around}"
            r["trace_note"] = (f"the traced run of {first} ended at {around} (a cocotb "
                               "test ends at its failure); same seed, same tests")
            r["traced_rerun_ok"] = bool(t.get("ok"))
        else:
            r["trace_error"] = t.get("error") or "the traced run wrote no VCD"
    return r


def render(r: dict[str, Any]) -> list[str]:
    """The result lines: verdict, what ran, what did not, the failures and the trace."""
    if r.get("skipped"):
        return [f"SIM SKIPPED: {r['error']}; not run: {r['not_run']}"]
    head = "SIM PASSED" if r.get("ok") else "SIM FAILED"
    lines = [f"{head}: {r.get('passed', 0)}/{r.get('tests', 0)} passed; ran {r['ran']}; "
             f"not run: {r['not_run']}; no record written (asp regress is the verdict)"]
    if r.get("error"):
        lines.append(f"  {r['error']}")
    for f in r.get("failures", []):
        lines.append(f"  {f['test']}: {f['message'][:300]}")
    if r.get("trace_cmd"):
        lines.append(f"  trace: {r['trace']} ({r['trace_note']})")
        lines.append(f"  show it: {r['trace_cmd']}")
    elif r.get("trace_error"):
        lines.append(f"  no trace: {r['trace_error']}")
    if not r.get("ok") and r.get("log"):
        lines.append(f"  log: {r['log']}")
    return lines
