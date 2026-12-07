"""``asp equiv --against REV [--seq] <module>``: the module as it is now against the same
module at git revision ``REV`` of the study, outputs equal in every cycle after reset
(for a behaviour-preserving rewrite, a pipeline retimed or a module made
readable, proven equal instead of re-simulated).

The check is a miter, written here and proven by ``asp prove``'s machinery
(:func:`agentsparse.verify.prove.prove_one`, so the budgets, engines, the free reading of
x-filled selects, the counterexample's ``asp trace`` command and the verdict words are
the same): the study's ``hw/rtl/*.sv`` at ``REV`` are read from git with every module
they define renamed ``asp_old_<name>`` (the library modules are the package's, shared by
both copies), the current module and the old one take the same inputs, and
``a_equal`` asserts each output equal whenever reset is released after the first reset
(both copies' state is then defined). A stream's payload (an output ``<s>_x`` beside an
output ``<s>_valid``) is compared in the cycles its valid is high, what a sink may read:
a rewrite may leave other values on an idle payload (``--every-cycle`` compares it
always); valid and ready themselves are compared in every cycle. Reset is asserted in
the first cycle and free afterwards, so the proof covers resets mid-run too.

With the module's property file (``hw/fv/<module>_props.sv``, bound to the current copy;
``--no-props`` leaves it out) its ``assume`` lines constrain the inputs to what the
module's environment does, and its assertions are proven along. Without assumptions two
copies that differ only on inputs the design never sees (a field changed mid-frame) are
reported unequal, with the trace. A property file whose ``// prove:`` lines name points is
read only at one of them (``--set`` gives the point; an empty line is the defaults, read
without ``--set`` only): elsewhere the check refuses and says which points and
``--no-props`` (2026-11-25: a file written for G_MAX=1, read at the study's G_MAX=4,
stopped the yosys-slang front end on one assertion label in a loop). A file with no
``// prove:`` line names no point and is read at any point.

The verdict: ``proven`` (``abc pdr``, or k-induction with ``--engine smtbmc``: equal in
every reachable state), ``counterexample`` (the first cycle they differ, ``asp trace``
prints it), ``unknown`` (no proof within the
timeout, and no difference in the cycles the bounded check completed: ``depth`` when it
passed, else the depth it reached, or none, as the verdict and the record's
``depth_reached`` say; said as such, never as equal or as a completed bounded check).
A combinational module needs no ``--seq``: the
miter has no state and pdr decides it as a SAT problem, at any input width (``asp equiv``
without ``--against`` enumerates inputs against the golden function, up to
``--max-bits``).

Registers without a reset start free (any value) and independently in the two copies,
as two power-ups would; ``--init zero`` starts every register of both at 0 instead
(memories mapped to registers first, then ``setundef -zero -init``, as the engine study's
hand-written miters did), which proves
equality from that one start state only, and the verdict says so.

Both copies are read with the parameter headers of the working tree: when ``REV``'s
committed headers (``hw/rtl/gen/``) differ from the current ones, the two copies are not
at one point and the check refuses (compare at one point; a parameter change is not a
refactor).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentsparse import study as study_mod
from agentsparse.flow import params
from agentsparse.flow.records import Recorder
from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path
from agentsparse.study import build_root

from . import prove

PREFIX = "asp_old_"
MITER_MODULE = "asp_seq_miter"
_MODULE = re.compile(r"^\s*module\s+(?:automatic\s+|static\s+)?([A-Za-z_]\w*)", re.M)


class SeqEquivError(ValueError):
    """The two revisions cannot be compared (no such revision, headers differ, no module)."""


def _git(root: Path, *args: str) -> str:
    r = launch.git(list(args), cwd=root, timeout=60)
    if r.returncode != 0:
        raise SeqEquivError(f"git {' '.join(args)}: {r.output.strip()[-300:]}")
    return r.stdout


def old_sources(root: Path, rev: str, out: Path) -> tuple[list[Path], dict[str, str]]:
    """``hw/rtl/*.sv`` of revision ``rev`` written under ``out`` with every module they
    define renamed; returns the files and the renaming."""
    _git(root, "rev-parse", "--verify", f"{rev}^{{commit}}")
    names = [n for n in _git(root, "ls-tree", "--name-only", rev, "hw/rtl/").split()
             if n.endswith(".sv")]
    if not names:
        raise SeqEquivError(f"revision {rev} has no hw/rtl/*.sv")
    texts = {n: _git(root, "show", f"{rev}:{n}") for n in names}
    defined = sorted({m for t in texts.values() for m in _MODULE.findall(_strip(t))},
                     key=len, reverse=True)
    rename = {m: PREFIX + m for m in defined}
    pat = re.compile(r"\b(" + "|".join(map(re.escape, defined)) + r")\b") if defined else None
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for n, t in texts.items():
        new = pat.sub(lambda m: rename[m.group(1)], t) if pat else t
        f = out / (PREFIX + Path(n).name)
        f.write_text(new)
        files.append(f)
    return files, rename


def _strip(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)


def same_headers(root: Path, rev: str) -> list[str]:
    """The committed generated headers that differ between ``rev`` and the working tree."""
    gen = params.HEADER["rtl"].parent
    old = {n for n in _git(root, "ls-tree", "--name-only", rev, f"{gen}/").split()}
    now = {str(p.relative_to(root)) for p in (root / gen).glob("*") if p.is_file()}
    diff = []
    for n in sorted(old | now):
        a = _git(root, "show", f"{rev}:{n}") if n in old else None
        b = (root / n).read_text(errors="replace") if n in now else None
        if a != b:
            diff.append(n)
    return diff


def port_list(sources: list[Path], module: str, incdirs: list[Path], work: Path
              ) -> list[dict[str, Any]]:
    """``[{name, direction, width}]`` of ``module`` (yosys, read through slang)."""
    yosys = tool_path("yosys")
    if yosys is None:
        raise SeqEquivError("yosys not found")
    js = work / f"{module}.ports.json"
    incs = " ".join(f"-I {d}" for d in incdirs)
    files = " ".join(str(s) for s in sources)
    script = (f"read_slang -D FORMAL {incs} --top {module} {files}; hierarchy -top {module}; "
              f"select -module {module}; write_json -selected {js}")
    r = launch.yosys(["-q", "-p", script], exe=yosys, timeout=900)
    if r.returncode != 0 or not js.is_file():
        raise SeqEquivError(f"yosys could not read {module}: {r.output[-600:]}")
    mod = json.loads(js.read_text())["modules"][module]
    return [{"name": n, "direction": p["direction"], "width": len(p["bits"])}
            for n, p in mod["ports"].items()]


def payload_of(outs: list[dict[str, Any]]) -> dict[str, str]:
    """Output -> the valid of its stream: ``<s>_x`` beside an output ``<s>_valid``."""
    valids = {p["name"][: -len("_valid")] for p in outs if p["name"].endswith("_valid")}
    out = {}
    for p in outs:
        n = p["name"]
        for s in sorted(valids, key=len, reverse=True):
            if n.startswith(s + "_") and n not in (f"{s}_valid", f"{s}_ready"):
                out[n] = f"{s}_valid"
                break
    return out


def miter(module: str, plist: list[dict[str, Any]], clock: str, reset: str,
          every_cycle: bool = False) -> str:
    """The miter's source: both copies on the same inputs, every output asserted equal (a
    stream's payload in the cycles its valid is high, unless ``every_cycle``)."""
    ins = [p for p in plist if p["direction"] == "input"]
    outs = [p for p in plist if p["direction"] == "output"]
    if not outs:
        raise SeqEquivError(f"{module} has no output port to compare")
    if any(p["direction"] == "inout" for p in plist):
        raise SeqEquivError(f"{module} has an inout port; the miter compares inputs and "
                            "outputs only")

    def decl(name: str, width: int) -> str:
        w = f"[{width - 1}:0] " if width > 1 else ""
        return f"logic {w}{name}"

    ports = ",\n".join("    input " + decl(p["name"], p["width"]) for p in ins)
    wires = "\n".join("  " + decl(p["name"] + "__" + s, p["width"]) + ";"
                      for p in outs for s in ("new", "old"))
    conn = lambda s: ", ".join([*(f".{p['name']}({p['name']})" for p in ins),  # noqa: E731
                                *(f".{p['name']}({p['name']}__{s})" for p in outs)])
    gate = {} if every_cycle else payload_of(outs)
    asserts = "\n".join(
        "      " + (f"if ({gate[p['name']]}__new) " if p["name"] in gate else "")
        + f"a_equal_{p['name']} : assert ({p['name']}__new == {p['name']}__old);"
        for p in outs)
    live = f"{reset} && seen_q" if reset else "seen_q"
    seen = f"seen_q <= seen_q || !{reset};" if reset else "seen_q <= 1'b1;"
    return f"""// GENERATED by asp equiv --against: {module} now (u_new) against {module} at the
// revision compared ({PREFIX}{module}, u_old), outputs equal in every cycle out of reset
// (a stream's payload {"in every cycle" if every_cycle else "while its valid is high"}).
module {MITER_MODULE} (
{ports}
);
{wires}
  /* verilator lint_off PROCASSINIT */
  logic seen_q = 1'b0;  // a reset has passed: both copies' state is defined
  /* verilator lint_on PROCASSINIT */
  always_ff @(posedge {clock}) {seen}

  {module} u_new ({conn('new')});
  {PREFIX}{module} u_old ({conn('old')});

  always_comb begin
    if ({live}) begin
      c_live : cover (1'b1);
{asserts}
    end
  end
endmodule
"""


def run(root: str | Path | None = None, module: str | None = None, *, against: str,
        seq: bool = True, overrides: dict[str, Any] | None = None, props: bool = True,
        every_cycle: bool = False, init: str = "free",
        depth: int | None = None, timeout: int | None = None, engine: str | None = None,
        record: bool = True, echo: Callable[[str], None] | None = print) -> dict[str, Any]:
    say = echo or (lambda s: None)
    st = study_mod.load(root)
    root_p = st.root
    if st.flavor != "rtl":
        return {"ok": False, "error": "asp equiv runs on rtl-flavor studies"}
    if not module:
        return {"ok": False, "error": "name the module to check"}
    tool = prove.tools()
    if not tool["ok"]:
        return {"ok": True, "skipped": True, "error": f"missing {tool['missing']}"}
    ov = dict(overrides or {})
    point = params.point_name(ov)
    gen = root_p / params.HEADER["rtl"].parent if not ov else build_root(root_p) / point / "gen"
    values = params.mirror_check(root_p, "rtl", ov, gen)
    committed = root_p / params.HEADER["rtl"].parent
    incdirs = [gen.resolve(), *([committed.resolve()] if gen != committed else [])]
    work = build_root(root_p) / point / "equiv_seq" / module
    try:
        differ = same_headers(root_p, against)
        if differ:
            raise SeqEquivError(f"the generated headers differ between {against} and the "
                                f"working tree ({', '.join(differ)}): the two copies would "
                                "not be at one parameter point")
        from agentsparse.flow.regress import design_sources
        from agentsparse.harness import lib

        new = design_sources(root_p)
        if not any(p.stem == module for p in new):
            raise SeqEquivError(f"no hw/rtl/{module}.sv in the working tree")
        old, rename = old_sources(root_p, against, work / "old")
        if module not in rename:
            raise SeqEquivError(f"revision {against} defines no module {module}")
        incdirs = [*incdirs, *lib.include_dirs(new)]
        plist = port_list(new, module, incdirs, work)
        oplist = port_list(lib.with_library(old), PREFIX + module, incdirs, work)
    except SeqEquivError as exc:
        return {"ok": False, "error": str(exc)}
    budget_in = prove.study_budget(st.raw)
    clock = budget_in.get("clock", "clk")
    reset = budget_in.get("reset", "rst_n").lstrip("!")
    names = {p["name"] for p in plist}
    if [(p["name"], p["direction"], p["width"]) for p in plist] != \
            [(p["name"], p["direction"], p["width"]) for p in oplist]:
        return {"ok": False, "error": f"the ports of {module} differ between {against} and "
                f"now: {_ports(oplist)} vs {_ports(plist)}"}
    if reset not in names:
        reset = ""
    if not seq:
        say(f"── equiv {module}: now against {against} (combinational: SAT on the miter)")
    else:
        say(f"── equiv --seq {module}: now against {against}, outputs equal every cycle "
            "after reset")
    src = work / f"{MITER_MODULE}.sv"
    src.write_text(miter(module, plist, clock, reset, every_cycle))
    design = [*new, *[o for o in lib.with_library(old) if o not in new], src]
    pfile = work / f"{MITER_MODULE}{prove.SUFFIX}"
    body = ""
    fv = root_p / prove.STUDY_FV / f"{module}{prove.SUFFIX}"
    if props and fv.is_file():
        body = fv.read_text()  # its bind line targets the current module (u_new)
    pfile.write_text(f"// GENERATED by asp equiv: the miter's properties\n{body}")
    pf = prove.parse(pfile)
    if body:  # the file's assertions are meant at the points its '// prove:' lines name
        off = props_point_problem(fv.name, pf.points, values, bool(ov), tuple(ov))
        if off:
            return {"ok": False, "error": off}
    pf.points = [{}]
    pf.point_budgets = [{}]
    budget = prove.Budget(timeout=300).over(
        {k: v for k, v in budget_in.items() if k in prove.BUDGET_KEYS}).over(
        prove.check_budget({"depth": depth, "timeout": timeout, "engine": engine,
                            "clock": clock, **({"reset": reset} if reset else {})},
                           "asp equiv"))
    if not seq:
        budget = budget.over({"depth": max(1, min(budget.depth, 4))})
    if init not in ("free", "zero"):
        return {"ok": False, "error": f"--init {init!r}: free or zero"}
    pr = prove.prove_one(MITER_MODULE, pf, design, incdirs, {}, work / "proof", tool=tool,
                         budget=budget,
                         script_extra=["memory_map", "setundef -zero -init"]
                         if init == "zero" else ())
    verdict = {"proven": "EQUAL", "counterexample": "DIFFER", "unknown": "UNKNOWN",
               prove.VACUITY_UNCHECKED: "VACUITY_UNCHECKED", "error": "ERROR"}[pr.status]
    detail = pr.detail.replace(MITER_MODULE, "the miter")
    if init == "zero":
        detail += ("; every register started at 0 in both copies (--init zero): equal from "
                   "that start, not from any power-up state")
    elif pr.status == "counterexample":
        detail += ("; registers without a reset start free and independent in the two "
                   "copies, so an output read from one differs: if that is the cause "
                   "(asp trace shows it), --init zero compares from an all-zero start")
    say(f"EQUIV {verdict}: {module} now vs {against} ({pr.seconds} s; {detail})")
    rec = Recorder(root_p, values, enabled=record and pr.status != "error")
    if pr.status != "error":
        rec.add(link="function", tier="formal", ok=pr.status not in ("counterexample", "unknown"),
                unit=module,
                metrics={**{k: (int(pr.status == k), "count") for k in prove.VERDICTS},
                         "depth": (pr.bmc_depth, "cycles"), "timeout_s": (pr.timeout, "s"),
                         **({"depth_reached": (pr.depth_reached, "cycles")}
                            if pr.depth_reached is not None else {}),
                         "seconds": (pr.seconds, "s")},
                tools={**prove.versions(tool), "engine": pr.engine, "init": init,
                       "equivalence": f"{'sequential' if seq else 'combinational'} against "
                       f"{_git(root_p, 'rev-parse', '--short', against).strip()}"},
                artifacts=[src, *([pr.trace] if pr.trace else [])],
                note=f"{verdict.lower()}: {module} against {against}; {detail}"[:600])
    return {"ok": pr.status == "proven", "unknown": pr.status in prove.NO_VERDICT,
            "verdict": verdict.lower(), "module": module, "against": against,
            "proof": pr.__dict__, "records": [r["id"] for r in rec.written],
            "props": bool(body)}


def _same(value: Any, text: str) -> bool:
    if str(value) == text:
        return True
    try:
        return int(text, 0) == value
    except (TypeError, ValueError):
        return False


def props_point_problem(name: str, points: list[dict[str, str]], values: dict[str, Any],
                        overridden: bool, moved: tuple[str, ...] = ()) -> str | None:
    """Why the module's property file cannot be read at this comparison's point, or None.
    A file whose ``// prove:`` lines name points is meant at those points only (``asp
    prove`` runs it there); read at another one it can be wrong or unreadable (once: one
    assertion label in a loop over G_MAX, written for G_MAX=1, stopped the yosys-slang
    front end at the study's G_MAX=4: "Assert `count_id(cell->name) == 0' failed"). A
    point matches when every name it sets is a study parameter at that value here; an
    empty ``// prove:`` line (the defaults) matches a run without ``--set`` only (a review found:
    under ``--set`` such a file is refused too). A file with no ``// prove:`` line names no
    point and is read at any point, as before. ``moved``: the names ``--set`` gives."""
    if not points or any(not p and not overridden for p in points):
        return None
    if any(p and all(k in values and _same(values[k], v) for k, v in p.items())
           for p in points):
        return None
    named = [p for p in points if p]
    if not named:  # only the defaults' point (an empty '// prove:' line), this run off it
        here = " ".join(f"{k}={values[k]}" for k in sorted(values) if k in moved)
        return (f"{name} is written for the defaults (its only '// prove:' line is empty) "
                f"and this comparison runs at {here or 'another point'} (--set): its "
                "assumptions and assertions are meant at the defaults only (read elsewhere "
                "they can be wrong, or stop the front end). Compare at the defaults (no "
                "--set), or leave the property file out (--no-props)")
    pts = " or ".join(" ".join(f"{k}={v}" for k, v in p.items()) for p in named)
    keys = list(dict.fromkeys(k for p in named for k in p))
    here = " ".join(f"{k}={values[k]}" for k in keys if k in values)
    study_pts = [p for p in named if all(k in values for k in p)]
    sets = " ".join(f"--set {k}={v}" for k, v in study_pts[0].items()) if study_pts else ""
    how = (f"Compare at a point it names ({sets}), or leave the property file out "
           "(--no-props)" if sets else "Leave the property file out (--no-props): the "
           "point it names sets module parameters asp equiv does not set")
    return (f"{name} is written for {pts} (its '// prove:' lines) and this comparison runs "
            f"at {here or 'another point'}: its assumptions and assertions are meant at "
            f"those points only (read elsewhere they can be wrong, or stop the front end). "
            + how)


def _ports(pl: list[dict[str, Any]]) -> str:
    return ", ".join(f"{p['direction'][:3]} {p['name']}[{p['width']}]" for p in pl)
