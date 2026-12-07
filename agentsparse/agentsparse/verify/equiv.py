"""``asp equiv``: a small combinational module against its golden function, on every input.

A golden model written by the same agent as the RTL can pass its own tests while being
wrong; a testbench drawing random vectors can miss the one input where RTL and model part.
For a combinational module whose inputs total at most ``--max-bits`` (default 20) bits,
neither excuse is available: every input combination is simulated (Verilator, a generated
testbench that sweeps a counter over the concatenated inputs) and compared with the golden
function, resolved from the module's ``Golden:`` header tag (through
``agentsparse.lint.headers``) or given with ``--golden model/<file>.py::<function>``.

Calling convention for the golden function: one NumPy ``int64`` array per input port, in
port order (by keyword when the function's parameter names are the port names), signed
ports as signed values; it returns one array per output port (a tuple when there are
several), compared modulo the port's width. When the vectorised call raises, the function
is called once per input combination with Python ints instead.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentsparse import study as study_mod
from agentsparse.flow import params
from agentsparse.flow.records import Recorder
from agentsparse.flow.records import recorder_kw as _as_kw
from agentsparse.flow.regress import design_sources
from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path
from agentsparse.study import build_root

MAX_BITS = 20
STATEFUL = ("$dff", "$adff", "$sdff", "$dffe", "$adffe", "$sdffe", "$sdffce", "$dlatch",
            "$adlatch", "$sr", "$dffsr", "$dffsre", "$aldff", "$aldffe", "$mem", "$mem_v2",
            "$memwr", "$memwr_v2", "$memrd", "$memrd_v2", "$_DLATCH")
TB = "asp_equiv_tb"


class EquivError(ValueError):
    """The module cannot be checked exhaustively (not combinational, too wide, no golden)."""


class ToolMissing(EquivError):
    """A tool the check needs is absent: the run is skipped, not failed."""


def ports(srcs: list[Path], module: str, incdirs: list[Path], workdir: Path) -> list[dict]:
    """``[{name, direction, width, signed}]`` from yosys, after checking the module holds
    no state."""
    yosys = tool_path("yosys")
    if yosys is None:
        raise ToolMissing("yosys not found (needed to read the port list and prove the module "
                         "combinational)")
    workdir.mkdir(parents=True, exist_ok=True)
    js = workdir / f"{module}.json"
    from agentsparse.hwtools.synth import yosys_reads

    reads = yosys_reads(srcs, module, incdirs)  # slang for a vendored cell
    script = (f"{reads}; hierarchy -top {module}; proc; flatten; opt_clean; "
              f"write_json {js}")
    proc = launch.yosys(["-q", "-p", script], exe=yosys, timeout=600)
    if proc.returncode != 0 or not js.is_file():
        raise EquivError(f"yosys could not elaborate {module}: "
                         + (proc.stderr or proc.stdout or proc.why())[-800:])
    mod = json.loads(js.read_text())["modules"][module]
    state = sorted({c["type"] for c in mod.get("cells", {}).values()
                    if any(c["type"].startswith(s) for s in STATEFUL)})
    if state:
        raise EquivError(f"{module} is not combinational (yosys finds {state}); asp equiv "
                         "checks combinational modules only")
    out = [{"name": n, "direction": p["direction"], "width": len(p["bits"]),
            "signed": bool(p.get("signed"))} for n, p in mod["ports"].items()]
    if reads.startswith("read_slang"):
        # Pitfall encoded here: yosys's JSON of a design read through read_slang carries
        # no `signed` on its ports (read_verilog's does), so a signed input would be fed
        # as unsigned (the template's abs_mag: "elements must fit the signed 16-bit
        # range"). The signedness is then taken from Verilator's tree of the module.
        signed = _signed_ports(srcs, module, incdirs)
        for p in out:
            p["signed"] = signed.get(p["name"], p["signed"])
    return out


def _signed_ports(srcs: list[Path], module: str, incdirs: list[Path]) -> dict[str, bool]:
    """port -> signed, from Verilator's width-resolved tree of ``module``."""
    from agentsparse.lint import tools as lint_tools
    from agentsparse.lint import vtree

    exe = lint_tools.find("verilator", "verilator")
    file = next((s for s in srcs if _declares(s, module)), None)
    if exe is None or file is None:
        raise EquivError(f"{module}: read through slang, whose netlist does not say which "
                         "ports are signed, and Verilator (which does) "
                         + ("is not found" if exe is None else "has no file declaring it"))
    t = vtree.run(file, incdirs, sorted({s.parent for s in srcs}), exe)
    if t.final is None:
        raise EquivError(f"{module}: Verilator could not read it for the port signedness "
                         f"({t.error})")
    idx = vtree.TreeIndex(t.final)
    top = next((m for m in vtree.kids(t.final, "modulesp") if m.get("level") == 1), None)
    out = {}
    for n in vtree.kids(top, "stmtsp"):
        if n.get("type") == "VAR" and n.get("varType") == "PORT":
            dt = idx.get(n.get("dtypep"))
            out[n.get("name", "")] = bool(dt and dt.get("signed"))
    return out


def _declares(path: Path, module: str) -> bool:
    text = Path(path).read_text(errors="replace")
    return re.search(rf"^\s*module\s+(?:automatic\s+|static\s+)?{re.escape(module)}\b",
                     text, re.M) is not None


def closure(srcs: list[Path], module: str) -> list[Path]:
    """The study files ``module`` needs (its own and those of the modules it instantiates,
    transitively), with the library modules they use: a module is read alone, so a file
    of the study elsewhere (one with a vendored cell, one needing the harness's headers)
    does not change how it is read or stop it elaborating."""
    from agentsparse.harness import lib

    own = [s for s in srcs if not lib.is_vendored(s)
           and not Path(s).resolve().is_relative_to(lib.RTL_DIR.resolve())]
    names = {}
    for s in own:
        for m in re.findall(r"^\s*module\s+(?:automatic\s+|static\s+)?(\w+)",
                            Path(s).read_text(errors="replace"), re.M):
            names.setdefault(m, s)
    if module not in names:
        if any(_declares(s, module) for s in srcs):
            return srcs  # a library module
        raise EquivError(f"no file of hw/rtl declares module {module}")
    todo, keep = [names[module]], []
    while todo:
        f = todo.pop()
        if f in keep:
            continue
        keep.append(f)
        text = Path(f).read_text(errors="replace")
        todo += [names[m] for m in names if m != module and names[m] not in keep
                 and lib._instantiates(text, m)]
    return lib.with_library(keep)


def resolve_golden(st: study_mod.Study, module: str, explicit: str | None) -> tuple[str, str]:
    ref = explicit
    if ref is None:
        try:
            from agentsparse import lint
        except ImportError as exc:
            raise EquivError("agentsparse.lint is absent: give --golden FILE::FUNCTION") from exc
        entry = lint.headers(st).get(module)
        if entry is None:
            raise EquivError(f"no module {module} among the study's sources")
        if entry.get("structural"):
            raise EquivError(f"{module} is structural (Golden: none); nothing to compare")
        g = entry.get("golden_ref")
        if not g:
            raise EquivError(f"{module}: no well-formed Golden: tag (found "
                             f"{entry.get('golden')!r}); give --golden FILE::FUNCTION")
        return g["file"], g["function"]
    file, _, func = ref.partition("::")
    if not file or not func:
        raise EquivError("--golden takes model/<file>.py::<function>")
    return file, func


def load_function(root: Path, file: str, func: str, values: dict[str, Any]) -> Callable:
    """Import the golden module with the point's parameters (``config.PARAMS``)."""
    import os

    model_dir = str(root / "model")
    old_env = os.environ.get(params.ENV)
    os.environ[params.ENV] = json.dumps(values)
    sys.path.insert(0, model_dir)
    saved = {k: sys.modules.pop(k) for k in ("config", Path(file).stem) if k in sys.modules}
    try:
        spec = importlib.util.spec_from_file_location(f"asp_golden_{Path(file).stem}",
                                                      root / file)
        if spec is None or spec.loader is None:
            raise EquivError(f"cannot import {file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(model_dir)
        for k in ("config",):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        if old_env is None:
            os.environ.pop(params.ENV, None)
        else:
            os.environ[params.ENV] = old_env
    fn = getattr(mod, func.split(".")[-1], None)
    if fn is None:
        raise EquivError(f"{file} has no function {func}")
    return fn


def write_tb(workdir: Path, module: str, plist: list[dict]) -> int:
    ins = [p for p in plist if p["direction"] == "input"]
    outs = [p for p in plist if p["direction"] == "output"]
    w = sum(p["width"] for p in ins)
    conns, off = [], 0
    for p in ins:  # first input port in the least significant bits
        conns.append(f"      .{p['name']}(v[{off + p['width'] - 1}:{off}])")
        off += p["width"]
    decl = [f"  wire [{p['width'] - 1}:0] {p['name']};" for p in outs]
    conns += [f"      .{p['name']}({p['name']})" for p in outs]
    cat = "{" + ", ".join(p["name"] for p in reversed(outs)) + "}"
    tb = f"""// GENERATED by asp equiv: every input of {module}, outputs to out.hex.
module {TB};
  logic [{max(w, 1) - 1}:0] v;
{chr(10).join(decl)}
  {module} dut (
{','.join(chr(10) + c for c in conns).lstrip(chr(10))}
  );
  integer fd;
  longint i;
  initial begin
    fd = $fopen("out.hex", "w");
    for (i = 0; i < (64'd1 << {w}); i = i + 1) begin
      v = i[{max(w, 1) - 1}:0];
      #1;
      $fwrite(fd, "%h\\n", {cat});
    end
    $fclose(fd);
    $finish;
  end
endmodule
"""
    (workdir / f"{TB}.sv").write_text(tb)
    return w


def simulate(workdir: Path, srcs: list[Path], incdirs: list[Path]) -> dict[str, Any]:
    verilator = tool_path("verilator")
    if verilator is None:
        return {"ok": False, "skipped": True, "error": "verilator not found"}
    obj = workdir / "obj_dir"
    build = ["--binary", "--timing", "-Wno-fatal", "-Wno-lint", "-Wno-style",
             "--timescale", "1ns/1ps", "--top-module", TB, "-Mdir", str(obj),
             *(f"+incdir+{d}" for d in incdirs), f"{TB}.sv", *map(str, srcs)]
    for name, run in (("verilator", lambda: launch.verilator(build, exe=verilator,
                                                             cwd=workdir, timeout=3600)),
                      (f"V{TB}", lambda: launch.program(obj / f"V{TB}", cwd=workdir,
                                                        timeout=3600))):
        proc = run()
        if proc.returncode != 0:
            return {"ok": False, "error": f"{name} failed",
                    "log_tail": proc.why() + "\n" + proc.tail(20)}
    return {"ok": True}


def golden_outputs(fn: Callable, plist: list[dict], n_bits: int) -> list[Any]:
    import numpy as np

    ins = [p for p in plist if p["direction"] == "input"]
    outs = [p for p in plist if p["direction"] == "output"]
    idx = np.arange(1 << n_bits, dtype=np.int64)
    args, off = [], 0
    for p in ins:
        a = (idx >> off) & ((1 << p["width"]) - 1)
        if p["signed"]:
            a = np.where(a >= (1 << (p["width"] - 1)), a - (1 << p["width"]), a)
        args.append(a)
        off += p["width"]
    names = [p["name"] for p in ins]
    try:
        sig = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        sig = []
    by_name = set(names) <= set(sig)

    def call(values: list[Any]) -> Any:
        return fn(**dict(zip(names, values, strict=True))) if by_name else fn(*values)

    try:
        res = call(args)
        res = res if isinstance(res, tuple) else (res,)
        cols = [np.broadcast_to(np.asarray(r, dtype=np.int64), idx.shape) for r in res]
    except Exception:  # noqa: BLE001 - fall back to scalar calls
        try:
            rows = [call([int(a[i]) for a in args]) for i in range(idx.size)]
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            raise EquivError(f"the golden function cannot be called with the module's input "
                             f"ports {names} (vectorised or per input): "
                             f"{type(exc).__name__}: {exc}") from exc
        rows = [r if isinstance(r, tuple) else (r,) for r in rows]
        cols = [np.asarray([int(r[j]) for r in rows], dtype=np.int64)
                for j in range(len(rows[0]))]
    if len(cols) != len(outs):
        raise EquivError(f"the golden function returns {len(cols)} value(s); the module has "
                         f"{len(outs)} output port(s) {[p['name'] for p in outs]}")
    return [c & ((1 << p["width"]) - 1) for c, p in zip(cols, outs, strict=True)]


def run(root: str | Path | None = None, module: str | None = None, *,
        golden: str | None = None, overrides: dict[str, Any] | None = None,
        max_bits: int = MAX_BITS, record: bool = True,
        echo: Callable[[str], None] | None = print, as_point: Any = None) -> dict[str, Any]:
    import numpy as np

    say = echo or (lambda s: None)
    st = study_mod.load(root)
    root_p = st.root
    if st.flavor != "rtl":
        return {"ok": False, "error": "asp equiv runs on rtl-flavor studies"}
    if not module:
        return {"ok": False, "error": "name the module to check"}
    overrides = dict(overrides or {})
    point = params.point_name(overrides)
    gen_dir = (root_p / params.HEADER["rtl"].parent if not overrides
               else build_root(root_p) / point / "gen")
    values = params.mirror_check(root_p, "rtl", overrides, gen_dir)
    work = build_root(root_p) / point / "equiv" / module
    # the module's own files and the library modules they use (hw/rtl/*.sv: design_sources)
    try:
        srcs = closure(design_sources(root_p), module)
    except EquivError as exc:
        return {"ok": False, "error": str(exc)}
    from agentsparse.harness import lib

    incdirs = [gen_dir.resolve(), (root_p / "hw" / "rtl").resolve(),
               *lib.include_dirs(srcs)]  # vendored cells' packages
    try:
        plist = ports(srcs, module, incdirs, work)
        n_bits = sum(p["width"] for p in plist if p["direction"] == "input")
        if n_bits > max_bits:
            raise EquivError(f"{module} has {n_bits} input bits, over the limit of {max_bits} "
                             f"({1 << n_bits} combinations); raise --max-bits or test it "
                             "with seeded cases instead")
        gfile, gfunc = resolve_golden(st, module, golden)
        fn = load_function(root_p, gfile, gfunc, values)
    except EquivError as exc:
        return {"ok": False, "skipped": isinstance(exc, ToolMissing), "error": str(exc)}
    say(f"── equiv {module}: all {1 << n_bits} combinations of {n_bits} input bits against "
        f"{gfile}::{gfunc}")
    write_tb(work, module, plist)
    sim = simulate(work, [s.resolve() for s in srcs], incdirs)
    if not sim["ok"]:
        return {"ok": False, "skipped": bool(sim.get("skipped")), "error": sim["error"],
                "log_tail": sim.get("log_tail", "")}
    outs = [p for p in plist if p["direction"] == "output"]
    lines = (work / "out.hex").read_text().split()
    if len(lines) != 1 << n_bits:
        return {"ok": False, "error": f"simulation wrote {len(lines)} of {1 << n_bits} rows"}
    if any(c in "xXzZ" for c in "".join(lines[:4096])):
        return {"ok": False, "error": "the RTL drives x/z on an output"}
    words = [int(x, 16) for x in lines]
    try:
        want = golden_outputs(fn, plist, n_bits)
    except EquivError as exc:
        return {"ok": False, "error": str(exc)}
    got, off = [], 0
    wide = sum(p["width"] for p in outs) > 62
    arr = np.array(words, dtype=object if wide else np.int64)
    for p in outs:  # last output port in the most significant bits ({o_n, ..., o_0})
        col = (arr >> off) & ((1 << p["width"]) - 1)
        got.append(col.astype(np.int64) if not wide else
                   np.array([int(x) for x in col], dtype=np.int64))
        off += p["width"]
    bad = np.zeros(1 << n_bits, dtype=bool)
    for g, w in zip(got, want, strict=True):
        bad |= g != w
    n_bad = int(bad.sum())
    examples = []
    for i in np.flatnonzero(bad)[:10]:
        examples.append({"input": hex(int(i)),
                         **{p["name"]: {"rtl": int(g[i]), "golden": int(w[i])}
                            for p, g, w in zip(outs, got, want, strict=True)}})
    ok = n_bad == 0
    rec = Recorder(root_p, values, enabled=record, **_as_kw(as_point))
    in_names = ", ".join(f"{p['name']}[{p['width']}]" for p in plist
                         if p["direction"] == "input")
    rec.add(link="function", tier="sim_rtl", ok=ok, unit=module,
            metrics={"bit_exact": ok, "vectors": 1 << n_bits,
                     "input_bits": (n_bits, "count"), "mismatches": (n_bad, "count")},
            tools={"verilator": _verilator_version()},
            artifacts=[work / f"{TB}.sv"],
            note=f"exhaustive: every combination of {in_names} against {gfile}::{gfunc}")
    if ok:
        say(f"EQUIV PASSED: {module} equals {gfunc} on all {1 << n_bits} inputs")
    else:
        say(f"EQUIV FAILED: {n_bad} of {1 << n_bits} inputs differ, first: {examples[:3]}")
    return {"ok": ok, "module": module, "golden": f"{gfile}::{gfunc}", "input_bits": n_bits,
            "vectors": 1 << n_bits, "mismatches": n_bad, "examples": examples,
            "records": [x["id"] for x in rec.written]}


def _verilator_version() -> str:
    from agentsparse.hwtools import sim as hw_sim

    return str(hw_sim.provenance().get("verilator") or "verilator")
