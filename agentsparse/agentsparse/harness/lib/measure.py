"""Cost of one library module at one parameter point, for its data sheet.

The design measured is the module's fixture (a vendored cell: ``tb/third_party/rtl/
tbw_<cell>.sv``, flat ports, no logic of its own beyond wiring) or the module itself (our
own ``rtl/<module>.sv``), copied with the point's parameter values as defaults under a
point-specific name, so every tool sees the same top without a generics interface:

- ``yosys``: ``synth_xilinx -family xcup`` estimate (``hwtools.synth.yosys_xilinx``;
  read through slang when the design holds a vendored cell);
- ``vivado``: out-of-context synthesis on the site part at ``clk_mhz``, with
  ``find_fmax`` when asked (``hwtools.vivado``; host vendor slots apply).
  ``fmax_est_mhz`` is 1 / (period - WNS) from post-synthesis register-to-register timing
  of the fixture with unconstrained ports: a ranking aid, not a device clock limit and
  not a routed result;
- ``vivado_impl``: the same out-of-context run continued through place and route
  (``--impl``; the ``vivado_ooc.tcl`` flow ``asp synth --impl`` runs): routed LUT, FF,
  DSP and WNS, ``route_ok``, and the synthesis numbers of the same run beside them
  (``synth``). Still out of context: no shell around it, no congestion from a kernel;
- ``asap7``: the pre-layout ASAP7 step (``hwtools.synth.asap7_sta``).

``python -m agentsparse.harness.lib.measure <module> [--set P=V ...] [--steps ...]
[--write]`` prints the result; ``--write`` stores it in ``catalogue/<module>.json`` under
``measured``: one entry per effective point (every parameter, defaults filled in), tool
and wrapping, replacing an older entry of the same three. Each entry carries ``design``,
the digest of the sources it measured with the effective parameters and the tool's
version and the digest of the code that measured it (:func:`identity`);
``tests/test_lib_catalogue.py`` fails on an entry whose sources have changed since unless
it says ``stale`` and why, and on one measured by older wrapper code unless it says
``method_changed`` (:func:`design_reason`, :func:`method_reason`).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from agentsparse.harness import lib

FIXTURES = lib.TB_DIR / "third_party" / "rtl"
_PARAM = (r"(\bparameter\s+(?:int\s+unsigned\s+|int\s+|integer\s+|bit\s+|string\s+|"
          r"logic\s*(?:\[[^\]]*\]\s*)?)?{name}\s*=\s*)(\"[^\"\n]*\"|[^,;\n)/]*[^,;\n)/\s])")


def design_of(module: str) -> tuple[Path, list[Path]]:
    """The file measured for ``module`` and the include directories it needs."""
    fixture = FIXTURES / f"tbw_{module}.sv"
    if fixture.is_file():
        return fixture, [FIXTURES]
    own = lib.RTL_DIR / f"{module}.sv"
    if own.is_file():
        return own, []
    raise FileNotFoundError(f"no fixture tb/third_party/rtl/tbw_{module}.sv and no "
                            f"rtl/{module}.sv")


# ── what an entry measured: its design identity ───────────────────────────────────────
#
# Every ``measured`` entry (and the ``mutation`` record) carries ``design``: the digest of
# the sources it measured, the effective parameter values and the tool with its version.
# tests/test_lib_catalogue.py recomputes the digest from the files as they are now: an
# entry whose design has changed must be re-measured (``--write`` replaces it) or carry
# ``stale`` with the reason, never be kept silently beside current ones.

LIB_ROOT = lib.RTL_DIR.parent
PKG_ROOT = Path(__file__).resolve().parents[2]  # the agentsparse package


def _rel(path: Path) -> str:
    """A design file's name in a digest: relative to the library, or ``agentsparse/...``
    for a package file outside it (the bench helpers, the checkers)."""
    path = Path(path).resolve()
    if path.is_relative_to(LIB_ROOT.resolve()):
        return path.relative_to(LIB_ROOT.resolve()).as_posix()
    return "agentsparse/" + path.relative_to(PKG_ROOT).as_posix()


def repo_path(rel: str) -> str:
    """The repository path of a digest name (for reading it at an earlier commit)."""
    return rel if rel.startswith("agentsparse/") else f"agentsparse/harness/lib/{rel}"


# A ROM point whose contents are the seeded draw of the benches (tests/test_lib_own.py
# rom_contents, tb/asp_rom/test_asp_rom.py contents): the sheet names the draw, measure
# builds the INIT literal from it, and the digest holds the contents themselves.
SEEDED = re.compile(r"^random, seed (\d+) \(tests/test_lib_own\.py rom_contents\)$")


def seeded_contents(aw: int, dw: int, seed: int) -> list[int]:
    """The words of the benches' seeded ROM (tests/test_lib_catalogue.py checks that this
    is the draw the tests make)."""
    import random

    r = random.Random(int(seed))
    return [r.getrandbits(int(dw)) for _ in range(1 << int(aw))]


def _seeded(module: str, params: dict[str, Any]) -> dict[str, str]:
    """{parameter: INIT literal} for every parameter of ``params`` naming the seeded draw."""
    from agentsparse.harness.lib.model.asp_rom import init_literal

    out = {}
    for k, v in params.items():
        m = SEEDED.match(str(v))
        if m:
            aw, dw = int(params["AW"]), int(params["DW"])
            out[k] = init_literal(seeded_contents(aw, dw, int(m.group(1))), aw, dw)
    return out


def resolve_point(module: str, params: dict[str, Any]) -> dict[str, Any]:
    """``params`` as the tools take them: a seeded ROM draw replaced by its literal."""
    return {**params, **_seeded(module, params)}
_INCLUDE = re.compile(r'^[ \t]*`include[ \t]+"([^"]+)"', re.M)
_SV = (".sv", ".svh", ".v", ".vh")


def _includes(path: Path, dirs: list[Path]) -> list[Path]:
    """Files ``path`` includes, directly or through another included file."""
    out: list[Path] = []
    todo = _INCLUDE.findall(path.read_text(errors="replace"))
    while todo:
        inc = todo.pop()
        for d in dirs:
            hit = d / inc
            if hit.is_file():
                if hit not in out:
                    out.append(hit)
                    todo += _INCLUDE.findall(hit.read_text(errors="replace"))
                break
    return out


def design_files(module: str, params: dict[str, Any] | None = None, *,
                 bench: bool = False) -> list[Path]:
    """The files a measurement of ``module`` at ``params`` reads: the measured file (the
    fixture or our RTL), every library file it instantiates or imports, the headers they
    include and the library files a parameter names (``lib:<path>``, a ROM). ``bench``:
    also the module's cocotb bench and golden model (what a mutation record ran)."""
    src, incs = design_of(module)
    files = [src, *lib.used_by([src])]
    dirs = [*incs, src.parent, *lib.VENDOR_INCLUDE_DIRS]
    for f in list(files):
        files += [i for i in _includes(f, dirs) if i not in files]
    for value in (params or {}).values():
        if isinstance(value, str) and value.startswith(lib.LIB_REF):
            files.append(LIB_ROOT / value[len(lib.LIB_REF):])
    if bench:
        from agentsparse.verify import prove

        files += sorted((lib.TB_DIR / module).glob("*.py"))
        model = LIB_ROOT / "model" / f"{module}.py"
        if model.is_file():
            files.append(model)
        # what else a mutation run executes: the property files bound live with their
        # checkers, the bench helpers (flow/tb.py and its protocol monitor), and the
        # mutant engine and runner (which mutants, how a run is judged)
        files += prove.sim_sources(lib.with_library([src]))
        files += [PKG_ROOT / "flow" / "tb.py", LIB_ROOT / "protocol.py",
                  LIB_ROOT / "monitor.py", PKG_ROOT / "verify" / "mutate.py",
                  LIB_ROOT / "mutate_lib.py", LIB_ROOT / "cocotb_run.py"]
    return sorted({Path(f).resolve() for f in files}, key=_rel)


def _design_text(data: bytes, suffix: str) -> bytes:
    """An HDL file as the tools read it: comments removed and white space collapsed, so a
    comment or layout change (a header rewrite) leaves the digest of a design alone. A
    comment that is a tool directive (``// synthesis translate_off``, ``// pragma ...``;
    the dossier's rule, ``dossier.staleness._DIRECTIVE``) is kept, its words normalised:
    the tools read it, and it changes what they build."""
    from agentsparse.dossier.staleness import _DIRECTIVE

    if suffix not in _SV:
        return data

    def keep(m: re.Match[str]) -> str:
        c = m.group(0)
        if _DIRECTIVE.search(c):
            return " //" + " ".join(c.strip("/*").replace("\\", " ").split()) + " "
        return " "

    text = lib._COMMENT.sub(keep, data.decode(errors="replace"))
    return " ".join(text.split()).encode()


def digest(files: dict[str, bytes], *, text_only: bool = True) -> str:
    """SHA-256 over ``{relative path: content}``; ``text_only``: HDL compared as
    :func:`_design_text` (cost entries), else byte for byte (a mutation record, whose
    survivors name line numbers)."""
    h = hashlib.sha256()
    for rel in sorted(files):
        data = files[rel]
        if text_only:
            data = _design_text(data, Path(rel).suffix)
        h.update(f"{rel}\0{hashlib.sha256(data).hexdigest()}\n".encode())
    return h.hexdigest()


def sources_digest(module: str, params: dict[str, Any] | None = None, *,
                   bench: bool = False) -> str:
    """The digest of :func:`design_files` as they are on disk now (byte for byte when
    ``bench``, the mutation record's identity; else as the tools read them)."""
    files = {_rel(p): p.read_bytes() for p in design_files(module, params, bench=bench)}
    return digest({**files, **virtual_files(module, params)}, text_only=not bench)


def virtual_files(module: str, params: dict[str, Any]) -> dict[str, bytes]:
    """Design inputs that are not files: the contents of a seeded ROM draw."""
    return {f"param {k} ({params[k]})": lit.encode()
            for k, lit in _seeded(module, params).items()}


# ── how an entry was measured: the code that turns tool output into its numbers ──────
#
# Per tool, the wrapper functions that run the tool and parse its reports, with every
# function and constant of the same module they use (found by reading the code), the
# Tcl the Vivado run executes, and measure's own point copy and register wrapper. Their
# digest is ``design.method_sha256``; an entry whose method digest differs from the code
# now is stale like one whose sources differ (2545936 changed the yosys accounting and
# every yosys entry stayed "current"). Docstrings, comments and layout do not count, nor
# does the Python version (:func:`_stable_dump`). The closure stays inside each listed
# module; what it does not follow is said in docs/library.md (the launch layer, the site
# configuration, lib.param_value, a name reached by getattr, Tcl a listed Tcl sources,
# and the few lines of :func:`measure` that copy the keys into the entry).

METHOD: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "yosys": (("agentsparse/hwtools/synth.py", ("yosys_xilinx",)),),
    # the pre-layout step, and the corner and library setup it takes from asic/platform.py
    # (corner, area-corrected liberties, flop liberty, the platform's don't-use list)
    "asap7": (("agentsparse/hwtools/synth.py", ("asap7_sta", "asap7_dont_use",
                                                "ASAP7_DONT_USE", "mark_dont_use")),
              ("agentsparse/asic/platform.py", ("corner_libraries", "DEFAULT_CORNER",
                                                "CORNERS"))),
    "vivado": (("agentsparse/hwtools/vivado.py", ("ooc", "find_fmax")),
               ("agentsparse/hwtools/tcl/vivado_ooc.tcl", ()),
               ("agentsparse/harness/lib/measure.py", ("_vivado_numbers",))),
    "vivado_impl": (("agentsparse/hwtools/vivado.py", ("ooc",)),
                    ("agentsparse/hwtools/tcl/vivado_ooc.tcl", ()),
                    ("agentsparse/harness/lib/measure.py", ("_vivado_numbers",))),
}
METHOD_ALL = ("agentsparse/harness/lib/measure.py", ("point_copy",))
METHOD_WRAPPED = ("agentsparse/harness/lib/measure.py", ("register_wrapper",))


def _stable_dump(node: Any) -> str:
    """An AST as text, the same on every Python version: fields that are None or empty
    are left out (3.12 prints ``type_params=[]``, 3.13 drops empty fields, 3.11 has no
    ``type_params``; ``ast.dump`` differs on each), positions are never printed."""
    import ast

    if isinstance(node, ast.AST):
        fields = [f"{k}={_stable_dump(v)}" for k, v in ast.iter_fields(node)
                  if v is not None and v != []]
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return "[" + ", ".join(_stable_dump(v) for v in node) + "]"
    return repr(node)


def _closure(text: str, names: tuple[str, ...]) -> str:
    """The module-level functions and constants of Python ``text`` that ``names`` use,
    directly or through each other, as an AST dump without docstrings."""
    import ast

    from agentsparse.dossier.staleness import _strip_docstrings

    tree = ast.parse(text)
    defs: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            defs[node.name] = node
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = node
    seen: list[str] = []
    todo = list(names)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.append(name)
        if name not in defs:
            continue
        node = defs[name]
        local = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                 and isinstance(n.ctx, ast.Store)} | {a.arg for a in ast.walk(node)
                                                       if isinstance(a, ast.arg)}
        if isinstance(node, ast.Assign | ast.AnnAssign):
            local = set()  # a constant's own target is not a local of it
        todo += [n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                 and isinstance(n.ctx, ast.Load) and n.id in defs and n.id not in local]
    parts = []
    for name in sorted(seen):
        node = defs.get(name)
        if node is None:
            parts.append(f"missing {name}")
            continue
        mod = ast.Module(body=[node], type_ignores=[])
        _strip_docstrings(mod)
        parts.append(_stable_dump(mod))
    return "\n".join(parts)


def _read_now(rel: str) -> str | None:
    path = PKG_ROOT.parent / rel
    return path.read_text() if path.is_file() else None


def method_digest(tool: str, *, wrapped: bool = False, read: Any = None) -> str | None:
    """The digest of the code that measured a ``tool`` entry (None for a tool without a
    known method); ``read(repo_path)`` gives a file's text (default: as it is now; an
    earlier commit's for a backfill), None when the file is absent."""
    if tool not in METHOD:
        return None
    read = read or _read_now
    parts = [*METHOD[tool], METHOD_ALL, *([METHOD_WRAPPED] if wrapped else [])]
    h = hashlib.sha256()
    for rel, names in parts:
        text = read(rel)
        if text is None:
            body = "absent"
        elif rel.endswith(".py"):
            body = _closure(text, names)
        else:
            body = text
        h.update(f"{rel}\0{','.join(names)}\0{hashlib.sha256(body.encode()).hexdigest()}\n"
                 .encode())
    return h.hexdigest()


_SIZED = re.compile(r"^(?:\d+)?'(s?)([hdbo])([0-9a-fA-F_xzXZ]+)$")


def _literal(value: Any) -> Any:
    """A parameter value in one form: decimal and sized literals (``1'b1``, ``'hE00``)
    as integers, ``'0`` as 0; anything else (a string, a ``lib:`` file) as written."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if re.fullmatch(r"-?\d+", text.replace("_", "")):
        return int(text.replace("_", ""))
    if text == "'0":
        return 0
    m = _SIZED.match(text)
    if m and not re.search(r"[xzXZ]", m.group(3)):
        return int(m.group(3).replace("_", ""), {"h": 16, "d": 10, "b": 2, "o": 8}[m.group(2)])
    return text


def effective_params(module: str, params: dict[str, Any], *,
                     bench: bool = False) -> dict[str, Any]:
    """Every non-local parameter of the measured file at ``params``: the given value or
    the default (a default computed from other parameters evaluated where it can be), in
    one form (:func:`_literal`), so ``{DSP: 1}`` and ``{DSP: 1, PIPE: 0}`` are one point
    when ``PIPE`` defaults to 0. ``bench``: ``params`` may also hold bench-only values (a
    mutation record's ``SEED``), kept as given."""
    import math

    from agentsparse.harness.lib import catalogue

    src, _ = design_of(module)
    decl = catalogue.extract(src.stem, src)["parameters"]
    unknown = set(params) - {p["name"] for p in decl if not p.get("local")}
    if unknown and not bench:
        raise ValueError(f"{module}: no parameter {', '.join(sorted(unknown))}")
    env: dict[str, Any] = {"clog2": lambda x: max(0, math.ceil(math.log2(x))) if x > 0 else 0}
    out: dict[str, Any] = {}
    for p in decl:
        if p.get("local"):
            continue
        value = _literal(params[p["name"]]) if p["name"] in params else _literal(p["default"])
        if isinstance(value, str) and not value.startswith(('"', lib.LIB_REF)):
            with contextlib.suppress(Exception):  # an expression of earlier parameters
                value = int(eval(re.sub(r"\$clog2", "clog2", value),  # noqa: S307
                                 {"__builtins__": {}}, env))
        if isinstance(value, int):
            env[p["name"]] = value
        out[p["name"]] = value
    return {**out, **{k: _literal(params[k]) for k in sorted(unknown)}}


def entry_key(module: str, entry: dict[str, Any]) -> tuple[str, str, bool]:
    """What one ``measured`` entry stands for: the effective point, the tool and whether
    the design was measured between registers. ``--write`` keeps one entry per key."""
    return (json.dumps(effective_params(module, entry["point"]), sort_keys=True),
            entry["tool"], bool(entry.get("wrapped")))


def identity(module: str, params: dict[str, Any], tool: str | None = None,
             version: str | None = None, *, bench: bool = False,
             wrapped: bool = False) -> dict[str, Any]:
    """The ``design`` field of an entry measured now."""
    files = design_files(module, params, bench=bench)
    out: dict[str, Any] = {
        "sources_sha256": sources_digest(module, params, bench=bench),
        "digest_of": ("the files byte for byte (survivors name lines)" if bench else
                      DIGEST_OF),
        "files": [_rel(p) for p in files] + sorted(virtual_files(module, params)),
        "params": effective_params(module, params, bench=bench)}
    if tool:
        out["tool"] = tool
        out["tool_version"] = version
        out["method_sha256"] = method_digest(tool, wrapped=wrapped)
    return out


DIGEST_OF = ("the files with comments and white space removed, tool directive comments "
             "kept")


def design_reason(module: str, entry: dict[str, Any], *, bench: bool = False) -> str | None:
    """Why ``entry`` (a ``measured`` entry, or the ``mutation`` record with ``bench``)
    describes other hardware than the sources as they are (the design kind of staleness:
    its number is about another design), or None while the sources are the ones it
    measured."""
    design = entry.get("design") or {}
    if not design.get("sources_sha256"):
        return "no design digest: what it measured is unknown"
    try:
        now = sources_digest(module, entry["point"], bench=bench)
    except (OSError, ValueError) as exc:
        return f"its design cannot be rebuilt now ({exc})"
    if now != design["sources_sha256"]:
        return "the sources it measured have changed since"
    return None


def method_reason(module: str, entry: dict[str, Any]) -> str | None:
    """Why the code that measured ``entry`` (a ``measured`` entry) is not today's (the
    method kind: the same sources, measured by older wrapper code; the number is most
    likely still right, as the dossier treats a record whose checker changed), or None."""
    design = entry.get("design") or {}
    if entry.get("tool") not in METHOD:
        return None
    if not design.get("method_sha256"):
        return "no method digest: the code that measured it is unknown"
    if design["method_sha256"] != method_digest(entry["tool"],
                                                wrapped=bool(entry.get("wrapped"))):
        return "the code that measured it (the tool wrapper) has changed since"
    return None


def stale_reason(module: str, entry: dict[str, Any], *, bench: bool = False) -> str | None:
    """The design kind first, then the method kind (None: current on both)."""
    return design_reason(module, entry, bench=bench) or (
        None if bench else method_reason(module, entry))


def remeasure_command(module: str, entry: dict[str, Any]) -> str:
    """The command that measures ``entry`` again and replaces it in the sheet."""
    import shlex

    sets = " ".join(f"--set {shlex.quote(f'{k}={v}')}" for k, v in entry["point"].items())
    clk = (f" --clk-mhz {entry['clk_mhz']:g}" if entry.get("clk_mhz") and
           entry["tool"] != "yosys" else "")
    fmax = " --fmax" if entry.get("bracket_mhz") or entry.get("fmax_mhz") else ""
    return (f"python -m agentsparse.harness.lib.measure {module} {sets} --steps "
            f"{entry['tool']}{clk}{fmax}{' --wrap' if entry.get('wrapped') else ''} "
            "--write").replace("  ", " ")


def point_copy(src: Path, params: dict[str, Any], workdir: Path) -> tuple[Path, str]:
    """``src`` with ``params`` as its parameter defaults, renamed to a point-specific
    module, written to ``workdir``; returns (file, module name)."""
    text = src.read_text()
    name = src.stem
    for key, value in params.items():
        pat = re.compile(_PARAM.format(name=re.escape(key)))
        if not pat.search(text):
            raise ValueError(f"{src.name}: no parameter {key}")
        resolved = lib.param_value(value)
        text = pat.sub(lambda m, v=resolved: m.group(1) + str(v), text, count=1)
    tag = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:6]
    top = f"{name}__{tag}"
    text = re.sub(rf"\bmodule\s+{re.escape(name)}\b", f"module {top}", text, count=1)
    text = re.sub(rf"\bendmodule\s*:\s*{re.escape(name)}\b", f"endmodule : {top}", text)
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"{top}.sv"
    out.write_text(text)
    return out, top


def _width(typ: str, values: dict[str, Any]) -> int | None:
    """Bits of a port type such as ``logic [AW-1:0]`` at ``values`` (None when the
    expression cannot be evaluated)."""
    import math

    m = re.search(r"\[(.+):(.+)\]", typ)
    if not m:
        return 1
    env = {"clog2": lambda x: max(0, math.ceil(math.log2(x))) if x > 0 else 0, **values}
    try:
        hi, lo = (int(eval(re.sub(r"\$clog2", "clog2", e), {"__builtins__": {}}, env))  # noqa: S307
                  for e in (m.group(1), m.group(2)))
    except Exception:  # noqa: BLE001 (a sheet's own type strings; unknown means None)
        return None
    return abs(hi - lo) + 1


def register_wrapper(module: str, top_file: Path, top: str, params: dict[str, Any]
                     ) -> tuple[Path, str, int | None]:
    """A wrapper ``<top>__regs`` registering every input but ``clk`` and every output of
    the point copy ``top``, so a design with no register-to-register path of its own (a
    bare RAM or ROM read port) has one to time: input flop -> module -> output flop.
    Returns (file, wrapper module, flop bits the wrapper adds, None when unknown)."""
    from agentsparse.harness.lib import catalogue

    sheet = catalogue.load(module)
    values: dict[str, Any] = {}
    decls = []
    for p in sheet["parameters"]:
        v = lib.param_value(params.get(p["name"], p["default"]))
        decls.append(f"    parameter {p['type']} {p['name']} = {v}")
        with contextlib.suppress(Exception):  # a value it cannot evaluate stays unknown
            values[p["name"]] = int(eval(re.sub(r"\$clog2", "clog2", str(v)),  # noqa: S307
                                         {"__builtins__": {}},
                                         {"clog2": lambda x: max(0, (x - 1).bit_length()),
                                          **values}))
    ports, body, conns, bits = ["    input logic clk"], [], [".clk(clk)"], 0
    for p in sheet["ports"]:
        if p["name"] == "clk":
            continue
        typ, name = p["type"], p["name"]
        w = _width(typ, values)
        bits = None if bits is None or w is None else bits + w
        ports.append(f"    {p['dir']} {typ} {name}")
        body.append(f"  {typ} {name}_q;")
        if p["dir"] == "input":
            body.append(f"  always_ff @(posedge clk) {name}_q <= {name};")
            conns.append(f".{name}({name}_q)")
        else:
            body += [f"  {typ} {name}_w;", f"  always_ff @(posedge clk) {name}_q <= {name}_w;",
                     f"  assign {name} = {name}_q;"]
            conns.append(f".{name}({name}_w)")
    wtop = f"{top}__regs"
    text = (f"// GENERATED by agentsparse.harness.lib.measure: {top} between registers\n"
            f"module {wtop} #(\n" + ",\n".join(decls) + "\n) (\n" + ",\n".join(ports)
            + "\n);\n" + "\n".join(body) + f"\n  {top} u_dut ({', '.join(conns)});\n"
            "endmodule\n")
    out = top_file.with_name(f"{wtop}.sv")
    out.write_text(text)
    return out, wtop, bits


def measure(module: str, params: dict[str, Any], *, steps: tuple[str, ...] = ("yosys",),
            clk_mhz: float = 300.0, fmax: bool = False, wrap: bool = False,
            workdir: str | Path | None = None) -> dict[str, Any]:
    """``wrap``: measure the module between registers (:func:`register_wrapper`); the
    flop counts then include the wrapper's, given as ``wrapper_ff`` beside them."""
    from agentsparse.hwtools import synth, vivado

    workdir = Path(workdir or Path.cwd() / "build" / "lib_measure").resolve()
    src, incs = design_of(module)
    given, params = params, resolve_point(module, params)
    top_file, top = point_copy(src, params, workdir / module)
    wrapper_ff: int | None = None
    if wrap:
        wfile, top, wrapper_ff = register_wrapper(module, top_file, top, params)
        sources = lib.with_library([top_file, wfile])
    else:
        sources = lib.with_library([top_file])
    incdirs = [*incs, *lib.include_dirs(sources)]
    out: dict[str, Any] = {"module": module, "point": given, "top": top, "results": {}}
    if "yosys" in steps:
        y = synth.yosys_xilinx(sources, top, include_dirs=incdirs)
        out["results"]["yosys"] = ({"ok": True, **y["utilization"], "tools": y["tools"]}
                                   if y.get("ok") else {"ok": False,
                                                        "log_tail": y.get("log_tail")})
    if "vivado" in steps:
        wd = workdir / module / f"vivado_{top}"
        if fmax:
            r = vivado.find_fmax(sources, top, "clk", clk_mhz, include_dirs=incdirs,
                                 workdir=wd)
            best = r.get("best") or {}
            stage = best.get("synth") or {}
            out["results"]["vivado"] = {"ok": bool(r.get("ok")), "fmax_mhz": r.get("fmax_mhz"),
                                        "bracket_mhz": r.get("bracket_mhz"),
                                        **_vivado_numbers(stage),
                                        "part": best.get("part"),
                                        "vivado": best.get("vivado_version")}
        else:
            r = vivado.ooc(sources, top, "clk", clk_mhz, include_dirs=incdirs, workdir=wd)
            stage = r.get("synth") or {}
            nums = _vivado_numbers(stage)
            if nums.get("wns_ns") is not None:  # the clock this synthesis would meet
                nums["fmax_est_mhz"] = round(1000.0 / (1000.0 / clk_mhz - nums["wns_ns"]), 1)
            out["results"]["vivado"] = {"ok": bool(r.get("ok")), "clk_mhz": clk_mhz,
                                        "timing": r.get("timing"), **nums,
                                        "part": r.get("part"),
                                        "vivado": r.get("vivado_version"),
                                        "errors": r.get("errors")}
    if "vivado_impl" in steps:
        r = vivado.ooc(sources, top, "clk", clk_mhz, impl=True, include_dirs=incdirs,
                       workdir=workdir / module / f"vivado_impl_{top}")
        routed = r.get("impl") or {}
        nums = _vivado_numbers(routed)
        out["results"]["vivado_impl"] = {
            "ok": bool(r.get("ok")) and bool(routed.get("route_ok")), "clk_mhz": clk_mhz,
            "timing": r.get("timing"), **nums, "route_ok": routed.get("route_ok"),
            "synth": _vivado_numbers(r.get("synth") or {}), "part": r.get("part"),
            "vivado": r.get("vivado_version"), "errors": r.get("errors"),
            "stage": "out-of-context place and route (vivado_ooc.tcl, as asp synth --impl)"}
    if "asap7" in steps:
        a = synth.asap7_sta(sources, top, "clk", clk_mhz, include_dirs=incdirs,
                            workdir=workdir / module / f"asap7_{top}")
        out["results"]["asap7"] = ({k: a.get(k) for k in ("ok", "area_um2", "cells",
                                                           "worst_slack_ps", "tns_ps",
                                                           "async_flops", "recovery_ps",
                                                           "removal_ps", "corner", "pdk",
                                                           "clk_mhz", "tools") if k in a}
                                   if a.get("ok") else {"ok": False, "stage": a.get("stage"),
                                                        "error": a.get("error"),
                                                        "log_tail": a.get("log_tail")})
    if wrap:
        for res in out["results"].values():
            res["wrapped"] = WRAPPED.format(bits=wrapper_ff)
            res["wrapper_ff"] = wrapper_ff
    for tool, res in out["results"].items():
        res["design"] = identity(module, given, tool, tool_version(tool, res), wrapped=wrap)
    return out


# What a wrapped entry's flop count holds. The wrapper's flops are counted in ff only
# where the tool keeps them as flops: Vivado absorbs input and output registers into a
# block RAM or a DSP (asp_ram_sdp: ff 53 with an 85-bit wrapper), so ff minus wrapper_ff
# is not the cell's own flop count.
WRAPPED = ("between registers: every input but clk and every output through a flop "
           "(wrapper_ff {bits} bits; ff counts them where the tool keeps them as flops, "
           "not where it absorbs them into a block RAM or DSP register, so ff - wrapper_ff "
           "is not the cell's own flop count; timing is flop -> module -> flop)")


def tool_version(tool: str, res: dict[str, Any]) -> str | None:
    """The version string a result carries for its tool (None when it carries none)."""
    tools = res.get("tools") or {}
    if tool == "yosys":
        return tools.get("yosys")
    if tool in ("vivado", "vivado_impl"):
        return res.get("vivado")
    if tool == "asap7":
        return "; ".join(f"{k} {v}" for k, v in sorted(tools.items()) if v) or None
    return None


def _vivado_numbers(stage: dict[str, Any]) -> dict[str, Any]:
    util = stage.get("utilization") or {}
    keys = ("lut", "lut_as_logic", "lut_as_memory", "ff", "bram_tiles", "uram", "dsp",
            "carry8")
    crit = stage.get("critical_path") or {}
    if isinstance(crit, list):
        crit = crit[0] if crit else {}
    out = {**{k: util.get(k) for k in keys if k in util}, "wns_ns": stage.get("wns_ns")}
    if crit.get("logic_levels") is not None:
        out["logic_levels"] = crit["logic_levels"]
    return out


def write(result: dict[str, Any]) -> Path:
    """Store ``result`` in the module's data sheet (``catalogue/<module>.json``),
    replacing every entry of the same effective point, tool and wrapping
    (:func:`entry_key`: a point written with or without its defaults is one point)."""
    from agentsparse.harness.lib import catalogue

    module = result["module"]
    path = catalogue.CATALOGUE / f"{module}.json"
    sheet = json.loads(path.read_text())
    new = [{"point": result["point"], "tool": tool, **numbers}
           for tool, numbers in result["results"].items()]
    keys = {entry_key(module, e) for e in new}
    kept = [m for m in sheet.get("measured", []) if entry_key(module, m) not in keys]
    sheet["measured"] = kept + new
    path.write_text(json.dumps(sheet, indent=2) + "\n")
    return path


def unknown_params(module: str, params: dict[str, Any]) -> str | None:
    """Why ``params`` cannot be measured on ``module`` (names it does not declare, with
    the ones it does), or None. The design file is the one :func:`measure` copies."""
    from agentsparse.harness.lib import catalogue

    src, _ = design_of(module)
    decl = catalogue.extract(src.stem, src)["parameters"]
    valid = [p["name"] for p in decl if not p.get("local")]
    unknown = sorted(set(params) - set(valid))
    if not unknown:
        return None
    return (f"{module}: no parameter {', '.join(unknown)} (in {src.name}); its parameters: "
            f"{', '.join(valid) or 'none'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentsparse.harness.lib.measure",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("module")
    ap.add_argument("--set", action="append", default=[], metavar="P=V")
    ap.add_argument("--steps", default="yosys",
                    help="comma list of yosys, vivado, vivado_impl (place and route), asap7")
    ap.add_argument("--clk-mhz", type=float, default=300.0)
    ap.add_argument("--fmax", action="store_true", help="Vivado clock search")
    ap.add_argument("--wrap", action="store_true",
                    help="measure between registers (a bare RAM/ROM has no path to time)")
    ap.add_argument("--workdir")
    ap.add_argument("--write", action="store_true", help="store in the data sheet")
    args = ap.parse_args(argv)
    params: dict[str, Any] = {}
    for kv in args.set:
        if "=" not in kv:
            print(f"measure: --set expects NAME=VALUE, got {kv!r}")
            return 2
        k, _, v = kv.partition("=")
        params[k] = int(v) if re.fullmatch(r"-?\d+", v) else v
    try:
        bad = unknown_params(args.module, params)
    except FileNotFoundError as exc:
        print(f"measure: {exc}")
        return 2
    if bad:
        print(f"measure: {bad}")
        return 2
    res = measure(args.module, params, steps=tuple(args.steps.split(",")),
                  clk_mhz=args.clk_mhz, fmax=args.fmax, wrap=args.wrap,
                  workdir=args.workdir)
    print(json.dumps(res, indent=2))
    if args.write:
        print(f"written to {write(res)}")
    return 0 if all(r.get("ok") for r in res["results"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
