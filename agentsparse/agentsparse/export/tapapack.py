"""``asp export pack``: a TAPA kernel with our RTL in place of its custom-RTL tasks, checked.

``tapa compile`` writes the work directory of a graph; for each task whose RTL is ours
(an ``asp export rtl --wrap tapa`` directory) this step puts that RTL in its place, runs
``tapa pack`` and then checks the ``.xo`` it wrote, so a wrong or stale pack fails here and
not in a co-simulation or a link (``docs/export.md``, "A TAPA kernel with our RTL"). What
TAPA 0.1.20250815 does that this step works around (measured 2026-11-27):

- ``pack --custom-rtl`` copies into ``work/hdl`` for good: a second pack still carries
  the first one's files. Each pack therefore runs on a fresh copy of the work directory.
- It replaces files by name and runs its port check on ``.v`` files only. A task declared
  ``[[tapa::target("ignore")]]`` has a port template (``templates_info.json``); its shell
  goes in as ``<task>.v`` and replaces the template.
- In a graph with ``async_mmap`` tasks the ignore stub does not compile, and the task is an
  HLS placeholder (``<task>_placeholder.h``). Its generated ``<task>.v`` and ``<task>_*.v``
  are removed from the copy (after their ports are compared with ours) and the shell goes
  in as ``<task>.sv``: a ``.v`` of a task with no template stops TAPA's port check.
- One top-level scalar passed to two ports of one task declares one wire twice in the
  generated top (the co-simulation then fails to elaborate); ``graph.json`` shows it, and
  the pack is refused naming the ports.

Before the pack: a work directory whose ``hdl/`` already holds RTL that ``tapa compile``
does not write (SystemVerilog, or a file defining a module of the exports) is refused.
The check of the ``.xo``: its RTL in one flat ``src/``; every file of each export in it
byte for byte; every module defined once, each of the exports' in its own file; each
task's module once; no placeholder RTL left; no file that neither the compile nor the
exports gave; the shell's ports the template's (or the placeholder's). ``pack.json``
beside the ``.xo`` records the result with the sha256 of every file checked.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from .rtl import ExportError, ExportUsage

PORT = re.compile(r"^\s*(input|output)\s+(?:wire\s+|reg\s+)?(?:\[(\d+)\s*:\s*(\d+)\]\s*)?"
                  r"(\w+)\s*;", re.M)
MODULE = re.compile(r"^\s*module\s+(\w+)", re.M)
# a module definition, attributes before it allowed (``(* use_dsp = "yes" *) module m``)
# an attribute starts with a name (``(* use_dsp = "yes" *)``); ``@(*)`` is not one
_ATTR = r"\(\*\s*[A-Za-z_][^()]*?\*\)"
DEFINES = re.compile(rf"^[ \t]*(?:{_ATTR}\s*)*(?:macro)?module\s+(?:automatic\s+|static\s+)?"
                     r"(\w+)", re.M)
_NOISE = re.compile(rf"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|{_ATTR}", re.S)
_KEYWORD_TEXT = """
module macromodule endmodule function endfunction task endtask if else for while case casez
casex endcase always always_ff always_comb always_latch assign begin end initial final return
wait posedge negedge generate endgenerate genvar localparam parameter input output inout wire
reg logic integer real realtime typedef struct enum union package endpackage import export
interface endinterface modport class endclass property endproperty assert assume cover
sequence endsequence default disable fork join join_any join_none repeat forever do foreach
unique unique0 priority bind program endprogram checker endchecker clocking endclocking
primitive endprimitive table endtable specify endspecify config endconfig
int unsigned signed void string bit byte shortint longint time chandle const var automatic
static virtual extern pure local protected new null this super
and or not nand nor xor xnor buf bufif0 bufif1 notif0 notif1 pullup pulldown
"""
_KEYWORDS = frozenset(_KEYWORD_TEXT.split())


def instantiated(text: str) -> set[str]:
    """The module names ``text`` instantiates, by a textual scan: ``name [#(...)] inst
    [range] (``, outside comments, strings and attributes; a name after a backtick (a
    macro) or a colon (a block label) and SystemVerilog keywords and types are not
    names. It cannot see an instance whose module name comes from a macro, and it reads
    TAPA's and Vitis HLS's generated Verilog, which uses only that form."""
    t = _NOISE.sub(" ", text)
    out: set[str] = set()
    pos = 0
    head = re.compile(r"(?<![`\w$:.])([A-Za-z_]\w*)\s*(#\s*\()?")
    tail = re.compile(r"\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)?\(")
    while (m := head.search(t, pos)) is not None:
        name, j = m.group(1), m.end()
        if m.group(2):  # the parameters: skip their balanced parentheses
            depth = 1
            while j < len(t) and depth:
                depth += {"(": 1, ")": -1}.get(t[j], 0)
                j += 1
        before = t[:m.start()].rstrip()[-1:]
        n = tail.match(t, j)
        if (n and name not in _KEYWORDS and n.group(1) not in _KEYWORDS
                and before != ":"):
            out.add(name)
            pos = n.end()
        else:
            pos = m.end()
    return out


def undefined_modules(texts: dict[str, str], extern: set[str] | None = None) -> list[str]:
    """Modules instantiated in ``texts`` (name -> RTL text) and defined in none of them,
    less ``extern`` (vendor primitives and IP the tool supplies; named, not guessed)."""
    defined: set[str] = set()
    used: set[str] = set()
    for t in texts.values():
        clean = _NOISE.sub(" ", t)
        defined |= set(DEFINES.findall(clean))
        used |= instantiated(t)
    return sorted(used - defined - set(extern or ()))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ports_of(verilog: str) -> list[tuple[str, str, int]]:
    """(name, direction, width) of each port a non-ANSI Verilog module declares."""
    out = []
    for d, hi, lo, name in PORT.findall(verilog):
        out.append((name, d, int(hi) - int(lo) + 1 if hi else 1))
    return out


def template_ports(lines: list[str]) -> list[tuple[str, str, int]]:
    """The ports of a ``templates_info.json`` entry (its declaration lines)."""
    return ports_of("\n".join(lines))


def shared_scalars(graph: dict[str, Any]) -> list[str]:
    """TAPA's one-parent-scalar-to-two-ports defect in ``graph.json``: for each task
    instance, a parent argument wired to two of its scalar ports (the generated top then
    declares one wire twice)."""
    out = []
    for parent, info in graph.get("tasks", {}).items():
        for child, invokes in (info.get("tasks") or {}).items():
            for k, inv in enumerate(invokes):
                seen: dict[str, str] = {}
                for port, a in (inv.get("args") or {}).items():
                    if a.get("cat") != "scalar":
                        continue
                    arg = str(a.get("arg"))
                    if arg in seen:
                        out.append(f"{parent} passes its scalar {arg!r} to both {seen[arg]!r} "
                                   f"and {port!r} of {child} (invoke {k})")
                    else:
                        seen[arg] = port
    return out


def _export(d: Path) -> dict[str, Any]:
    try:
        m = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError) as exc:
        raise ExportUsage(f"{d}: not an export (manifest.json: {exc})") from None
    if not m.get("complete") or (m.get("wrap") or {}).get("kind") != "tapa":
        raise ExportUsage(f"{d}: not a finished asp export rtl --wrap tapa directory")
    if not m.get("inline"):
        raise ExportUsage(f"{d}: exported without --inline: tapa pack has no include path")
    if not (m.get("check") or {}).get("ok"):
        raise ExportUsage(f"{d}: its check did not pass (manifest check.ok)")
    if "macros" not in m or "guards" not in m:
        raise ExportUsage(f"{d}: exported without its macro table (before 2026-11-27): "
                          "export again, so its study's macros take unit-prefixed names and "
                          "the pack can check them against the other units'")
    return m


def macro_clashes(exports: list[tuple[Path, dict[str, Any]]]) -> list[str]:
    """Macros two exports define differently, and include guards two exports put around
    different text: one TAPA project reads every file as one compilation unit, so the
    second definition (or the skipped second header) would set the first unit's widths or
    leave the second unit's macros undefined (2026-11-27: a kernel with two studies'
    units lost the second unit's files from the .xo)."""
    out = []
    seen: dict[str, tuple[str, str]] = {}
    guards: dict[str, tuple[str, str]] = {}
    prefixes: dict[str, tuple[str, str]] = {}
    for d, m in exports:
        pfx = m.get("macro_prefix")
        if pfx:  # one study's units share a prefix; two studies of one name do not
            who = (str(m.get("study_commit") or ""), str(d))
            if pfx in prefixes and prefixes[pfx][0] != who[0]:
                out.append(f"two studies (or one study at two commits) export under the "
                           f"macro prefix {pfx}: {prefixes[pfx][1]} and {d}")
            prefixes.setdefault(pfx, who)
        for name, body in sorted(m["macros"].items()):
            if name in seen and seen[name][0] != body:
                out.append(f"macro `{name} is `{seen[name][0]}` in {seen[name][1]} and "
                           f"`{body}` in {d}")
            seen.setdefault(name, (body, str(d)))
        for name, sha in sorted(m["guards"].items()):
            if name in guards and guards[name][0] != sha:
                out.append(f"include guard {name} is around different text in "
                           f"{guards[name][1]} and {d}")
            guards.setdefault(name, (sha, str(d)))
    return out


def floorplanned(work: Path) -> dict[str, str]:
    """The files ``asp floorplan apply`` wrote into the work directory's ``hdl/`` (its
    ``asp_floorplan/report.json`` ``written``: path -> sha256), each checked to be as
    apply wrote it; ``{}`` for a work directory apply did not write. The order is apply,
    then pack: the .xo then holds the rewritten top, and ``asp floorplan check`` reads it
    (2026-11-27: pack refused apply's helper modules as RTL the compile does not write)."""
    rep_file = work / "asp_floorplan" / "report.json"
    if not rep_file.is_file():
        return {}
    try:
        written = json.loads(rep_file.read_text()).get("written")
    except ValueError as exc:
        raise ExportUsage(f"{rep_file}: not readable ({exc})") from None
    if not written:
        raise ExportUsage(f"{work} was written by an asp floorplan apply that records no "
                          "list of its files: apply again with this version")
    bad = [rel for rel, sha in written.items()
           if not (work / rel).is_file() or _sha((work / rel).read_bytes()) != sha]
    if bad:
        raise ExportUsage(f"{work}: {', '.join(bad)} not as asp floorplan apply wrote it "
                          "(edited, or a tapa command run in the directory since): apply "
                          "again")
    return written


def pack(work: str | Path, exports: list[str | Path], out: str | Path | None, *,
         tapa: str | None = None, keep: bool = False,
         extern: list[str] | None = None, check_only: bool = False) -> dict[str, Any]:
    """Pack ``work`` (``tapa compile``'s work directory) into the ``.xo`` ``out`` with the
    RTL of ``exports`` in place of their tasks, then check it (module doc). Returns the
    report (also ``<out>.pack.json``); raises :class:`ExportError` on a pack or a check that
    fails, :class:`ExportUsage` on a wrong input. ``out`` None with ``check_only``: the
    checks in a temporary directory."""
    import tempfile

    work = Path(work).resolve()
    if out is None:
        if not check_only:
            raise ExportUsage("--out names the .xo to write (only --check-only needs none)")
        scratch = Path(tempfile.mkdtemp(prefix="asp-pack-check-"))
        try:
            return _pack(work, exports, scratch / "kernel.xo", tapa=tapa, keep=keep,
                         extern=extern, check_only=True)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    return _pack(work, exports, Path(out).resolve(), tapa=tapa, keep=keep, extern=extern,
                 check_only=check_only)


def _pack(work: Path, exports: list[str | Path], out: Path, *, tapa: str | None,
          keep: bool, extern: list[str] | None, check_only: bool) -> dict[str, Any]:
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path
    from agentsparse.hwtools.slots import vendor_slot

    _outside_studies(out)
    graph_file = work / "graph.json"
    if not graph_file.is_file():
        raise ExportUsage(f"{work}: no graph.json (run tapa compile with -w {work} first)")
    graph = json.loads(graph_file.read_text())
    shared = shared_scalars(graph)
    if shared:
        raise ExportUsage("TAPA declares one wire twice when a parent scalar feeds two ports "
                          "of one task (the co-simulation fails to elaborate): "
                          + "; ".join(shared) + ". Give each port its own top-level "
                          "argument (docs/export.md)")
    templates = {}
    if (work / "templates_info.json").is_file():
        templates = json.loads((work / "templates_info.json").read_text())
    tasks = set(graph.get("tasks", {}))
    exp = [(Path(e).resolve(), _export(Path(e).resolve())) for e in exports]
    names = [m["wrap"]["top"] for _, m in exp]
    if len(set(names)) != len(names):
        raise ExportUsage(f"two exports of one task: {names}")
    clash = macro_clashes(exp)
    if clash:
        raise ExportUsage("the exports' macros collide in one project (every file is read "
                          "as one compilation unit): " + "; ".join(clash) + ". Export each "
                          "unit again with this version (its study's macros take "
                          "unit-prefixed names); a clash left is in shared vendored or "
                          "library headers of two versions")
    fresh = out.with_name(out.stem + ".packwork")
    stage = out.with_name(out.stem + ".custom_rtl")
    for d in (fresh, stage):
        shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(work, fresh, symlinks=True)  # a pack writes into work/hdl for good
    stage.mkdir(parents=True)
    expected: dict[str, bytes] = {}  # file name in the xo -> its bytes
    owners: dict[str, str] = {}  # each module the exports define -> its file in the xo
    own_files: set[str] = set()  # work/hdl files that are a task's own (template, placeholder)
    report: dict[str, Any] = {"work": str(work), "xo": str(out), "tasks": []}
    hdl = fresh / "hdl"
    for d, m in exp:
        w = m["wrap"]
        t = w["top"]
        if t not in tasks:
            raise ExportUsage(f"{d}: task {t} is not a task of the graph ({sorted(tasks)})")
        wrap = json.loads((d / "wrap.json").read_text())
        ours = [(q["name"], q["direction"], int(q["width"])) for q in wrap["ports"]]
        entry: dict[str, Any] = {"task": t, "export": str(d), "unit": w["unit"],
                                 "mode": w.get("mode", "call")}
        if t in templates:
            entry["form"] = "custom-RTL (ignore target, port template)"
            theirs = template_ports(templates[t])
            shell_name = f"{t}.v"
            own_files.add(shell_name)
        else:
            entry["form"] = "placeholder (HLS task replaced)"
            gen = hdl / f"{t}.v"
            if not gen.is_file():
                raise ExportUsage(f"task {t} has neither a port template nor a generated "
                                  f"{gen.name} in {work}/hdl: is it a task of this compile?")
            theirs = ports_of(gen.read_text(errors="replace"))
            others = sorted(x for x in tasks if x != t and x.startswith(t + "_"))
            gone = []
            for f in sorted(hdl.glob(f"{t}*.v")):
                if f.stem != t and not f.stem.startswith(t + "_"):
                    continue
                if any(f.stem == o or f.stem.startswith(o + "_") for o in others):
                    continue
                f.unlink()
                gone.append(f.name)
                own_files.add(f.name)
            entry["removed"] = gone
            shell_name = f"{t}.sv"  # a .v of a task with no template stops pack's check
        if sorted(ours) != sorted(theirs):
            raise ExportError(f"task {t}: the export's ports are not TAPA's: only ours "
                              f"{sorted(set(ours) - set(theirs))}, only TAPA's "
                              f"{sorted(set(theirs) - set(ours))} (export again for this "
                              "declaration, or fix the C++ declaration)")
        # against accidents, not a seal: an edited manifest is not caught by itself
        digests = {f["path"]: f.get("sha256") for f in m["files"] if f.get("path")}
        for rel in m["compile_order"]:
            src = d / rel
            name = shell_name if rel == w["file"] else src.name
            data = src.read_bytes()
            if not digests.get(rel):
                raise ExportUsage(f"{d}/manifest.json lists no sha256 for {rel}: not an "
                                  "export this command can check (export again)")
            if _sha(data) != digests[rel]:
                raise ExportUsage(f"{src} was changed after the export (its sha256 is not the "
                                  "manifest's): export again rather than edit an export")
            if name in expected and expected[name] != data:
                raise ExportUsage(f"two exports hold different files named {name}")
            expected[name] = data
            for mod in MODULE.findall(data.decode(errors="replace")):
                if owners.setdefault(mod, name) != name:
                    raise ExportUsage(f"module {mod} is defined in {owners[mod]} and in {name} "
                                      "of the exports")
            (stage / name).write_bytes(data)
        entry["files"] = len(m["compile_order"])
        report["tasks"].append(entry)
    applied = floorplanned(work)
    report["floorplan_apply"] = sorted(applied) if applied else None
    stale = _stale(work / "hdl", owners, own_files | {Path(rel).name for rel in applied})
    if stale:
        shutil.rmtree(fresh, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
        raise ExportUsage(f"{work}/hdl already holds RTL that is not the compile's: "
                          + "; ".join(stale) + ". A file from an earlier tapa pack "
                          "--custom-rtl (it copies into work/hdl for good)? Run tapa compile "
                          "again into a fresh work directory")
    given = {f.name for f in hdl.iterdir() if f.is_file()} | set(expected)
    # every module the kernel instantiates defined in it, before a pack and a link are
    # spent (2026-11-27: Vitis HLS wrote no file for two memories whose module names came
    # to 259 characters; tapa compile and tapa pack both succeeded)
    rtl = {f.name: f.read_text(errors="replace") for d in (hdl, stage) for f in d.iterdir()
           if f.is_file() and f.suffix in (".v", ".sv")}
    missing = undefined_modules(rtl, set(extern or ()))
    if missing:
        shutil.rmtree(fresh, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
        raise ExportError(_missing_message(missing, work))
    if check_only:
        shutil.rmtree(fresh, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
        return report
    exe = tapa or tool_path("tapa") or "tapa"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    with vendor_slot("vivado", kind="synth"):
        r = launch.run("tapa", ["-w", str(fresh), "pack", "-o", str(out),
                                "--custom-rtl", str(stage)], exe=exe, timeout=3600,
                       cwd=fresh,  # its own logs (work.out/) stay in the pack's copy
                       log=out.with_suffix(".pack.log"))
    report["pack"] = {"ok": r.ok, "seconds": r.seconds, "log": str(out.with_suffix(".pack.log"))}
    if not r.ok or not out.is_file():
        raise ExportError(f"tapa pack failed ({r.why()}); log {out.with_suffix('.pack.log')}")
    report["check"] = check_xo(out, expected, [e["task"] for e in report["tasks"]],
                               owners=owners, given=given, extern=set(extern or ()))
    report["xo_sha256"] = _sha(out.read_bytes())
    out.with_suffix(".pack.json").write_text(json.dumps(report, indent=1) + "\n")
    if not keep:
        shutil.rmtree(fresh, ignore_errors=True)
        shutil.rmtree(stage, ignore_errors=True)
    if not report["check"]["ok"]:
        raise ExportError(f"{out}: " + "; ".join(report["check"]["problems"]))
    return report


def _outside_studies(out: Path) -> None:
    """Refuse an ``.xo`` inside a study (the working directory's, as ``asp -C`` sets it, or
    any directory with a ``study.toml`` above it): the pack writes its work copy, staged
    RTL, log and record beside the ``.xo``, and nothing of an export goes into a study."""
    from .rtl import _study_root

    roots = [r for r in (_study_root(None),) if r is not None]
    roots += [d for d in out.parents if (d / "study.toml").is_file()]
    for r in roots:
        if out.is_relative_to(Path(r).resolve()):
            raise ExportUsage(f"--out {out} is inside the study {r}: the pack writes a copy "
                              "of the work directory, the staged RTL, its log and record beside "
                              "the xo, and an export never writes into a study (choose a "
                              "directory outside it)")


def _stale(hdl: Path, owners: dict[str, str], own: set[str]) -> list[str]:
    """Files of a compile's ``hdl/`` that ``tapa compile`` did not write: SystemVerilog
    (TAPA writes Verilog only), or a file defining a module of the exports (other than a
    task's own template or placeholder file)."""
    out = []
    for f in sorted(hdl.iterdir()) if hdl.is_dir() else []:
        if not f.is_file() or f.name in own:
            continue
        if f.suffix in (".sv", ".svh"):
            out.append(f"{f.name} (SystemVerilog)")
            continue
        if f.suffix not in (".v", ".vh"):
            continue
        mods = sorted(set(MODULE.findall(f.read_text(errors="replace"))) & set(owners))
        if mods:
            out.append(f"{f.name} defines {', '.join(mods)}")
    return out


def _missing_message(missing: list[str], where: Path) -> str:
    longest = max(len(n) for n in missing)
    return (f"modules instantiated in the kernel's RTL and defined nowhere in it: "
            f"{', '.join(missing)} ({where}). Vitis HLS writes no file for a module whose "
            "name passes 255 characters" + (f" (the longest here is {longest})"
                                             if longest > 255 else "")
            + "; a vendor primitive or IP the tool supplies is named with --extern")


def check_xo(xo: Path, expected: dict[str, bytes], tasks: list[str], *,
             owners: dict[str, str] | None = None,
             given: set[str] | None = None,
             extern: set[str] | None = None) -> dict[str, Any]:
    """The ``.xo``'s RTL sources: one flat ``src/`` directory (files are named by their
    base name); every expected file in it byte for byte; every module defined once; each
    module of the exports (``owners``: module -> file) in its own file; each task's module
    once; no placeholder RTL of a task left (``<task>_*.v`` HLS output); with ``given``
    (what the pack was given: the compile's ``hdl/`` and the staged files), no file from
    anywhere else."""
    problems: list[str] = []
    with zipfile.ZipFile(xo) as z:
        paths = [n for n in z.namelist()
                 if "/src/" in n and n.endswith((".v", ".sv", ".svh", ".vh"))]
        dirs = sorted({n.rsplit("/", 1)[0] for n in paths})
        if len(dirs) > 1:
            problems.append(f"the xo's RTL is in {len(dirs)} directories ({dirs}), not one "
                            "flat src/: files cannot be named by their base name")
        src: dict[str, bytes] = {}
        for n in paths:
            name = Path(n).name
            if name in src:
                problems.append(f"two files named {name} in the xo")
            src[name] = z.read(n)
    for name, data in sorted(expected.items()):
        got = src.get(name)
        if got is None:
            problems.append(f"{name} is not in the xo")
        elif got != data:
            problems.append(f"{name} in the xo differs from the export (a stale or edited "
                            "file)")
    defs: dict[str, list[str]] = {}
    for name, data in sorted(src.items()):
        for mod in MODULE.findall(data.decode(errors="replace")):
            defs.setdefault(mod, []).append(name)
    for mod, files in sorted(defs.items()):
        if len(files) > 1:
            problems.append(f"module {mod} is defined {len(files)} times in the xo "
                            f"({files}): exactly once expected")
    for mod, name in sorted((owners or {}).items()):
        files = defs.get(mod, [])
        if files and files != [name]:
            problems.append(f"module {mod} of the export is defined in {files}, not only in "
                            f"{name}")
    for t in tasks:
        n = len(defs.get(t, []))
        if n != 1 and not (n > 1 and t in (owners or {})):  # duplicates reported above
            problems.append(f"module {t} is defined {n} times in the xo "
                            f"({sorted(defs.get(t, []))}): exactly once expected")
        left = [n for n in src if n.endswith(".v") and n.startswith(t + "_")
                and n not in expected]
        if left:
            problems.append(f"placeholder RTL of {t} left in the xo: {sorted(left)}")
    missing = undefined_modules({n: d.decode(errors="replace") for n, d in src.items()},
                                extern)
    if missing:
        problems.append(_missing_message(missing, xo))
    if given is not None:
        extra = sorted(set(src) - given)
        if extra:
            problems.append(f"files in the xo that neither the compile nor the exports gave: "
                            f"{extra}")
    return {"ok": not problems, "problems": problems,
            "files": {n: _sha(d) for n, d in sorted(expected.items())}}


def sim_args(cmodel_dir: str | Path) -> list[str]:
    """What ``tapa g++`` needs beside the graph's files to link the Verilated RTL of one
    ``asp export cmodel --wrap tapa`` directory into the software simulation: its
    ``tapa/<task>_sim.cpp``, the include directories (``tapa/``, the model's, Verilator's)
    and the model's objects, as absolute paths (the model built with ``--cxx`` set to the
    compiler ``tapa g++`` runs, the system ``g++``)."""
    d = Path(cmodel_dir).resolve()
    m = json.loads((d / "manifest.json").read_text())
    cm = m.get("cmodel") or {}
    sim, build = cm.get("tapa_sim"), cm.get("build") or {}
    if not sim or not build.get("ok"):
        raise ExportUsage(f"{d}: not a built asp export cmodel --wrap tapa directory")
    incs = [str(d / "tapa")] + [str(x if Path(x).is_absolute() else d / x)
                                for x in build.get("include_dirs", [])]
    link = [str(d / x) if not x.startswith("-") else x for x in build.get("link", [])]
    return [str(d / sim["file"]), *(f"-I{i}" for i in incs), *link]


def sim_build(cmodel_dirs: list[str | Path], sources: list[str | Path], out: str | Path, *,
              tapa: str | None = None, cwd: str | Path | None = None,
              keep_state: bool = False) -> Any:
    """``tapa g++`` the graph's ``sources`` with the Verilated RTL tasks of
    ``cmodel_dirs`` into the software-simulation binary ``out`` (:func:`sim_args`).
    ``keep_state``: each joined RTL task keeps its model across kernel calls, reset once
    (``-DASP_SIM_KEEP_STATE``; ``tapa.sim_body``)."""
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path

    # options after the first source: tapa g++ takes none of its own after it
    args = ["g++", *map(str, sources), *(["-DASP_SIM_KEEP_STATE"] if keep_state else [])]
    for d in cmodel_dirs:
        args += sim_args(d)
    # one copy of the Verilator runtime objects: every model links the same verilated.o
    seen: set[str] = set()
    uniq = []
    for a in args:
        if Path(a).name in ("verilated.o", "verilated_threads.o"):
            if Path(a).name in seen:
                continue
            seen.add(Path(a).name)
        uniq.append(a)
    return launch.run("tapa", [*uniq, "-o", str(out)], exe=tapa or tool_path("tapa") or "tapa",
                      cwd=cwd, timeout=900)
