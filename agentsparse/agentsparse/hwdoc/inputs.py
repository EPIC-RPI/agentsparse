"""What ``asp doc`` reads: the sources, top, include directories and parameter point of a
study (or of loose files), and the study's golden functions. Shared by the core check
(:mod:`.check`) and the design browser (``agentsparse.browser``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.study import build_root

PACKAGE_ROOT = Path(__file__).resolve().parents[1]  # .../agentsparse


class DocError(RuntimeError):
    """The page cannot be built (no yosys, an elaboration error, a refused --public)."""


class ToolAbsent(DocError):
    """A tool the page needs (yosys) is not on this host: ``asp doc`` exits 3, a gap
    (``agentsparse.exits``), or 1 with ``--strict``."""


class NoHardware(DocError):
    """The study has no hardware source yet (a phase before the modules): nothing to
    elaborate, which is a state, not a failure (``asp doc`` says so and exits 0)."""


class BrowserAbsent(ToolAbsent):
    """The design browser (``agentsparse.browser``) is not installed: the page, the
    waveforms and the tour cannot be built (a gap, as for a missing tool)."""


def unique_sources(paths: list[Path]) -> list[Path]:
    """``paths`` without repeats (by resolved path), in their first order: a file listed
    by the design and again by ``[harness] sources`` is read once, or yosys stops at
    "Re-definition of module"."""
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        key = Path(p).resolve()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def no_hardware_text(root: Path) -> str:
    """What ``asp doc`` prints for a study without hardware sources."""
    from agentsparse.dossier import docs as ddocs
    from agentsparse.guide.state import planned_modules

    contract = ddocs.read(root / "contract.md")
    n = len(planned_modules(contract)) if contract.exists else 0
    plan = (f"the module plan (contract.md) lists {n} module(s), none written" if n else
            "the contract has no module plan yet" if contract.exists else "no contract.md yet")
    return f"no hardware yet: {plan}; design.html not generated"


def _origin(path: Path, root: Path | None) -> tuple[str, str]:
    """(origin, path as shown): ``study`` (or ``generated`` under build/), ``package``,
    ``other``."""
    p = path.resolve()
    if root is not None:
        try:
            rel = p.relative_to(root.resolve())
            return ("generated" if "build" in rel.parts else "study"), str(rel)
        except ValueError:
            pass
    try:
        return "package", "agentsparse/" + str(p.relative_to(PACKAGE_ROOT))
    except ValueError:
        return "other", str(p)


def _func_source(path: Path, func: str) -> dict[str, Any]:
    import ast

    text = path.read_text(errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return {"error": f"{path.name} does not parse: {exc}"}
    parts = func.split(".")
    body = tree.body
    node = None
    for part in parts:
        node = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef,
                                                       ast.AsyncFunctionDef))
                     and n.name == part), None)
        if node is None:
            return {"error": f"{path.name} defines no {func}"}
        body = getattr(node, "body", [])
    assert node is not None
    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    last = node.end_lineno or node.lineno
    lines = text.splitlines()
    return {"text": "\n".join(lines[first - 1:last]), "line": first}


def _golden(ref: dict[str, str] | None, module_file: Path | None, root: Path | None,
            ) -> dict[str, Any] | None:
    if not ref:
        return None
    cands = []
    if root is not None:
        cands.append(root / ref["file"])
    if module_file is not None:
        cands += [module_file.parent.parent / ref["file"],
                  module_file.parent.parent.parent / ref["file"]]
    for c in cands:
        if c.is_file():
            out = _func_source(c, ref["function"])
            out["rel"] = _origin(c, root)[1]
            out["function"] = ref["function"]
            out["path"] = c
            return out
    return {"rel": ref["file"], "function": ref["function"],
            "error": f"{ref['file']} not found"}


@dataclass
class Inputs:
    sources: list[Path]
    top: str
    include_dirs: list[Path]
    root: Path | None = None  # the study, when there is one
    point: dict[str, Any] = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)
    extra: list[tuple[str, list[Path], str, list[Path]]] = field(default_factory=list)
    title: str = ""
    work: Path = Path("build/hwdoc")
    engine: str = "auto"
    public: bool = False
    out: Path | None = None
    check_stale: bool = True
    waves: bool = False
    keep_vcd_mb: int | None = None  # traces above this are deleted after reading


def study_inputs(root: Path, overrides: dict[str, Any], *, harness_cell: str | None = None,
                 work: Path | None = None) -> Inputs:
    from agentsparse import study as study_mod
    from agentsparse.flow import params as fparams
    from agentsparse.flow import regress

    st = study_mod.load(root)
    root = st.root
    work = work or build_root(root) / "hwdoc"
    try:
        values = fparams.effective(root, overrides)
    except fparams.ParamError as exc:
        raise DocError(str(exc)) from exc
    inc = [root / "hw" / "rtl" / "gen"]
    if overrides:
        point = fparams.point_name(overrides)
        gen = work / point / "gen"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "params.svh").write_text(fparams.render("rtl", values, point=point))
        inc = [gen]
    if st.harness.get("name") == "memory-path":
        from agentsparse.harness.memory_path import kernel

        inc.append(kernel.RTL_DIR / "gen")
    srcs = regress.design_sources(root) if st.flavor == "rtl" else []
    srcs = unique_sources(srcs + [root / s for s in st.harness.get("sources", []) or []])
    if st.flavor == "rtl" and not srcs:
        raise NoHardware(no_hardware_text(root))
    inp = Inputs(sources=srcs, top=st.top, include_dirs=inc, root=root, point=values,
                 overrides=dict(overrides), title=st.name, work=work)
    if harness_cell:
        inp.extra.append(_replay_view(root, harness_cell, work))
    return inp


def _replay_view(root: Path, cell_ref: str, work: Path
                 ) -> tuple[str, list[Path], str, list[Path]]:
    from agentsparse.harness import cells
    from agentsparse.harness.replay import run as replay_run

    ref = root / cell_ref if (root / cell_ref).exists() else cell_ref
    try:
        cell = cells.load(ref)
    except Exception as exc:  # the cell library's own error says what is wrong
        raise DocError(f"--harness-cell {cell_ref}: {exc}") from exc
    srcs, top, incs, _ = replay_run.scope_design(cell, "core", work / "replay", None)
    return (f"replay harness with {cell.name}", list(srcs), top, list(incs))


def privacy(inp: Inputs) -> tuple[Any, bool]:
    """(the study or None, whether it is private); refuses a public page of a private
    study or one holding private records."""
    from agentsparse import study as study_mod

    st = study_mod.load(inp.root) if inp.root is not None else None
    private = bool(st and st.visibility == "private")
    if inp.root is not None and (inp.root / "results" / "records.jsonl").is_file():
        from agentsparse import results

        private = private or any(r.get("visibility") == "private"
                                 for r in results.load(inp.root / "results" / "records.jsonl"))
    if inp.public and private:
        raise DocError("the study is private (or holds private records); a public design "
                       "page is refused")
    return st, private
