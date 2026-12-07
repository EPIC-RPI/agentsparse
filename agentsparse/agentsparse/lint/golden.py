"""Golden mirror rules G2-G4. Python is read with ``ast``, never imported: linting a study
must not execute its model."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from .report import Violation


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(errors="replace"), filename=str(path))
    except (SyntaxError, ValueError):
        return None


def defines(tree: ast.Module, function: str) -> bool:
    """``f`` (a top-level function) or ``Cls.method``."""
    parts = function.split(".")
    scope: list[ast.stmt] = tree.body
    for k, part in enumerate(parts):
        found = None
        for node in scope:
            last = k == len(parts) - 1
            want = (ast.FunctionDef, ast.AsyncFunctionDef) if last else (ast.ClassDef,)
            if isinstance(node, want) and node.name == part:
                found = node
        if found is None:
            return False
        scope = found.body  # type: ignore[attr-defined]
    return True


def references(tree: ast.AST, name: str) -> bool:
    """``name`` is used (as a name, an attribute or an imported name) somewhere other than a
    bare ``import`` that is never used. An import alone does not count; a use does."""
    leaf = name.split(".")[-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == leaf:
            return True
        if isinstance(node, ast.Attribute) and node.attr == leaf:
            return True
    return False


def has_tests(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test"
        ):
            return True
    return False


def config_params(root: Path) -> set[str] | None:
    """Keys of ``PARAMS`` in model/config.py when it is a dict literal (statically)."""
    tree = _parse(root / "model" / "config.py")
    if tree is None:
        return None
    for node in tree.body:
        target = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id == "PARAMS" and isinstance(value, ast.Dict):
            keys = [k.value for k in value.keys if isinstance(k, ast.Constant)]
            if all(isinstance(k, str) for k in keys) and len(keys) == len(value.keys):
                return set(keys)
    return None


def check_golden(root: Path, entries: list[dict]) -> tuple[list[Violation], int]:
    """G2 for every header entry with a golden reference, and for its optional
    ``Golden-timing:`` reference. Returns (violations, golden functions resolved; timing
    functions are checked the same way but not counted)."""
    out: list[Violation] = []
    resolved = 0
    tests = sorted((root / "model").glob("test_*.py"))
    test_trees = [(p, _parse(p)) for p in tests]
    for e in entries:
        ref = e.get("golden_ref")
        if ref:
            ok = _check_ref(root, e, ref, e.get("golden_line", e["line"]), test_trees, out)
            resolved += ok
        tref = e.get("golden_timing_ref")
        if tref:
            _check_ref(root, e, tref, e.get("golden_timing_line", e["line"]), test_trees, out)
    return out, resolved


def _check_ref(root: Path, e: dict, ref: dict, line: int,
               test_trees: list[tuple[Path, ast.Module | None]], out: list[Violation]) -> bool:
    """G2 for one reference; True when the function was found (tested or not)."""
    src = root / ref["file"]
    tree = _parse(src) if src.is_file() else None
    if not src.is_file():
        out.append(Violation(e["file"], line, "G2", f"golden file {ref['file']} does not exist"))
        return False
    if tree is None:
        out.append(Violation(e["file"], line, "G2", f"golden file {ref['file']} does not parse"))
        return False
    if not defines(tree, ref["function"]):
        out.append(Violation(e["file"], line, "G2", f"{ref['file']} defines no function "
                                                    f"`{ref['function']}`"))
        return False
    if not any(t is not None and has_tests(t) and references(t, ref["function"])
               for _, t in test_trees):
        out.append(Violation(e["file"], line, "G2", f"no test in model/test_*.py uses "
                                                    f"`{ref['function']}`"))
    return True


def check_testbenches(root: Path, entries: list[dict], flavor: str, top: str) -> list[Violation]:
    """G3: an SV module with a golden function has tb/<module>/test_<module>.py that uses the
    golden function; an HLS study has tb/hls/tb_<top>.cpp."""
    out: list[Violation] = []
    if flavor == "hls":
        tb = root / "tb" / "hls" / f"tb_{top}.cpp"
        if not tb.is_file() and any(e.get("golden_ref") for e in entries):
            first = next(e for e in entries if e.get("golden_ref"))
            out.append(Violation(first["file"], first["line"], "G3",
                                 f"no C testbench tb/hls/tb_{top}.cpp reading golden vectors"))
        return out
    for e in entries:
        ref = e.get("golden_ref")
        if not ref or e["kind"] != "module":
            continue
        if e.get("testbench"):
            out += _check_shared_testbench(root, e, ref)
            continue
        tb_dir = root / "tb" / e["name"]
        tb = tb_dir / f"test_{e['name']}.py"
        if not tb_dir.is_dir():
            out.append(Violation(e["file"], e["line"], "G3", f"no testbench directory "
                                                             f"tb/{e['name']}/"))
            continue
        if not tb.is_file():
            out.append(Violation(e["file"], e["line"], "G3", f"no tb/{e['name']}/test_"
                                                             f"{e['name']}.py"))
            continue
        tree = _parse(tb)
        if tree is None or not references(tree, ref["function"]):
            out.append(Violation(e["file"], e["line"], "G3", f"tb/{e['name']}/test_{e['name']}.py "
                                                             f"does not use the golden function "
                                                             f"`{ref['function']}`"))
    return out


def _check_shared_testbench(root: Path, e: dict, ref: dict) -> list[Violation]:
    """G3 for a module whose header names a shared testbench (``Testbench: tb/<dir>``, for
    library cells that share one generic bench): the directory exists inside the study and
    one of its ``test_*.py`` uses the module's golden function."""
    rel = e["testbench"]
    line = e.get("testbench_line", e["line"])
    tb_dir = (root / rel).resolve()
    if not tb_dir.is_relative_to(root.resolve()) or not tb_dir.is_dir():
        return [Violation(e["file"], line, "G3", f"shared testbench directory {rel}/ does not "
                                                 "exist")]
    benches = sorted(tb_dir.glob("test_*.py"))
    if not benches:
        return [Violation(e["file"], line, "G3", f"shared testbench {rel}/ has no test_*.py")]
    if not any((t := _parse(b)) is not None and references(t, ref["function"]) for b in benches):
        return [Violation(e["file"], line, "G3", f"no test_*.py in {rel}/ uses the golden "
                                                 f"function `{ref['function']}`")]
    return []


HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
TIMING = re.compile(r"cycle|combinational", re.IGNORECASE)


def walkthrough_sections(path: Path) -> list[tuple[int, int, str, str]]:
    """(line, level, heading text, body) for every Markdown heading outside code fences."""
    sections: list[tuple[int, int, str, list[str]]] = []
    fence = False
    for no, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        m = None if fence else HEADING.match(line)
        if m:
            sections.append((no, len(m.group(1)), m.group(2), []))
        elif sections:
            sections[-1][3].append(line)
    out = []
    for k, (no, level, title, body) in enumerate(sections):
        text = list(body)
        for later in sections[k + 1 :]:  # a section includes its subsections
            if later[1] <= level:
                break
            text += [later[2], *later[3]]
        out.append((no, level, title, "\n".join(text)))
    return out


def check_walkthrough(root: Path, names: list[str]) -> tuple[list[Violation], int]:
    """G4: a heading per module or stage, naming it, whose section states its timing."""
    path = root / "walkthrough.md"
    if not path.is_file():
        return ([Violation("walkthrough.md", 1, "G4", "walkthrough.md is missing")] if names
                else []), 0
    sections = walkthrough_sections(path)
    out: list[Violation] = []
    found = 0
    for name in names:
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        match = next((s for s in sections if pat.search(s[2].replace("`", ""))), None)
        if match is None:
            out.append(Violation("walkthrough.md", 1, "G4", f"no section headed `{name}`"))
            continue
        found += 1
        if not TIMING.search(match[3]):
            out.append(Violation("walkthrough.md", match[0], "G4", f"section `{name}` does not "
                                                                   "state its timing in cycles"))
    return out, found
