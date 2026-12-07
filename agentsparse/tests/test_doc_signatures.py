"""Python calls shown in the docs bind to the code's real signatures, and the bridge
snippet of docs/bridge.md runs as written (on the test fixture capture)."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIX = Path(__file__).parent / "fixtures" / "bridge"

# Prefix in docs/tool-results.md headings -> module.
MODULES = {"sim": "agentsparse.hwtools.sim", "synth": "agentsparse.hwtools.synth",
           "xrt": "agentsparse.hwtools.xrt",
           "launch": "agentsparse.hwtools.launch", "estimate": "agentsparse.estimate"}


def _calls(text: str) -> list[str]:
    return re.findall(r"^## `([A-Za-z_][\w.]*\([^`]*\))`", text, re.M)


def _resolve(dotted: str):
    head, _, rest = dotted.partition(".")
    if not rest:  # a bare name: agentsparse.estimate.estimate
        return importlib.import_module(MODULES[head]).__dict__[head]
    obj = importlib.import_module(MODULES[head])
    for part in rest.split("."):
        obj = getattr(obj, part)
    return obj


@pytest.mark.parametrize("call", _calls((DOCS / "tool-results.md").read_text()))
def test_results_doc_headings_bind(call: str) -> None:
    node = ast.parse(call, mode="eval").body
    assert isinstance(node, ast.Call)
    fn = _resolve(ast.unparse(node.func))
    args = [None for a in node.args if not (isinstance(a, ast.Constant) and a.value is ...)]
    kwargs = {k.arg: None for k in node.keywords if k.arg}
    inspect.signature(fn).bind(*args, **kwargs)  # TypeError when the doc lies


def test_bridge_contract_names_the_capture() -> None:
    from agentsparse import bridge

    text = (DOCS / "contracts" / "bridge.md").read_text()
    assert "returns a validated `Capture`" in text
    cap = bridge.load(FIX / "l10_subset")
    assert isinstance(cap, bridge.Capture) and cap.arrays and cap.manifest
    with pytest.raises(TypeError):
        _arrays, _manifest = cap  # not iterable: the docs never unpack it


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_bridge_doc_snippet_runs(tmp_path, monkeypatch) -> None:
    text = (DOCS / "bridge.md").read_text()
    block = next(b for b in re.findall(r"```python\n(.*?)```", text, re.S)
                 if "bridge.load(" in b)
    shutil.copy(FIX / "spec.json", tmp_path / "spec.json")
    monkeypatch.chdir(tmp_path)
    code = block.replace('"captures/model.layers.10.mlp.down_proj"',
                         repr(str(FIX / "l10_subset")))
    ns: dict = {}
    exec(compile(code, "docs/bridge.md", "exec"), ns)  # noqa: S102 - the doc's own snippet
    assert "input_int" in ns["ints"] and ns["report"]["checked"]
