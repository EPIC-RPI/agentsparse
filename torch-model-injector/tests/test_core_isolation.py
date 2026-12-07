"""The injector's core imports nothing from the study plugin tree."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "torch_model_injector"


def test_no_core_module_imports_the_studies():
    bad = []
    for f in CORE.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            bad += [f"{f.relative_to(ROOT)}: {n}" for n in names
                    if n.split(".")[0] == "tmi_studies"]
    assert not bad, bad


def test_core_and_cli_work_without_the_studies():
    probe = ("import sys; sys.modules['tmi_studies'] = None\n"
             f"sys.path.insert(0, {str(ROOT)!r})\n"
             "from torch_model_injector import policies, cli\n"
             "from torch_model_injector.policies import BUILTIN_POLICIES\n"
             "cli.build_parser()\n"
             "assert 'scaled_page_attention' not in BUILTIN_POLICIES\n"
             "print(sorted(BUILTIN_POLICIES))\n")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "identity_attention" in out.stdout
