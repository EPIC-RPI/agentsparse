"""The study's build-directory override (``study.build_root``: ``[build] dir``, else
``ASP_BUILD_DIR``) moves the verify builds too: ``asp prove``, ``gls``, ``mutate``,
``equiv`` (and ``--seq``) and ``prove --init`` used to build under ``<study>/build``
whatever the override said."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from agentsparse.flow import params
from agentsparse.verify import prove

FIX = Path(__file__).parent / "fixtures" / "prove"
VERIFY = Path(prove.__file__).parent
needs_prove = pytest.mark.skipif(not prove.tools()["ok"],
                                 reason="yosys / sby (eda) absent for asp prove")


def test_no_verify_module_builds_under_the_study_directory_itself():
    """Only the library's and the harnesses' own proofs build under the working directory
    (``./build/prove-library``, ``./build/prove-<harness>``): they belong to no study."""
    bad = []
    for path in sorted(VERIFY.glob("*.py")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r'/ "build"', line) and "Path.cwd()" not in line:
                bad.append(f"{path.name}:{n}: {line.strip()}")
    assert not bad, "\n".join(bad)


@needs_prove
def test_build_dir_override_moves_the_proof(tmp_path):
    root = tmp_path / "s"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "hw" / "fv").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "late_stall"\n'
        'package = "0"\n\n[build]\ndir = "../elsewhere"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"W": 1}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    shutil.copy(FIX / "late_stall" / "late_stall.sv", root / "hw" / "rtl")
    shutil.copy(FIX / "late_stall_props.sv", root / "hw" / "fv")
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    r = prove.run(root, module="late_stall", echo=None, default_timeout=120)
    assert r.get("proofs"), r.get("error")
    assert (tmp_path / "elsewhere" / "default" / "prove").is_dir()
    assert not (root / "build").exists()
