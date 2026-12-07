"""Two small rules of the operator harness's points.

- Inside a study, the study's own unit wins over a framework unit or a unit registered in
  this process under the same name (``units.resolve``; before, ``units.get`` came first,
  so a study unit named like a built-in, or like another study's unit loaded earlier in
  the process, lost), with a note when it hides a framework unit.
- A record of a ``workload``-hook point carries the frames that ran (its stream's rows),
  not the point's ``frames`` default of 4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import units

DESCRIPTOR = '''"""A study's unit {name}: a pass-through descriptor."""
SIGNATURE = {{"unit": "{name}", "golden": "{module}:golden",
             "operands": [{{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                           "shape": ["frames", 32], "layout": "row"}}],
             "out": {{"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", 32],
                     "layout": "row"}}}}
OWNER = "{owner}"


def golden(x, **params):
    return x


def cfg_user(params):
    return 0
'''


def _study(tmp: Path, owner: str, name: str, descriptor: bool = True) -> Path:
    root = tmp / owner
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    text = (DESCRIPTOR.format(name=name, module=name, owner=owner) if descriptor
            else '"""A golden model, no descriptor."""\n\ndef golden(x):\n    return x\n')
    (root / "model" / f"{name}.py").write_text(text)
    (root / "model" / "config.py").write_text('"""p"""\nPARAMS = {}\n')
    (root / "study.toml").write_text(
        f'[study]\nname = "{owner}"\nvisibility = "open"\nflavor = "rtl"\ntop = "{name}"\n\n'
        f'[harness]\nname = "operator"\nunit = "{name}"\n')
    return root


def test_the_study_unit_wins_over_another_studys_unit_of_its_name(tmp_path):
    a = _study(tmp_path, "sa", "op_twin")
    b = _study(tmp_path, "sb", "op_twin")
    ua = op_cli._unit_for("op_twin", a)  # loaded (and registered) first
    ub = op_cli._unit_for("op_twin", b)
    assert ua.root == a.resolve() and ub.root == b.resolve()
    assert op_cli._unit_for("op_twin", a).root == a.resolve()  # back in study a
    units._REGISTERED.pop("op_twin", None)


def test_the_study_unit_wins_over_a_framework_unit_with_a_note(tmp_path, capsys):
    root = _study(tmp_path, "sc", "op_rd_probe")
    u = op_cli._unit_for("op_rd_probe", root)
    assert u.root == root.resolve() and u.descriptor is not None
    assert "op_rd_probe is used inside the study" in capsys.readouterr().err
    units._REGISTERED.pop("op_rd_probe", None)
    assert units.get("op_rd_probe").root is None  # outside the study: the framework's


def test_a_golden_model_of_a_framework_units_name_is_no_descriptor(tmp_path):
    root = _study(tmp_path, "sd", "topk_matvec", descriptor=False)
    assert not units.defines(root, "topk_matvec")
    assert op_cli._unit_for("topk_matvec", root).root is None


def test_a_study_unit_named_like_a_kernel_builtin_is_refused(tmp_path):
    root = _study(tmp_path, "se", "op_dense_small")
    with pytest.raises(ValueError, match="rename the study's unit"):
        op_cli._unit_for("op_dense_small", root)


def test_a_workload_points_record_has_the_frames_that_ran(tmp_path):
    def workload(point, params):
        rng = np.random.default_rng(int(point.get("seed", 0)))
        return {"operands": [rng.integers(0, 256, (7, 32), dtype=np.uint8)],
                "workload": "seven"}

    base = units.get("op_passthrough")
    u = units.OperatorUnit(name="op_wl7", signature={**base.signature, "unit": "op_wl7"},
                           golden=base.golden, param_defaults=dict(base.param_defaults),
                           cfg_user=base.cfg_user, workload=workload)
    units.register(u)
    try:
        runs = op_cli.run_points([{"unit": "op_wl7", "params": {"DTYPE": "uint8"},
                                   "seed": 2}], "golden", None, {})
    finally:
        units._REGISTERED.pop("op_wl7", None)
    assert runs[0]["frames"] == 7
    st = tmp_path / "s"
    (st / "results").mkdir(parents=True)
    (st / "study.toml").write_text('[study]\nname = "s"\ntop = "op_wl7"\nvisibility = "open"\n')
    recs: list[dict] = []
    op_cli.record(st, runs, "sim_rtl", {}, (None, None), written=recs)
    assert recs[0]["params"]["frames"] == 7
    assert recs[0]["metrics"]["frames"]["value"] == 7
