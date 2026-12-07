"""Operator-frame captures 1.1: a capture's build parameters apart from what its frames'
data is (an engine study found it: a study parameter named ``REPR`` made the
harness refuse every capture, because the capture's ``params`` held the per-frame
representation under that name); 1.0 captures still read."""

from __future__ import annotations

import json

import numpy as np
import pytest

from agentsparse.bridge import opframes
from agentsparse.bridge.errors import BridgeError
from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import units


def _sig():
    return {"unit": "toy", "golden": "x:y",
            "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                          "shape": ["frames", 4], "layout": "row"},
                         {"name": "w", "role": "resident", "opnd": 1, "dtype": "int8",
                          "shape": ["n", 4], "layout": "row"}],
            "out": {"name": "y", "role": "out", "dtype": "int32", "shape": ["frames", 1],
                    "layout": "row"}}


def _calls():
    x = np.arange(12, dtype=np.int8).reshape(3, 4)
    w = np.ones((5, 4), dtype=np.int8)
    return [{"stream": x, "resident": {"w": w}, "expected": np.zeros((3, 1), np.int32),
             "params": {"G": 2}}]


def _unit():
    """A toy unit built at REPR = 1 (an integer build parameter of the study)."""
    return units.OperatorUnit("toy", _sig(), lambda x, w, **p: None, {"REPR": 1, "G": 4},
                              lambda up, p, present: 0, build_keys=("REPR",),
                              per_call=("G",))


def test_frame_params_are_kept_apart_and_not_compared(tmp_path):
    m, _ = opframes.write(tmp_path / "c11", unit="toy", signature=_sig(),
                          params={"T": 16}, frame_params={"REPR": "signmag", "LEVELS": 1},
                          calls=_calls(), provenance={"writer": "test"})
    cap = opframes.read(m)
    assert cap.version == "1.1" and cap.build_params == {"T": 16}
    assert cap.frame_params == {"REPR": "signmag", "LEVELS": 1}
    call = cap.call(0)
    assert call.params == {"T": 16, "G": 2} and call.frame_params["REPR"] == "signmag"
    assert cap.operand_shapes(0) == [((3, 4), np.dtype(np.int8)), ((5, 4), np.dtype(np.int8))]
    oc = op_cli._capture_call(_unit(), {"capture": str(m)}, {"REPR": 1, "G": 4}, None)
    assert oc.cfg == {"G": 2}  # the per-call parameter; REPR is not compared
    assert opframes.summary(cap)["frame_params"]["LEVELS"] == 1


def test_a_1_0_capture_still_reads_and_shows_the_old_collision(tmp_path):
    m, _ = opframes.write(tmp_path / "c10", unit="toy", signature=_sig(),
                          params={"T": 16, "REPR": "signmag"}, calls=_calls(),
                          provenance={"writer": "test"})
    cap = opframes.read(m)
    assert cap.version == "1.0" and cap.frame_params == {}
    assert cap.call(0).params["REPR"] == "signmag"
    with pytest.raises(SystemExit, match="REPR"):  # what the study hit: made at {'REPR': 'signmag'}
        op_cli._capture_call(_unit(), {"capture": str(m)}, {"REPR": 1, "G": 4}, None)


def test_a_name_in_both_is_refused(tmp_path):
    m, _ = opframes.write(tmp_path / "c", unit="toy", signature=_sig(), params={"T": 16},
                          frame_params={"LEVELS": 1}, calls=_calls(),
                          provenance={"writer": "test"})
    man = json.loads(m.read_text())
    man["params"]["LEVELS"] = 1
    m.write_text(json.dumps(man))
    with pytest.raises(BridgeError, match="both name"):
        opframes.read(m)
