"""The torch-free part of the injector imports without torch (the hardware environment
has none): the shared-specification parser and its arithmetic, and the NumPy golden
models studies import (``tmi_studies.units``)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from torch_model_injector import sharedspec

ROOT = Path(__file__).resolve().parents[1]

PROBE = """
import sys
sys.modules["torch"] = None  # any `import torch` now raises ImportError
sys.path.insert(0, {root!r})
sys.path.insert(0, {root!r} + "/studies")
import numpy as np
import torch_model_injector
from torch_model_injector import sharedspec
from torch_model_injector import provenance  # study commit, checkout: torch-free
from tmi_studies.units import spa_core, spa_frame, block_attention as ba
s = sharedspec.load_shared_spec({{"format": 1, "quant": {{
    "input": {{"scale": "per_row_absmax"}}, "weight": {{"scale": "per_row_absmax"}}}}}})
q, _ = sharedspec.quantize_array(np.array([[1.0, -2.0, 0.5]]), s.input)
x = ba.pack_queries(np.ones((1, 64), dtype=np.int64), [1], [1])
print("ok", q.tolist(), spa_core.BITS, x.shape)
"""


def test_torch_free_modules_import_without_torch():
    out = subprocess.run([sys.executable, "-c", PROBE.format(root=str(ROOT))],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.startswith("ok [[64, -127, 32]]")


def test_package_names_still_resolve():
    import torch_model_injector as tmi

    assert callable(tmi.inject) and tmi.SpecError is sharedspec.SpecError
    from torch_model_injector.fixed_point import load_shared_spec
    from torch_model_injector.spec import SpecError

    assert load_shared_spec is sharedspec.load_shared_spec and SpecError is sharedspec.SpecError


def test_one_rule_set_unknown_keys_refused(tmp_path):
    """The injector warned on an unknown top-level key, the hardware side refused; both
    refuse now (one parser)."""
    f = tmp_path / "spec.json"
    f.write_text(json.dumps({"format": 1, "quant_typo": {}}))
    with pytest.raises(sharedspec.SpecError, match="unknown keys"):
        sharedspec.load_shared_spec(f)
    with pytest.raises(sharedspec.SpecError, match="needs 'quant'"):
        sharedspec.load_shared_spec({"format": 1, "arithmetic": {"cell": "m:f"}})


def test_numpy_quantization_matches_the_torch_path():
    torch = pytest.importorskip("torch")
    from torch_model_injector.fixed_point import quantize

    rng = np.random.default_rng(0)
    x = rng.standard_normal((17, 33)).astype(np.float32) * 3
    for scale in ("per_row_absmax", "per_tensor_absmax"):
        q = sharedspec.QuantSpec("int8", "symmetric", scale)
        qt, st = quantize(torch.from_numpy(x), q)  # on the CPU: a true division
        qn, sn = sharedspec.quantize_array(x, q, rounding="div")
        assert np.array_equal(qt.numpy().astype(np.int64), qn.astype(np.int64))
        assert np.array_equal(st.numpy().reshape(-1), np.asarray(sn).reshape(-1))
