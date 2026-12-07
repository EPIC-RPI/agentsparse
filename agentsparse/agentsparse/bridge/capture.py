"""Load and validate a capture pair; slice one down to a smaller configuration.

A capture is ``<stem>.npz`` (arrays named by role) and ``<stem>.capture.json`` (the
manifest), contract ``bridge.md``. :func:`load` accepts the manifest, the ``.npz``, the
common stem, or a directory holding exactly one capture, and checks the pair against the
contract's format before anything uses it: every array the manifest lists is in the
``.npz`` with that shape and dtype (and nothing else is), per-sample arrays have
``samples`` rows, the integer arrays are integers, and ``selected`` holds ascending
in-range column indices.

Format 2 (2026-11-24) adds one optional array, ``input_inverse``: under the linear law
``vllm`` the reciprocal ``fl32(qmax / absmax)`` the input codes were made with, one per
sample, which a per-tensor ``input_scale`` does not give back exactly. Format 1 captures
(without it) still read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import BridgeError

FORMAT = 2  # what this package writes
FORMATS = (1, 2)  # what it reads: 2 adds the optional input_inverse
MANIFEST_SUFFIX = ".capture.json"
REQUIRED = ("format", "model", "module", "arrays", "samples")

# Roles of the contract's arrays: which axis is the sample (token) axis, which is the
# weight-row (output feature) axis, and which is the input-feature (column) axis.
PER_SAMPLE = ("input", "output", "position", "selected", "input_int", "input_scale",
              "output_int", "input_inverse")
ROW_AXIS = {"weight": 0, "bias": 0, "weight_int": 0, "weight_scale": 0, "output": 1,
            "output_int": 1}
COLUMN_AXIS = {"input": 1, "input_int": 1, "weight": 1, "weight_int": 1}
INTEGER = ("input_int", "weight_int", "output_int", "selected", "position")
FLOAT = ("input", "weight", "bias", "output", "input_scale", "weight_scale", "input_inverse")


@dataclass
class Capture:
    """One loaded, validated capture. ``arrays`` maps role -> array."""

    stem: Path
    manifest: dict[str, Any]
    arrays: dict[str, np.ndarray] = field(repr=False)

    @property
    def name(self) -> str:
        return self.stem.name

    @property
    def samples(self) -> int:
        return int(self.arrays["input"].shape[0])

    @property
    def n_in(self) -> int:
        return int(self.arrays["input"].shape[1])

    @property
    def rows(self) -> int | None:
        w = self.arrays.get("weight", self.arrays.get("weight_int"))
        return None if w is None else int(w.shape[0])

    @property
    def policy(self) -> dict[str, Any] | None:
        return self.manifest.get("policy")

    @property
    def manifest_path(self) -> Path:
        return self.stem.with_name(self.stem.name + MANIFEST_SUFFIX)

    @property
    def npz_path(self) -> Path:
        return self.stem.with_name(self.stem.name + ".npz")

    def has(self, *names: str) -> bool:
        return all(n in self.arrays for n in names)


def find(path: str | Path) -> Path:
    """The stem of the capture at ``path`` (manifest, ``.npz``, stem or directory)."""
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob(f"*{MANIFEST_SUFFIX}"))
        if len(found) != 1:
            names = [f.name[: -len(MANIFEST_SUFFIX)] for f in found]
            raise BridgeError(
                f"{p}: {'no capture' if not found else f'{len(found)} captures {names}'}; "
                "name one capture (its stem, .npz or .capture.json)"
            )
        p = found[0]
    name = p.name
    if name.endswith(MANIFEST_SUFFIX):
        stem = p.with_name(name[: -len(MANIFEST_SUFFIX)])
    elif name.endswith(".npz"):
        stem = p.with_name(name[: -len(".npz")])
    else:
        stem = p
    for need in (stem.with_name(stem.name + MANIFEST_SUFFIX), stem.with_name(stem.name + ".npz")):
        if not need.is_file():
            raise BridgeError(f"capture {stem}: {need.name} not found (a capture is a pair "
                              f"<name>.npz + <name>{MANIFEST_SUFFIX})")
    return stem


def load(path: str | Path) -> Capture:
    """Load and validate the capture at ``path``."""
    stem = find(path)
    mpath = stem.with_name(stem.name + MANIFEST_SUFFIX)
    try:
        manifest = json.loads(mpath.read_text())
    except json.JSONDecodeError as exc:
        raise BridgeError(f"{mpath}: not JSON ({exc.msg})") from exc
    with np.load(stem.with_name(stem.name + ".npz"), allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    cap = Capture(stem=stem, manifest=manifest, arrays=arrays)
    problems = validate(manifest, arrays)
    if problems:
        raise BridgeError(f"capture {stem}: " + "; ".join(problems))
    return cap


def validate(manifest: Any, arrays: dict[str, np.ndarray]) -> list[str]:
    """Every way the pair departs from the contract's format (empty when it conforms)."""
    if not isinstance(manifest, dict):
        return ["manifest is not a JSON object"]
    out = [f"manifest lacks {k!r}" for k in REQUIRED if k not in manifest]
    if out:
        return out
    if manifest["format"] not in FORMATS:
        return [f"manifest format {manifest['format']!r} unsupported (this reader: "
                f"{', '.join(map(str, FORMATS))})"]
    listed = manifest["arrays"]
    if not isinstance(listed, dict):
        return ["manifest 'arrays' must map names to {shape, dtype}"]
    missing = sorted(set(listed) - set(arrays))
    extra = sorted(set(arrays) - set(listed))
    if missing:
        out.append(f"arrays in the manifest but not the .npz: {missing}")
    if extra:
        out.append(f"arrays in the .npz but not the manifest: {extra}")
    for name in sorted(set(listed) & set(arrays)):
        want, got = listed[name], arrays[name]
        if list(want.get("shape", [])) != list(got.shape):
            out.append(f"{name}: shape {list(got.shape)} != manifest {want.get('shape')}")
        if str(want.get("dtype")) != str(got.dtype):
            out.append(f"{name}: dtype {got.dtype} != manifest {want.get('dtype')}")
    if "input" not in arrays:
        out.append("no 'input' array")
        return out
    x = arrays["input"]
    if x.ndim != 2:
        return [*out, f"input must be (samples, features), got shape {list(x.shape)}"]
    samples, n_in = x.shape
    if manifest["samples"] != samples:
        out.append(f"manifest samples {manifest['samples']} != input rows {samples}")
    for name in PER_SAMPLE:
        if name in arrays and arrays[name].shape[:1] != (samples,):
            out.append(f"{name}: {arrays[name].shape[0]} rows, expected {samples} (samples)")
    for name, axis in COLUMN_AXIS.items():
        if name in arrays and (arrays[name].ndim < 2 or arrays[name].shape[axis] != n_in):
            out.append(f"{name}: shape {list(arrays[name].shape)} does not have {n_in} columns")
    rows = {arrays[n].shape[a] for n, a in ROW_AXIS.items()
            if n in arrays and arrays[n].ndim > a}
    if len(rows) > 1:
        out.append(f"weight-row arrays disagree on the row count: {sorted(rows)}")
    for name in INTEGER:
        if name in arrays and not np.issubdtype(arrays[name].dtype, np.integer):
            out.append(f"{name}: must be an integer array, got {arrays[name].dtype}")
    for name in FLOAT:
        if name in arrays and not np.issubdtype(arrays[name].dtype, np.floating):
            out.append(f"{name}: must be a float array, got {arrays[name].dtype}")
    sel = arrays.get("selected")
    if sel is not None and np.issubdtype(sel.dtype, np.integer):
        if sel.ndim != 2:
            out.append(f"selected: must be (samples, k), got {list(sel.shape)}")
        elif sel.size:
            if sel.min() < 0 or sel.max() >= n_in:
                out.append(f"selected: indices outside [0, {n_in})")
            elif sel.shape[1] > 1 and not np.all(np.diff(sel, axis=1) > 0):
                row = int(np.argmax(~np.all(np.diff(sel, axis=1) > 0, axis=1)))
                out.append(f"selected: row {row} is not strictly ascending")
    return out


def slice_capture(cap: Capture, out: str | Path, *, columns: int, rows: int | None = None,
                  name: str | None = None) -> Path:
    """Write a smaller capture: the first ``columns`` input features (and weight columns)
    and the first ``rows`` weight rows. Returns the new stem.

    The float arrays are sliced; the integer arrays are *not* carried over, because the
    per-row scale of a shorter vector differs, so :func:`agentsparse.bridge.quantize`
    recomputes them from the study's spec. ``output``, ``output_int`` and policy extras
    (``selected``) depend on every column and on the policy's ``k``, so they are dropped
    and ``policy`` is set to null: a slice has no policy reference, and an agreement check
    on it reports that instead of passing. The manifest records the slice under
    ``derived``.
    """
    if not 0 < columns <= cap.n_in:
        raise BridgeError(f"columns must be in 1..{cap.n_in}, got {columns}")
    if rows is not None and (cap.rows is None or not 0 < rows <= cap.rows):
        raise BridgeError(f"rows must be in 1..{cap.rows}, got {rows}")
    keep: dict[str, np.ndarray] = {"input": cap.arrays["input"][:, :columns]}
    if "weight" in cap.arrays:
        keep["weight"] = cap.arrays["weight"][:rows, :columns]
    if "bias" in cap.arrays:
        keep["bias"] = cap.arrays["bias"][:rows]
    if "position" in cap.arrays:
        keep["position"] = cap.arrays["position"]
    keep = {k: np.ascontiguousarray(v) for k, v in keep.items()}
    tag = f"in{columns}" + (f"_rows{rows}" if rows is not None else "")
    stem = Path(out) / (name or f"{cap.name}.{tag}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stem.with_name(stem.name + ".npz"), **keep)
    manifest = {k: v for k, v in cap.manifest.items() if k not in ("spec", "arrays")}
    manifest["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                          for k, v in keep.items()}
    manifest["policy"] = None
    if "weight" in keep:
        manifest["weight_rows"] = {"start": 0, "count": int(keep["weight"].shape[0])}
    manifest["derived"] = {
        "from": str(cap.manifest_path),
        "tool": "agentsparse.bridge.slice_capture",
        "columns": [0, columns],
        "rows": [0, int(keep["weight"].shape[0])] if "weight" in keep else None,
        "dropped": sorted(set(cap.arrays) - set(keep)),
        "original_policy": cap.policy,
        "note": "first columns/rows of the original; integer arrays are recomputed from the "
                "spec (a shorter row has its own scale); outputs and policy extras dropped",
    }
    stem.with_name(stem.name + MANIFEST_SUFFIX).write_text(json.dumps(manifest, indent=2) + "\n")
    return stem
