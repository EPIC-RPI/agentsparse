"""Replay a capture's quantized vectors in golden tests and testbenches.

``asp regress --replay PATH`` (or ``ASP_REPLAY=PATH``) names the capture;
``--replay-vectors N`` / ``ASP_REPLAY_VECTORS`` sub-samples it to ``N`` vectors chosen
without replacement by a seeded generator (``--replay-seed S`` / ``ASP_REPLAY_SEED``,
default 0), kept in capture order. The environment carries the request to every golden
test, testbench and agreement process the driver starts, so all of them see the same
vectors. Function records of a replay run carry ``workload`` naming the capture, the
vector count and the seed (:class:`ReplayRecorder`).

The integers replayed are the capture's own ``input_int`` / ``weight_int`` when it has
them, after :func:`agentsparse.bridge.check` has shown that the study spec reproduces them
bit for bit; otherwise they are computed from the float arrays with
:func:`agentsparse.bridge.quantize` and the study spec.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from agentsparse.flow.records import Recorder

from .capture import PER_SAMPLE, ROW_AXIS, Capture, find, load
from .errors import BridgeError
from .quant import check, quantize
from .spec import check_spec
from .spec import spec as study_spec

if TYPE_CHECKING:  # an annotation only: importing it loads the injector's parser, and
    # every `asp regress` imports this module (flow.regress._recorder), replay or not
    from .spec import Spec

ENV = "ASP_REPLAY"
ENV_VECTORS = "ASP_REPLAY_VECTORS"
ENV_SEED = "ASP_REPLAY_SEED"


@dataclass(frozen=True)
class Request:
    """What the driver asked to replay."""

    path: str
    vectors: int | None = None
    seed: int = 0

    def env(self) -> dict[str, str]:
        out = {ENV: self.path, ENV_SEED: str(self.seed)}
        if self.vectors is not None:
            out[ENV_VECTORS] = str(self.vectors)
        return out


def request(environ: dict[str, str] | None = None) -> Request | None:
    """The replay request in the environment, or ``None``."""
    env = os.environ if environ is None else environ
    path = env.get(ENV, "").strip()
    if not path:
        return None
    try:
        vectors = int(env[ENV_VECTORS]) if env.get(ENV_VECTORS, "").strip() else None
        seed = int(env.get(ENV_SEED, "0") or 0)
    except ValueError as exc:
        raise BridgeError(f"{ENV_VECTORS} / {ENV_SEED} must be integers: {exc}") from exc
    if vectors is not None and vectors < 1:
        raise BridgeError(f"{ENV_VECTORS} must be positive, got {vectors}")
    return Request(path=_resolve(path), vectors=vectors, seed=seed)


def _resolve(path: str) -> str:
    """A relative ``ASP_REPLAY`` is taken against the working directory, else the study
    root (testbenches run in ``build/<point>/sim/<module>/``)."""
    p = Path(path)
    if p.is_absolute() or p.exists() or Path(path + ".capture.json").exists():
        return str(p.resolve()) if p.exists() else path
    from agentsparse import study as study_mod

    try:
        root = study_mod.find_root()
    except study_mod.StudyError:
        return path
    return str(root / p)


def choose(samples: int, vectors: int | None, seed: int) -> np.ndarray:
    """Indices of the replayed samples: all of them, or ``vectors`` drawn without
    replacement with ``numpy.random.default_rng(seed)``, sorted."""
    if vectors is None or vectors >= samples:
        return np.arange(samples)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(samples, size=vectors, replace=False))


def workload(manifest: dict[str, Any], name: str, n: int, seed: int | None) -> str:
    """The record ``workload`` of a replay: model, capture name, vectors (and seed when
    sub-sampled)."""
    tag = f"{manifest.get('model', 'model')}:{name}:{n}vec"
    return tag if seed is None else f"{tag}:seed{seed}"


def describe(req: Request) -> dict[str, Any]:
    """Workload and note for a request, from the manifest alone (no array load)."""
    stem = find(req.path)
    manifest = json.loads(stem.with_name(stem.name + ".capture.json").read_text())
    samples = int(manifest.get("samples", 0))
    sub = req.vectors is not None and req.vectors < samples
    n = req.vectors if sub else samples
    return {"workload": workload(manifest, stem.name, n, req.seed if sub else None),
            "note": f"replay of capture {stem.name}: {n} of {samples} vectors"
                    + (f" (seed {req.seed})" if sub else ""),
            "stem": str(stem)}


@dataclass
class Replay:
    """Quantized vectors of one capture, sub-sampled. ``arrays`` holds the per-sample
    arrays restricted to ``indices`` and the shared ones (weights) whole."""

    capture: Capture
    indices: np.ndarray
    arrays: dict[str, np.ndarray] = field(repr=False)
    workload: str
    seed: int | None
    quant: dict[str, Any] = field(default_factory=dict)
    spec_problems: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    def __contains__(self, name: object) -> bool:
        return name in self.arrays

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """One dict per vector: every per-sample array's row, plus ``index`` (the row in
        the capture)."""
        per = [n for n in self.arrays if n in PER_SAMPLE]
        for i, idx in enumerate(self.indices):
            yield {"index": int(idx), **{n: self.arrays[n][i] for n in per}}

    @property
    def name(self) -> str:
        return self.capture.name

    def restrict_rows(self, rows: int) -> Replay:
        """The same replay with only the first ``rows`` weight rows (and output columns)."""
        have = self.capture.rows
        if have is None or not 0 < rows <= have:
            raise BridgeError(f"capture {self.name} has {have} weight rows; {rows} requested")
        arrays = {}
        for n, a in self.arrays.items():
            axis = ROW_AXIS.get(n)
            arrays[n] = a if axis is None or a.ndim <= axis or a.shape[axis] == 1 else (
                a[:rows] if axis == 0 else a[:, :rows])
        return Replay(self.capture, self.indices, arrays, self.workload, self.seed,
                      self.quant, self.spec_problems)


def open_replay(path: str | Path | None = None, *, vectors: int | None = None,
                seed: int | None = None, spec: Spec | None | str = "study",
                rows: int | None = None, scale_rounding: str | None = None,
                params: dict[str, Any] | None = None) -> Replay:
    """Load, check and quantize a capture for replay. Without ``path`` the request comes
    from the environment (``ASP_REPLAY``...). ``spec="study"`` reads the enclosing study's
    spec.json (``None`` when there is none); ``rows`` keeps the first weight rows.
    ``params``: the effective parameters of the point being run; the capture spec's shared
    parameters are compared with them instead of with spec.json (``spec_problems``)."""
    req = request() if path is None else Request(str(path), vectors, seed or 0)
    if req is None:
        raise BridgeError(f"no capture to replay: pass --replay PATH or set {ENV}")
    if path is None:
        vectors, seed = req.vectors, req.seed
    if isinstance(spec, str):
        try:
            spec = study_spec()
        except ValueError:  # no study above the working directory
            spec = None
    cap = load(req.path)
    arrays = dict(cap.arrays)
    quant: dict[str, Any] = {"source": "capture", "checked": [], "rounding": None}
    problems: list[str] = []
    if spec is not None:
        # policy and shared params vs the point (a --set may override spec.json); the
        # strict whole-study comparison is `asp bridge check`
        problems = check_spec(cap, spec, policy=False, params=params)
        fatal = [p for p in problems if p.startswith(("quant.", "arithmetic.", "numerics"))]
        if fatal:
            raise BridgeError(f"capture {cap.name} was taken under a different numerics spec: "
                              + "; ".join(fatal))
    if cap.has("input_int"):
        if spec is not None and spec.fixed_point:
            quant.update(check(cap, spec, scale_rounding=scale_rounding))
        else:
            quant["note"] = "capture integers used unchecked (no spec with quant)"
    else:
        if spec is None or not spec.fixed_point:
            raise BridgeError(f"capture {cap.name} has no input_int and there is no spec.json "
                              "with 'quant' to quantize it")
        arrays.update(quantize(cap.arrays, spec, scale_rounding=scale_rounding or "div"))
        quant = {"source": "quantize", "rounding": scale_rounding or "div",
                 "checked": []}
    idx = choose(cap.samples, vectors, req.seed)
    sub = len(idx) < cap.samples
    for n in list(arrays):
        if n in PER_SAMPLE:
            arrays[n] = arrays[n][idx]
    rp = Replay(cap, idx, arrays, workload(cap.manifest, cap.name, len(idx),
                                           req.seed if sub else None),
                req.seed if sub else None, quant, problems)
    return rp.restrict_rows(rows) if rows is not None else rp


class ReplayRecorder(Recorder):
    """A :class:`~agentsparse.flow.records.Recorder` whose ``function`` records name the
    replayed capture as their ``workload`` (cost records do not depend on the data)."""

    def __init__(self, root: Path, params: dict[str, Any], *, workload: str, note: str,
                 enabled: bool = True, **labels: Any) -> None:
        super().__init__(root, params, enabled=enabled, **labels)
        self.replay_workload = workload
        self.replay_note = note

    def workload(self, link: str) -> str | None:
        return self.replay_workload if link == "function" else None

    def extra_note(self, link: str) -> str:
        return self.replay_note if link == "function" else ""


def recorder(root: Path, params: dict[str, Any], *, enabled: bool = True,
             **labels: Any) -> Recorder:
    """The recorder of one regress run: a :class:`ReplayRecorder` when a replay is
    requested in the environment, else the plain one. ``labels``: ``role``, ``variant``,
    ``as_params``, ``as_note`` (:class:`~agentsparse.flow.records.Recorder`)."""
    req = request()
    if req is None:
        return Recorder(root, params, enabled=enabled, **labels)
    d = describe(req)
    return ReplayRecorder(root, params, workload=d["workload"], note=d["note"],
                          enabled=enabled, **labels)
