"""A unit's golden model in the model's forward path (``unit_model`` policy).

The fixed-point path models an arithmetic *cell*. A unit is more: what it selects, the
order it accumulates in, its accumulator width and saturation, its lanes and its tie rule.
``unit_model`` puts the study's golden model of the whole unit where the products are, and
streams the real quantized activations of every target through it.

**Golden-model interface** (a function in the study's ``model/``, imported as
``module:function`` with the same convention as a cell twin, bridge.md)::

    def matvec(x, w, **params):
        # x: int64 (rows, n_in), one quantized input vector per row (as the shared spec's
        #    'quant.input' produced it; a unit that sees one vector at a time is per_row)
        # w: int64 (n_out, n_in), the quantized weight rows ('quant.weight')
        # returns int64 (rows, n_out): the integers the unit writes back (before the
        # injector dequantizes them with the input and weight scales), or a dict with
        #   "out"       that array (required)
        #   "selected"  bool (rows, n_in): the inputs the unit used        (optional)
        #   "acc_hwm"   int64 (rows,): largest |partial accumulator|, exact (optional)
        #   "acc_bound" int64 (rows,): an upper bound on it                (optional)
        #   "saturated" int64 (rows,): saturation (or wrap) events         (optional)

``<function>_torch`` in the same module, when present, is the fast path: the same
signature on torch int64 tensors (on the model's device), returning torch tensors. Every
call, ``check_rows`` rows are recomputed by the NumPy function and the two must agree
bit for bit on ``out`` and on every extra both return, or the call raises. Without a
fast path (or with ``"fast": "numpy"``) every row streams through NumPy on the CPU, in
chunks of ``chunk_rows`` (default 64 for NumPy, 4096 for the torch path): the reference,
slow on a whole model; restrict ``include``.

**Spec**::

    {"policy": "unit_model", "include": ["*mlp.down_proj"],
     "config": {"model": "vector_matvec:matvec", "params": {"LANES": 16, "ACC_W": 24}}}

with a shared specification for the operands (``--spec spec.json``, ``quant`` with an
exact cell: the golden model owns the products). ``path`` is the directory put first on the
import path; by default the shared spec's directory and its ``model/`` (``spec.json`` sits
at the study root, the golden model in ``model/``). Shared-spec ``params`` whose names are
keyword parameters of the golden function fill it (a different value in ``params`` here is
an error: one source per parameter). The policy itself is the identity on the float path
and refuses to run there: a unit computes on integers.
"""

from __future__ import annotations

import importlib
import inspect
import secrets
import sys
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .opbackend import BACKENDS, BackendError, BackendLink, runtime_name
from .policy import Policy


def _err(message: str) -> Exception:
    """A ``SpecError`` (imported late: ``spec`` imports the policy registry, which imports
    this module)."""
    from .spec import SpecError

    return SpecError(message)


EXTRAS = ("selected", "acc_hwm", "acc_bound", "saturated")
FAST_MODES = ("auto", "torch", "numpy")
#: how the frames a runtime backend returns are checked: ``sample`` (``check_rows`` frames
#: per forward call against the NumPy golden model) or ``full`` (every word of every frame
#: against the in-process golden model)
CHECK_MODES = ("sample", "full")
#: mismatches kept per target with their positions and values (all are counted)
MISMATCH_LOG = 16

_PROCESS_SEED: int | None = None


def process_seed() -> int:
    """The check seed of this process (one ``tmi`` run), drawn once at first use when no
    ``check_seed`` is given: every target derives its sampling generator from it and its
    own name, so a rerun samples other positions and the document says which."""
    global _PROCESS_SEED
    if _PROCESS_SEED is None:
        _PROCESS_SEED = secrets.randbits(32)
    return _PROCESS_SEED


def _search_dirs(path: str | None, spec_path: str | None) -> list[Path]:
    dirs: list[Path] = []
    if path:
        p = Path(path).expanduser().resolve()
        dirs += [p / "model", p] if (p / "model").is_dir() else [p]
    elif spec_path:
        root = Path(spec_path).resolve().parent
        dirs += [root / "model", root] if (root / "model").is_dir() else [root]
    return dirs


def load_unit(
    name: str, dirs: list[Path]
) -> tuple[Callable[..., Any], Callable[..., Any] | None, str]:
    """Import ``module:function`` (``dirs`` first on ``sys.path``); returns the NumPy
    function, ``<function>_torch`` or None, and the module's file."""
    mod_name, sep, fn_name = name.partition(":")
    if not sep or not mod_name or not fn_name:
        raise _err(f"unit_model: model {name!r} must be 'module:function'")
    for d in reversed(dirs):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    try:
        module = importlib.import_module(mod_name)
    except ImportError as e:
        raise _err(
            f"unit_model: cannot import {mod_name!r} (searched {[str(d) for d in dirs]} first): {e}"
        ) from None
    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise _err(f"unit_model: {mod_name} has no callable {fn_name!r}")
    fast = getattr(module, f"{fn_name}_torch", None)
    return fn, fast if callable(fast) else None, str(getattr(module, "__file__", mod_name))


def _keywords(fn: Callable[..., Any]) -> set[str] | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return {n for n in list(sig.parameters)[2:]}


def _as_result(value: Any, rows: int, n_out: int, where: str) -> dict[str, Any]:
    res = dict(value) if isinstance(value, dict) else {"out": value}
    if "out" not in res:
        raise _err(f"{where}: a dict result needs 'out'")
    unknown = set(res) - {"out", *EXTRAS}
    if unknown:
        raise _err(f"{where}: unknown result keys {sorted(unknown)} (known: out, {EXTRAS})")
    out = res["out"]
    if tuple(out.shape) != (rows, n_out):
        raise _err(f"{where}: 'out' has shape {tuple(out.shape)}, expected {(rows, n_out)}")
    return res


def _to_torch(res: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in res.items():
        if v is None:
            continue
        t = v if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v))
        if k == "selected":
            t = t.bool()
        else:
            if t.is_floating_point() and not torch.equal(t, t.round()):
                raise _err(f"unit_model: '{k}' must hold integers")
            t = t.long()
        out[k] = t.to(device)
    return out


class UnitRunner:
    """Streams one target's quantized inputs through the golden model (``fx.unit``)."""

    def __init__(self, policy: UnitModel, fx: Any) -> None:
        self.policy = policy
        dirs = _search_dirs(policy.path, fx.spec.path)
        self.fn, fast, self.source = load_unit(policy.model, dirs)
        if policy.fast == "torch" and fast is None:
            raise _err(
                f"unit_model: fast='torch' but {policy.model} has no "
                f"{policy.model.partition(':')[2]}_torch"
            )
        self.fast = None if policy.fast == "numpy" else fast
        self.params = self._params(fx.spec.params)
        self.n_out = fx.out_features
        self.rows = 0
        self.calls = 0
        self.checked_rows = 0
        self.numpy_s = 0.0
        self.torch_s = 0.0
        self.last_extras: dict[str, torch.Tensor] = {}
        self._w_np: np.ndarray | None = None
        self._w_t: dict[str, torch.Tensor] = {}
        self.name = fx.name or "target"
        #: the seed of every sampled position of this target (``check_seed``, else the
        #: process's): the fast-path check rows and the backend's checked or sent frames
        self.check_seed = policy.check_seed if policy.check_seed is not None else process_seed()
        tag = zlib.crc32(self.name.encode())
        self._rng = np.random.default_rng([self.check_seed, tag, 0])
        #: the runtime session link (``opbackend.BackendLink``) unless the in-process golden
        self.link: BackendLink | None = None
        self._brng = np.random.default_rng([self.check_seed, tag, 1])
        if runtime_name(policy.backend, policy.backend_options) is not None:
            counters = policy.counters_every
            if counters is None:
                counters = 1 if policy.backend == "card" else 0
            self.link = BackendLink(
                backend=policy.backend,
                unit=policy.model,
                params=self.params,
                options=policy.backend_options,
                layer=self.name,
                w_int=fx.w_int.cpu().numpy(),
                x_qmax=fx.qin.qmax,
                w_qmax=fx.qw.qmax,
                cfg=policy.backend_cfg,
                counters_every=counters,
            )
            self.link.check_mode = policy.check
            self.link.check_seed = self.check_seed
            self.link.check_seed_given = policy.check_seed is not None

    def _params(self, shared: dict[str, Any]) -> dict[str, Any]:
        params = dict(self.policy.params)
        accepted = _keywords(self.fn)
        for key, value in (shared or {}).items():
            if accepted is None or key not in accepted:
                continue  # with **kwargs, only what the policy names is passed
            if key in params and params[key] != value:
                raise _err(
                    f"unit_model: params {key}={params[key]!r} disagrees with the shared "
                    f"spec's {key}={value!r}; set it in one place"
                )
            params[key] = value
        if accepted is not None:
            extra = set(params) - accepted
            if extra:
                raise _err(
                    f"unit_model: {self.policy.model} takes no parameter(s) {sorted(extra)} "
                    f"(it takes {sorted(accepted)})"
                )
        return params

    def _numpy(self, x: np.ndarray, w: np.ndarray) -> dict[str, Any]:
        t = time.perf_counter()
        res = _as_result(self.fn(x, w, **self.params), x.shape[0], self.n_out, self.policy.model)
        self.numpy_s += time.perf_counter() - t
        return res

    def run(self, fx: Any, q: torch.Tensor) -> torch.Tensor:
        """Integer results ``(rows, n_out)`` as float64 (the fixed-point path's ``acc``)."""
        rows = q.shape[0]
        if self.link is not None:
            acc = self._through_backend(fx, q)
        else:
            acc = self._in_process(fx, q.long())
        self.rows += rows
        self.calls += 1
        self.policy._account(self, rows)
        return acc.double()

    def _in_process(self, fx: Any, qi: torch.Tensor) -> torch.Tensor:
        """The golden model in this process (fast path checked against NumPy)."""
        dev = qi.device
        rows = qi.shape[0]
        chunk = self.policy.chunk_rows or (4096 if self.fast is not None else 64)
        outs: list[torch.Tensor] = []
        extras: dict[str, list[torch.Tensor]] = {}
        if self.fast is not None:
            key = str(dev)
            if key not in self._w_t:
                self._w_t[key] = fx.w_int.to(dev).long()
            w = self._w_t[key]
            t = time.perf_counter()
            for lo in range(0, rows, chunk):
                xc = qi[lo : lo + chunk]
                res = _as_result(
                    self.fast(xc, w, **self.params), xc.shape[0], self.n_out, self.policy.model
                )
                res = _to_torch(res, dev)
                outs.append(res.pop("out"))
                for k, v in res.items():
                    extras.setdefault(k, []).append(v)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            self.torch_s += time.perf_counter() - t
        else:
            if self._w_np is None:
                self._w_np = fx.w_int.cpu().numpy().astype(np.int64)
            xn = qi.cpu().numpy()
            for lo in range(0, rows, chunk):
                res = _to_torch(self._numpy(xn[lo : lo + chunk], self._w_np), dev)
                outs.append(res.pop("out"))
                for k, v in res.items():
                    extras.setdefault(k, []).append(v)
        acc = torch.cat(outs) if outs else torch.zeros(0, self.n_out, dtype=torch.long, device=dev)
        self.last_extras = {k: torch.cat(v) for k, v in extras.items()}
        if self.fast is not None and self.policy.check_rows and rows:
            self._check(fx, qi, acc)
        return acc

    def _through_backend(self, fx: Any, q: torch.Tensor) -> torch.Tensor:
        """The rows as frames through the runtime session, ``frames_per_call`` per call,
        reassembled in order. Every call is validated (integer array of the right shape,
        else ``BackendError``).

        Checks (``check``): ``sample`` recomputes ``check_rows`` frames per forward call
        with the NumPy golden model and raises at a mismatch, naming layer, forward call,
        backend call, row and output; with ``sample_frames`` only that many frames go to
        the backend, the others come from the in-process golden model and every backend
        frame is compared with it. ``full`` computes every row with the in-process golden
        model (its torch path, itself checked against NumPy on ``check_rows`` rows) and
        compares every word of every frame the backend returned, on the integers, before
        any dequantization or rounding. It never stops the run: mismatching words and
        frames are counted, the first ``MISMATCH_LOG`` per target are kept with their
        positions and both values, and the model goes on with the backend's integers."""
        link = self.link
        assert link is not None
        rows = q.shape[0]
        link.rows += int(rows)  # every row the model needs, sent or not (sample_frames)
        dev = q.device
        forward = self.calls
        t = time.perf_counter()
        sample = self.policy.sample_frames
        full = self.policy.check == "full"
        idx: np.ndarray | None = None
        golden: torch.Tensor | None = None
        if (sample is not None and sample < rows) or full:
            tg = time.perf_counter()
            golden = self._in_process(fx, q.long())  # sets last_extras, checks its fast path
            link.check_s += time.perf_counter() - tg  # golden work is checking, not prep
            t += time.perf_counter() - tg
            if sample is not None and sample < rows:
                idx = np.sort(self._brng.choice(rows, sample, replace=False))
            else:
                self.last_extras = {}  # every integer is the backend's; extras are not
        else:
            self.last_extras = {}  # extras do not come back through the runtime
        xt = q.to(torch.int8 if link.xdtype == np.int8 else torch.int16)
        if idx is not None:
            xt = xt[torch.from_numpy(idx).to(dev)]
        x = np.ascontiguousarray(xt.cpu().numpy())
        link.host_prep_s += time.perf_counter() - t
        fpc = self.policy.frames_per_call or max(1, x.shape[0])
        link.call_mask = []  # this forward call's frames simulated (sim, fastsim)
        outs = [
            link.call(x[lo : lo + fpc], forward, j)
            for j, lo in enumerate(range(0, x.shape[0], fpc))
        ]
        t = time.perf_counter()
        y = np.concatenate(outs) if outs else np.zeros((0, self.n_out), dtype=np.int64)
        yt = torch.from_numpy(y).to(dev)
        link.host_prep_s += time.perf_counter() - t
        t = time.perf_counter()
        sent_rows = np.arange(rows) if idx is None else idx
        if golden is not None and idx is None:  # full check: every frame was sent
            self._compare(yt, golden, sent_rows, forward, fpc, "the in-process golden model")
            acc = yt
        elif golden is not None:
            ti = torch.from_numpy(idx).to(dev)
            self._compare(yt, golden[ti], sent_rows, forward, fpc, "the in-process golden model")
            acc = golden.clone()
            acc[ti] = yt
        else:
            acc = yt
            n_check = min(self.policy.check_rows, x.shape[0])
            if n_check:
                pos = np.sort(self._brng.choice(x.shape[0], n_check, replace=False))
                if self._w_np is None:
                    self._w_np = fx.w_int.cpu().numpy().astype(np.int64)
                ref = self._numpy(x[pos].astype(np.int64), self._w_np)["out"]
                self._compare(torch.from_numpy(y[pos]), torch.from_numpy(np.asarray(ref)).long(),
                              sent_rows[pos], forward, fpc, "the NumPy golden model", pos)
        link.check_s += time.perf_counter() - t
        return acc

    def _compare(
        self,
        got: torch.Tensor,
        ref: torch.Tensor,
        rows: np.ndarray,
        forward: int,
        fpc: int,
        what: str,
        pos: np.ndarray | None = None,
    ) -> None:
        """Compare every word of ``got`` (the backend's frames) with ``ref`` (same shape,
        any device: compared on ``got``'s), count frames and words compared and
        mismatched, keep the first mismatches; raise at a mismatch unless ``check`` is
        ``full``. ``rows`` are the frames' rows in the forward call, ``pos`` their
        positions among the frames sent (default: ``0..``)."""
        link = self.link
        assert link is not None
        ne = got != ref.to(got.device)
        frames, words = int(got.shape[0]), int(got.numel())
        if link.frames_simulated is not None:  # only frames the simulation ran count as
            # checked against the backend (the others are the runtime's golden bytes)
            mask = np.asarray(link.call_mask, dtype=bool)
            sel = mask if pos is None else mask[np.asarray(pos)]
            frames, words = int(sel.sum()), int(sel.sum()) * int(got.shape[1])
        link.frames_checked += frames
        link.words_checked += words
        bad_frames = torch.nonzero(ne.any(dim=1)).flatten()
        if not bad_frames.numel():
            return
        n_bad = int(bad_frames.numel())
        link.mismatches += n_bad
        link.words_mismatched += int(ne.sum())
        # positions of the first mismatching words (only the first frames are searched)
        bad = torch.nonzero(ne[bad_frames[:MISMATCH_LOG]]).cpu()
        bad[:, 0] = bad_frames[:MISMATCH_LOG].cpu()[bad[:, 0]]
        first: list[dict[str, Any]] = []
        for i, c in bad[: max(1, MISMATCH_LOG - len(link.first_mismatches))].tolist():
            p = i if pos is None else int(pos[i])  # position among the frames sent
            g, r = int(got[i, c]), int(ref[i, c])
            first.append({"layer": self.name, "forward_call": forward, "backend_call": p // fpc,
                          "frame": p % fpc, "row": int(rows[i]), "output": int(c),
                          "backend": g, "golden": r, "diff": g - r})
        if self.policy.check != "full":
            e = first[0]
            raise BackendError(
                f"unit_model {self.policy.model} on {self.name}: the {link.backend} backend "
                f"disagrees with {what} at forward call {forward}, backend call "
                f"{e['backend_call']}, row {e['row']}, output {e['output']}: {e['backend']} != "
                f"{e['golden']} ({link.mismatches} mismatching frame(s) of {frames} compared)"
            )
        if not link.first_mismatches:
            e = first[0]
            print(f"warning: unit_model on {self.name}: the {link.backend} backend disagrees "
                  f"with {what} at forward call {forward}, backend call {e['backend_call']}, "
                  f"frame {e['frame']} (row {e['row']}), output {e['output']}: {e['backend']} "
                  f"!= {e['golden']}; the run goes on (check 'full' counts every mismatch)",
                  file=sys.stderr, flush=True)
        link.first_mismatches.extend(first[: MISMATCH_LOG - len(link.first_mismatches)])

    def _check(self, fx: Any, qi: torch.Tensor, acc: torch.Tensor) -> None:
        if self._w_np is None:
            self._w_np = fx.w_int.cpu().numpy().astype(np.int64)
        idx = np.sort(
            self._rng.choice(qi.shape[0], min(self.policy.check_rows, qi.shape[0]), replace=False)
        )
        ti = torch.from_numpy(idx).to(qi.device)
        ref = _to_torch(self._numpy(qi[ti].cpu().numpy(), self._w_np), torch.device("cpu"))
        got = {"out": acc[ti].cpu(), **{k: v[ti].cpu() for k, v in self.last_extras.items()}}
        for key in sorted(set(ref) & set(got)):
            if not torch.equal(ref[key], got[key]):
                bad = torch.nonzero(ref[key] != got[key])[0].tolist()
                raise RuntimeError(
                    f"unit_model {self.policy.model} on {fx.name or 'target'}: the torch fast "
                    f"path disagrees with the NumPy golden model on '{key}' at "
                    f"row {int(idx[bad[0]])}{', column ' + str(bad[1]) if len(bad) > 1 else ''}"
                )
        self.checked_rows += len(idx)

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.policy.model,
            "source": self.source,
            "params": self.params,
            "path": "torch" if self.fast is not None else "numpy",
            "rows": self.rows,
            "calls": self.calls,
            "checked_rows": self.checked_rows,
            "check_seed": self.check_seed,
            "torch_s": round(self.torch_s, 3),
            "numpy_s": round(self.numpy_s, 3),
            **({"backend": self.link.describe()} if self.link is not None else {}),
        }

    def close(self) -> None:
        """Release the runtime session (the last target of a run closes it)."""
        if self.link is not None:
            self.link.close()


class UnitModel(Policy):
    """A unit's golden model (``model``: ``module:function``) computes the target on the
    fixed-point path: selection, accumulation, saturation as the unit does them. Needs a
    shared spec with ``quant`` (``--spec spec.json``). ``params`` are the golden model's
    keyword parameters; ``fast`` auto/torch/numpy picks ``<function>_torch`` or the NumPy
    function; ``check_rows`` rows per call are checked against NumPy; ``chunk_rows``
    bounds the rows per golden-model call. On a runtime backend, ``check`` ``sample``
    (default) or ``full`` (every word of every frame against the in-process golden model,
    ``UnitRunner._through_backend``); ``check_seed`` fixes the sampled positions (default:
    a seed drawn per process and recorded)."""

    name = "unit_model"
    summable_stats = ("rows", "saturated", "checked_rows")
    #: worst cases per target: the summary reports their maximum over targets
    max_stats = ("acc_hwm_max", "acc_bound_max")
    headline_stats = ("selected_density", "saturated", "acc_hwm_max")
    #: what an accuracy record of a unit run carries besides the task metrics
    record_stats = {"selected_density": "fraction", "saturated": "count",
                    "acc_hwm_max": "1", "acc_bound_max": "1", "checked_rows": "count"}

    def __init__(
        self,
        model: str,
        params: dict[str, Any] | None = None,
        path: str | None = None,
        fast: str = "auto",
        check_rows: int = 2,
        chunk_rows: int | None = None,
        backend: str = "golden",
        backend_options: dict[str, Any] | None = None,
        backend_cfg: dict[str, Any] | None = None,
        frames_per_call: int | None = None,
        sample_frames: int | None = None,
        counters_every: int | None = None,
        check: str = "sample",
        check_seed: int | None = None,
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        for key, value in (("backend_options", backend_options), ("backend_cfg", backend_cfg)):
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
        for key, value in (("frames_per_call", frames_per_call), ("sample_frames", sample_frames)):
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{key} must be a positive integer")
        bad_counters = not isinstance(counters_every, int) or counters_every < 0
        if counters_every is not None and bad_counters:
            raise ValueError("counters_every must be a non-negative integer")
        if check not in CHECK_MODES:
            raise ValueError(f"check must be one of {CHECK_MODES}, got {check!r}")
        bad_seed = isinstance(check_seed, bool) or not isinstance(check_seed, int) or check_seed < 0
        if check_seed is not None and bad_seed:
            raise ValueError("check_seed must be a non-negative integer")
        uses_session = runtime_name(backend, backend_options or {}) is not None
        session_only = backend_cfg or frames_per_call or sample_frames or counters_every
        if not uses_session and (session_only or check != "sample"):
            raise ValueError(
                "backend_cfg, frames_per_call, sample_frames, counters_every and check apply "
                "to a backend that runs through a runtime session (fake, sim, card)"
            )
        if not isinstance(model, str) or ":" not in model:
            raise ValueError(f"model must be 'module:function', got {model!r}")
        if params is not None and not isinstance(params, dict):
            raise ValueError("params must be an object of the golden model's keyword arguments")
        if fast not in FAST_MODES:
            raise ValueError(f"fast must be one of {FAST_MODES}, got {fast!r}")
        if not isinstance(check_rows, int) or check_rows < 0:
            raise ValueError("check_rows must be a non-negative integer")
        if chunk_rows is not None and (not isinstance(chunk_rows, int) or chunk_rows < 1):
            raise ValueError("chunk_rows must be a positive integer")
        config: dict[str, Any] = {"model": model}
        if params:
            config["params"] = dict(params)
        if path is not None:
            config["path"] = path
        if fast != "auto":
            config["fast"] = fast
        if check_rows != 2:
            config["check_rows"] = check_rows
        if chunk_rows is not None:
            config["chunk_rows"] = chunk_rows
        # Only what differs from the in-process golden default is recorded, so the
        # labels and variants of golden runs stay what they were.
        if backend != "golden":
            config["backend"] = backend
        for key, value in (
            ("backend_options", backend_options),
            ("backend_cfg", backend_cfg),
            ("frames_per_call", frames_per_call),
            ("sample_frames", sample_frames),
            ("counters_every", counters_every),
        ):
            if value:
                config[key] = value
        if check != "sample":
            config["check"] = check
        if check_seed is not None:
            config["check_seed"] = check_seed
        super().__init__(**config)
        self.model = model
        self.params = dict(params or {})
        self.path = path
        self.fast = fast
        self.check_rows = check_rows
        self.chunk_rows = chunk_rows
        self.backend = backend
        self.backend_options = dict(backend_options or {})
        self.backend_cfg = dict(backend_cfg or {})
        self.frames_per_call = frames_per_call
        self.sample_frames = sample_frames
        self.counters_every = counters_every
        self.check = check
        self.check_seed = check_seed
        self.runner: UnitRunner | None = None
        self._rows = 0
        self._sel = 0
        self._sat = 0
        self._hwm = 0
        self._bound = 0
        self._in = 0
        if path is not None:  # fail before the model loads
            load_unit(model, _search_dirs(path, None))

    def prepare(self, module: nn.Module) -> None:
        self._in = int(getattr(module, "in_features", 0) or 0)

    def bind_numerics(self, fx: Any) -> None:
        """Called by ``attach_fixed_point``: the golden model replaces the arithmetic."""
        self.runner = UnitRunner(self, fx)
        fx.unit = self.runner

    def forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.runner is None or getattr(module, "unit", None) is not self.runner:
            raise RuntimeError(
                "unit_model computes on integers: give a shared specification with 'quant' "
                "(--spec spec.json) so the target runs on the fixed-point path"
            )
        return module(x)

    def _account(self, runner: UnitRunner, rows: int) -> None:
        ex = runner.last_extras
        self._rows += rows
        if "selected" in ex:
            self._sel += int(ex["selected"].sum())
        if "saturated" in ex:
            self._sat += int(ex["saturated"].sum())
        if "acc_hwm" in ex and ex["acc_hwm"].numel():
            self._hwm = max(self._hwm, int(ex["acc_hwm"].abs().max()))
        if "acc_bound" in ex and ex["acc_bound"].numel():
            self._bound = max(self._bound, int(ex["acc_bound"].abs().max()))

    def stats(self) -> dict[str, Any]:
        r = self.runner
        out: dict[str, Any] = {
            "unit": self.model,
            "unit_params": r.params if r else self.params,
            "rows": self._rows,
            "selected_density": (self._sel / (self._rows * self._in))
            if self._rows and self._in and self._sel
            else None,
            "saturated": self._sat,
            "acc_hwm_max": self._hwm or None,
            "acc_bound_max": self._bound or None,
        }
        if r is not None:
            out["path"] = "torch" if r.fast is not None else "numpy"
            out["checked_rows"] = r.checked_rows
            if r.link is not None:
                b = r.link.describe()
                out["path"] = f"{b['backend']} backend"
                out["backend"] = {
                    k: b[k]
                    for k in ("backend", "tier", "fake", "check", "backend_calls", "frames_sent",
                              "frames_checked", "mismatches", "words_checked",
                              "words_mismatched")
                }
        return out


__all__ = ["CHECK_MODES", "MISMATCH_LOG", "UnitModel", "UnitRunner", "load_unit",
           "process_seed"]
