"""The fused page-attention engine in the model's loop: every
frame ``scaled_page_attention`` computes with ``softmax="frame"`` is sent to the engine
(``op_spa`` of a study, through the operator runtime: ``golden``, ``sim``, ``fastsim`` or
``card``), and the model continues with the engine's integers.

Per policy call (one layer, one window or decode step) one runtime call: the KV images of
the call's KV heads in one resident operand (each head's image in its own 4 KiB aligned
range; one host array the runtime stages through its pooled resident buffer, or on an
engine array one card tensor per engine), the frames of every KV head and row as the
stream (``pack_frames``), the descriptors' region bases moved to their head's range. ``G``
(the query heads of a frame) is a per-call parameter of the unit.

Checks (``check``):

- ``"full"`` (the default): every frame's words are compared with the policy's own
  integers (``acc``, ``den``) and with ``units.spa_frame.attend_frame`` of the frame. On
  ``sim`` and ``fastsim`` the runtime itself judges every simulated frame against the
  unit's golden model, which is ``attend_frame`` (``op_spa:golden``), so the host does not
  compute it again (a call whose counters do not name every frame as simulated,
  ``frames_simulated``, raises); on ``card`` and ``golden`` the host computes it per frame.
- ``"policy"``: against the policy's integers only (the policy's own sampled check,
  ``check_rows``, still compares frames with ``attend_frame``).

Any mismatch raises (no partial result). Before a frame is sent, the host refuses one the
linked engine cannot take (``refusal``): the unit's own domain check when its descriptor
module has one (``frame_check``, contract section 5), queries per frame above ``G_MAX``,
more ranked candidates than ``N_CAND_MAX``, ``kf`` below ``KF_MIN``, a region outside the
image, a tier of bits outside 2/4/6/8, ``g = 0``, and a tail above ``max_tail`` tokens
(65,520: the ``opspa2`` link's 16-bit tail counter wraps above it; ``link-notes.md``).

Options (``ScaledPageAttention(engine={...})``): ``backend``, ``unit`` (the runtime's unit,
default ``op_spa``; a study unit as ``"<study dir>::op_spa"``), ``options`` (passed to
``runtime.open``: ``xclbin``, ``build_dir``, ``checked``, ...), ``check``, ``max_tail``,
``runtime`` (the runtime module, default ``agentsparse.runtime``), ``image`` (the KV image
writer: ``"torch"``, the default, on the policy's device, ``units.spa_image_torch``;
``"numpy"`` the reference ``spa_frame.write_kv_image``; ``"both"`` builds each image both
ways and requires the same bytes), ``dense_layers`` (layers whose calls also run once in the
unit's dense mode, for the dense mode's cycles and bytes on the same frames; ``dense_check``
of each such call's frames, default 2, compared with ``attend_frame``), ``batch`` and
``capacity`` (below).

**One call per forward** (``batch="forward"``; the default ``"layer"`` is one call per
policy call, as above). A teacher-forced forward knows every layer's queries before the
engine has to answer, as long as the engine's integers are the policy's (the check makes
any difference raise). So each layer's frames are kept, the model continues with the
policy's own integers, and when every layer that shares the engine has finished its call
of the forward (a decode step: one token; a teacher-forced request: one example) the
kept frames go to the unit in **one call**: the KV images of every layer and head packed in
one resident region (``units.spa_pack``, each image 4 KiB aligned, the descriptors' bases
moved to its offset), the frames in (layer, call, head, row) order. Every frame is checked
as on the per-layer path (``check``); a mismatch raises at the end of the forward. The
region lives in one memory channel: when the next layer's images would take the kept
ones above ``capacity`` (bytes, default 256 MiB, one U280 HBM pseudo-channel) the kept ones
are sent first, so a long context falls back to one call per group of layers
(``units.spa_pack.plan_groups``). ``dense_layers`` then runs the dense mode on the rows of
those layers, on the same region; the sparse counts of those rows alone are not known
there, so ``engine_dense_paired_*`` are left out of the totals (missing, never 0). The
kept frames are also sent when a layer starts a second call before the others finished
(a forward that does not reach every layer), at ``stats()`` and at ``restore``. When the
runtime refuses the region for memory (other buffers on the channel; staging buffers are
sized to a power of two), the kept policy calls go in two halves, as often as needed
(``engine_fit_splits``).

Ownership: a policy takes the engine when it is injected (``prepare``, ``acquire``) and
gives it back at ``restore`` (``release``); the layers of one run share one ``FrameEngine``
(``run_id``) and the last ``release`` drops it, so a later run of the process starts with
a new one and its own counts. Building a policy (a spec's validation) takes nothing.

Identity (``identity``, read when the session opens): what ran, as
``agentsparse.bridge.engine_run.identity`` reads it (the backend, the unit and its study's
commit; on the card the bitstream's sha256, build, kernel clock and whether the unit study
matches what it was built from), so the result document names it as the run saw it
(``engine_identity`` in the policy's statistics) and ``asp results import`` makes the
engine's records from it (agentsparse bridge.md, "Engine runs").
"""

from __future__ import annotations

import dataclasses
import importlib
import time
import uuid
from typing import Any

import numpy as np

from . import spa_frame as sf
from . import spa_pack
from .spa_core import QMAX

#: the descriptor's region bases (u32 offsets from the resident operand's base)
BASES = ("cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")
ENGINE_KEYS = ("backend", "unit", "options", "check", "max_tail", "runtime", "image",
               "dense_layers", "dense_check", "batch", "capacity")
BATCH = ("layer", "forward")  #: one unit call per policy call, or per forward
IMAGES = ("torch", "numpy", "both")  #: the KV image writer (``scaled_page._image``)
WALL = ("image", "frames", "defer", "open", "pack", "upload", "call", "check", "counters",
        "dense")
#: ``dense_layers``: the dense call's counts, and the sparse call's of the same frames
DENSE_COUNTS = ("calls", "frames", "cycles", "bytes_read", "requests", "paired_cycles",
                "paired_bytes_read", "paired_requests", "checked", "mismatches")
#: the sparse call's counts on the dense layers' frames: (name, runtime counter, scale)
PAIRED = (("paired_cycles", "busy_cycles", 1), ("paired_bytes_read", "res_beats_delivered",
                                                sf.BEAT), ("paired_requests", "res_requests", 1))
RUNTIME_TIMING = ("host_s", "kernel_s", "transfer_s", "sim_s")
#: the names ``totals`` adds to the counts (a policy's ``max_stats``: one engine per run)
TOTALS = (*(f"engine_wall_{k}_s" for k in WALL), *(f"engine_rt_{k}" for k in RUNTIME_TIMING),
          *(f"engine_dense_{k}" for k in DENSE_COUNTS), "engine_dense_kernel_s")
CHECKS = ("full", "policy")
#: the unit's limits the host refuses frames by (``refusal``), from ``unit_info``'s params
LIMITS = ("G_MAX", "N_CAND_MAX", "KF_MIN")
CHANNEL_BYTES = 256 << 20  #: ``capacity`` default: one U280 HBM pseudo-channel
MAX_TAIL = 65520  #: ``opspa2``: n_tail above this wraps spa_sched's 16-bit tail counter
#: backends whose runtime judges every simulated frame against the unit's golden model
SELF_JUDGED = ("sim", "fastsim")


class EngineError(RuntimeError):
    """The engine refused, failed or disagreed: the call is not used."""


@dataclasses.dataclass
class EngineFrame:
    """One frame to send: its KV head, descriptor (bases relative to the head's image),
    int8 queries ``(G, D)`` and the policy's integers; ``key`` the image it reads (default
    its KV head; ``(layer, call, head)`` in a forward's call), ``layer`` its layer."""

    kv_head: int
    row: int
    desc: sf.FrameDesc
    q: np.ndarray
    acc: np.ndarray
    den: np.ndarray
    key: Any = None
    layer: int | None = None

    @property
    def image_key(self) -> Any:
        return self.kv_head if self.key is None else self.key


_shift = spa_pack.shift_desc  # one source of the region layout (``units.spa_pack``)


_DESC_DTYPE = np.dtype({
    "names": [nm for nm, _, _ in sf.DESC_FIELDS]
    + [f"t{i}{x}" for i in range(sf.MAX_TIERS) for x in ("kb", "vb", "n")],
    "formats": [{"I": "<u4", "H": "<u2", "b": "i1", "B": "u1"}[c] for _, c, _ in sf.DESC_FIELDS]
    + ["u1", "u1", "<u2"] * sf.MAX_TIERS,
    "offsets": [off for _, _, off in sf.DESC_FIELDS]
    + [sf.TIER_OFFSET + 4 * i + o for i in range(sf.MAX_TIERS) for o in (0, 1, 2)],
    "itemsize": sf.DESC_BYTES})


def pack_frames(descs: list[sf.FrameDesc], qs: np.ndarray) -> np.ndarray:
    """``spa_frame.pack_frame`` of many frames with the same ``G`` at once: ``(F, row)``
    uint8, row ``f`` equal to ``pack_frame(descs[f], qs[f])`` byte for byte (the reference
    stays ``pack_frame``; ``studies/tests/test_spa_engine.py`` compares them). The same
    checks, raised as the reference raises them (``ValueError``)."""
    q = np.asarray(qs, dtype=np.int64)
    n = len(descs)
    if q.ndim != 3 or q.shape[0] != n:
        raise ValueError("qs is (F, G, D)")
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    g, d = q.shape[1], q.shape[2]
    if np.abs(q).max(initial=0) > QMAX:
        raise ValueError("q is (G, D) symmetric int8")
    rec = np.zeros(n, dtype=_DESC_DTYPE)
    cols = {nm: np.array([getattr(x, nm) for x in descs], dtype=np.int64)
            for nm, _, _ in sf.DESC_FIELDS if nm not in ("flags", "n_tiers")}
    cols["flags"] = np.array([x.flags for x in descs], dtype=np.int64)
    nt = np.array([len(x.tiers) for x in descs], dtype=np.int64)
    if ((nt < 1) | (nt > sf.MAX_TIERS)).any():
        raise ValueError(f"1 to {sf.MAX_TIERS} tiers")
    if (cols["g"] != g).any():
        raise ValueError("q is (G, D) symmetric int8")
    for nm in ("page_first", "n_cand", "n_tail", "kappa_q"):
        if ((cols[nm] < 0) | (cols[nm] >= 1 << 16)).any():
            raise ValueError(f"{nm} is u16")
    for nm in BASES:  # pack_frame's struct "I" refuses them; a "<u4" field would wrap
        if ((cols[nm] < 0) | (cols[nm] >= spa_pack.DESC_LIMIT)).any():
            raise ValueError(f"{nm} is u32 (an offset below 2**32 from the region's base)")
    if ((cols["kf"] < -128) | (cols["kf"] >= 128) | (cols["g"] < 1) | (cols["g"] >= 256)).any():
        raise ValueError("kf is i8, g in 1..255")
    for x in descs:
        if x.repr not in sf.REPRS:
            raise ValueError(f"repr one of {sf.REPRS}")
        for kb, vb, tn in x.tiers:
            if kb not in sf.BITS or vb not in sf.BITS or not 0 <= tn < 1 << 16:
                raise ValueError(f"tier ({kb}, {vb}, {tn}): bits from {sf.BITS}, n u16")
    for nm, v in cols.items():
        rec[nm] = v
    rec["n_tiers"] = nt
    for f, x in enumerate(descs):
        for i, (kb, vb, tn) in enumerate(x.tiers):
            rec[f][f"t{i}kb"], rec[f][f"t{i}vb"], rec[f][f"t{i}n"] = kb, vb, tn
    qb = g * d
    row = sf.DESC_BYTES + sf._up(qb, sf.BEAT)
    out = np.zeros((n, row), dtype=np.uint8)
    out[:, :sf.DESC_BYTES] = rec.view(np.uint8).reshape(n, sf.DESC_BYTES)
    out[:, sf.DESC_BYTES:sf.DESC_BYTES + qb] = (q.reshape(n, qb) & 0xFF).astype(np.uint8)
    return out


class FrameEngine:
    """One engine session for every layer of a run (see the module docstring)."""

    def __init__(self, spec: dict[str, Any]) -> None:
        bad = sorted(set(spec) - set(ENGINE_KEYS))
        if bad:
            raise ValueError(f"engine: unknown keys {bad} (known: {list(ENGINE_KEYS)})")
        self.backend = str(spec.get("backend", "fastsim"))
        from torch_model_injector.opbackend import BACKENDS

        if self.backend not in BACKENDS or self.backend == "fake":
            raise ValueError(f"engine backend {self.backend!r}: golden, sim, fastsim or card")
        self.unit = str(spec.get("unit", "op_spa"))
        self.options = dict(spec.get("options") or {})
        self.check = str(spec.get("check", "full"))
        if self.check not in CHECKS:
            raise ValueError(f"engine check {self.check!r}: one of {CHECKS}")
        self.max_tail = int(spec.get("max_tail", MAX_TAIL))
        self.runtime_name = str(spec.get("runtime", "agentsparse.runtime"))
        self.dense_layers = {int(v) for v in spec.get("dense_layers", ())}
        self.dense_check = int(spec.get("dense_check", 2))
        self.dense_timing: dict[str, float] = {}
        self.image = str(spec.get("image", "torch"))
        if self.image not in IMAGES:
            raise ValueError(f"engine image {self.image!r}: one of {IMAGES}")
        self.batch = str(spec.get("batch", "layer"))
        if self.batch not in BATCH:
            raise ValueError(f"engine batch {self.batch!r}: one of {BATCH}")
        self.capacity = int(spec.get("capacity", CHANNEL_BYTES))
        if not sf.REGION_ALIGN <= self.capacity <= spa_pack.DESC_LIMIT:
            raise ValueError("engine capacity: bytes of the resident region (4096 to 2**32: "
                             "the descriptor's bases are 32-bit offsets)")
        #: the layers of the policies injected with this engine (``register``, from each
        #: policy's ``prepare``): a forward ends when every one of them has finished its
        #: call (``batch="forward"``)
        self.layers: set[int] = set()
        self._pending: list[tuple[int, int, dict[Any, sf.KVImage], list[EngineFrame]]] = []
        self._pending_bytes = 0
        self._pending_keys: set[Any] = set()
        self._pending_groups: int | None = None
        self._done: set[int] = set()
        self.sess: Any = None
        self.limits: dict[str, int] = {}
        self.domain_check: Any = None
        self.stats: dict[str, float] = {
            "engine_calls": 0, "engine_frames": 0, "engine_mismatches": 0,
            "engine_golden_checked": 0, "engine_bytes_read": 0, "engine_requests": 0,
            "engine_cycles": 0, "engine_image_bytes": 0, "engine_policy_calls": 0,
            "engine_fit_splits": 0,
            **{f"engine_dense_{k}": 0 for k in DENSE_COUNTS}}
        #: counts the runtime did not give on some call (``PAIRED`` of a forward's dense
        #: call): left out of ``totals`` (missing, not 0)
        self.unknown: set[str] = set()
        #: this engine object's own id: the layers of one run share it (``acquire``), so a
        #: result document can check that its engine counts are the run's frames
        self.run_id = uuid.uuid4().hex[:12]
        #: host wall time by phase: ``image`` (the policy's KV images), ``frames`` (the
        #: policy's descriptors and tensors to the host), then this class's own phases
        self.wall: dict[str, float] = {"image": 0.0, "frames": 0.0, "defer": 0.0, "open": 0.0,
                                       "pack": 0.0,
                                       "upload": 0.0, "call": 0.0, "check": 0.0,
                                       "counters": 0.0}
        self.timing: dict[str, float] = {}
        self.calls_log: list[dict[str, Any]] = []
        self.mode = "single"  # the last call's placement (single, per_engine, replicated)
        self.engines: dict[str, Any] | None = None  # the session's engine array, if any
        #: what ran (``identity``), read when the session opens
        self.identity: dict[str, str] = {}

    # ---------------------------------------------------------------------------- session
    def _open(self) -> Any:
        if self.sess is not None:
            return self.sess
        t = time.perf_counter()
        rt = importlib.import_module(self.runtime_name)
        try:
            info = rt.unit_info(self.unit, xclbin=self.options.get("xclbin"))
            self.sess = rt.open(backend=self.backend, unit=self.unit, **self.options)
        except Exception as exc:
            raise EngineError(f"engine: {self.runtime_name}.open(backend={self.backend!r}, "
                              f"unit={self.unit!r}) failed: {exc}") from exc
        self.engines = getattr(self.sess, "engines", None)
        # a bare unit name ("op_spa") that the runtime resolved to a study's unit is named
        # by that study for the identity (its commit and files); on the card the bitstream
        # names the study it was built from (engine_run.identity)
        study = info.get("study")
        self._ident_unit = (f"{study}::{self.unit}" if study and "::" not in self.unit
                            and self.backend != "card" else self.unit)
        self.identity = self._identity()
        prm = info.get("params") or {}
        self.limits = {k: int(prm[k]) for k in ("G_MAX", "N_CAND_MAX", "KF_MIN", "D", "T")
                       if k in prm}
        gmod = str(info.get("golden") or "").partition(":")[0]
        why = "the unit names no golden module" if not gmod else ""
        if gmod:
            try:
                self.domain_check = getattr(importlib.import_module(gmod), "frame_check", None)
            except ImportError as exc:
                self.domain_check, why = None, f"{gmod} does not import ({exc})"
            if self.domain_check is None and not why:
                why = f"{gmod} has no frame_check"
        # what the host could check before sending a frame (the run records it)
        missing = [k for k in LIMITS if k not in self.limits]
        self.identity["engine_domain_check"] = "frame_check" if self.domain_check else "none"
        if missing:
            self.identity["engine_limits_missing"] = ",".join(missing)
        if self.domain_check is None or missing:
            import sys

            print(f"warning: engine {self.unit} on {self.backend}: the host checks frames "
                  f"without "
                  + "; ".join(([f"the unit's frame_check ({why})"] if why else [])
                              + ([f"the limits {', '.join(missing)} (not in unit_info)"]
                                 if missing else []))
                  + ": a frame outside the unit's domain is caught only by the comparison",
                  file=sys.stderr, flush=True)
        self.wall["open"] += time.perf_counter() - t
        return self.sess

    def identity_options(self) -> dict[str, Any]:
        """The options as the session opened them: on the card a bitstream the runtime took
        from its environment (``ASP_OP_XCLBIN``) is named, since ``engine_run.identity``
        reads only what it is given (an import never reads the importer's environment)."""
        opts = dict(self.options or {})
        if self.backend == "card" and not opts.get("xclbin"):
            import os

            try:
                from agentsparse.runtime.card import XCLBIN_ENV
            except ImportError:
                XCLBIN_ENV = "ASP_OP_XCLBIN"  # noqa: N806 - the runtime's name
            if os.environ.get(XCLBIN_ENV):
                opts["xclbin"] = os.environ[XCLBIN_ENV]
        return opts

    def _identity(self) -> dict[str, str]:
        """What this session runs (module docstring, "Identity"); a reader that fails says
        why instead of stopping the run."""
        try:
            from agentsparse.bridge import engine_run
        except ImportError as exc:
            return {"backend": self.backend, "engine_unit": self.unit,
                    "identity_error": f"agentsparse.bridge.engine_run: {exc}"}
        try:
            out = engine_run.identity(self.backend, getattr(self, "_ident_unit", self.unit),
                                      self.identity_options())
            return {**out, "engine_unit": self.unit}  # the unit as the run named it
        except Exception as exc:  # noqa: BLE001 - provenance never stops a run
            return {"backend": self.backend, "engine_unit": self.unit,
                    "identity_error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        if self.sess is not None:
            self.sess.close()
            self.sess = None

    # ---------------------------------------------------------------------------- refusal
    def refusal(self, desc: sf.FrameDesc, row: bytes, img_bytes: int) -> str | None:
        """Why the linked engine cannot take this frame (None: it can)."""
        lim = self.limits
        if desc.g == 0:
            return "g = 0"
        if desc.g > lim.get("G_MAX", desc.g):
            return f"g = {desc.g} > G_MAX {lim['G_MAX']}"
        if desc.n_tail > self.max_tail:
            return f"n_tail {desc.n_tail} > {self.max_tail} (the link's tail counter)"
        for kb, vb, _ in desc.tiers:
            if kb not in sf.BITS or vb not in sf.BITS:
                return f"tier bits ({kb}, {vb}) outside {sf.BITS}"
        ranked = not desc.dense and desc.n_cand > desc.tiers[0][2]
        if ranked and desc.n_cand > lim.get("N_CAND_MAX", desc.n_cand):
            return f"n_cand {desc.n_cand} > N_CAND_MAX {lim['N_CAND_MAX']}"
        if desc.kf < lim.get("KF_MIN", desc.kf):
            return f"kf {desc.kf} < KF_MIN {lim['KF_MIN']}"
        if self.domain_check is not None:
            why = self.domain_check(row, img_bytes)
            if why is not None:
                return f"the unit's frame_check: {why}"
        return None

    # ---------------------------------------------------------------------------- one call
    def run(self, layer: int, call: int, images: dict[int, sf.KVImage],
            frames: list[EngineFrame], groups: int
            ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Send ``frames`` (one policy call: every KV head and row) to the engine in one
        runtime call; returns the engine's ``acc`` and ``den`` per frame, checked."""
        if not frames:
            return [], []
        self.stats["engine_policy_calls"] += 1
        return self._run(layer, call, images, frames, groups,
                         dense=layer in self.dense_layers)

    # ---------------------------------------------------------------------------- forward
    def defer(self, layer: int, call: int, images: dict[int, sf.KVImage],
              frames: list[EngineFrame], groups: int) -> None:
        """``batch="forward"``: keep one policy call's frames (their ``acc``/``den`` the
        policy's integers, which the model continues with) for the forward's call."""
        if not frames:
            return
        t0, sent = time.perf_counter(), 0.0
        keyed = {(layer, call, h): img for h, img in images.items()}
        new = [k for k in keyed if k not in self._pending_keys]  # a call's later chunks
        size = sum(sf._up(len(keyed[k].data), sf.REGION_ALIGN) for k in new)
        if self._pending and (self._pending_bytes + size > self.capacity
                              or groups != self._pending_groups):
            ts = time.perf_counter()
            self.flush()  # the region is full: the kept layers go as one group
            sent = time.perf_counter() - ts  # counted in the call's own phases
            new = list(keyed)
            size = sum(sf._up(len(keyed[k].data), sf.REGION_ALIGN) for k in new)
        fr = [f if f.key == (layer, call, f.kv_head) else
              dataclasses.replace(f, key=(layer, call, f.kv_head), layer=layer) for f in frames]
        self._pending.append((layer, call, keyed, fr))
        self._pending_keys.update(new)
        self._pending_bytes += size
        self._pending_groups = groups
        self.stats["engine_policy_calls"] += 1
        self.wall["defer"] += time.perf_counter() - t0 - sent

    def register(self, layer: int) -> None:
        """A policy of ``layer`` was injected (its ``prepare``)."""
        self.layers.add(int(layer))

    def unregister(self, layer: int) -> None:
        self.layers.discard(int(layer))

    def begin_call(self, layer: int) -> None:
        """A policy starts a call: if its layer has finished one since the last call to
        the unit, a new forward has begun before the last one reached every layer (a model
        run on part of its layers): the kept frames go first."""
        if self.batch == "forward" and layer in self._done:
            self.flush()
            self._done = set()

    def end_call(self, layer: int) -> None:
        """A policy finished a call: the forward's frames go once every registered layer
        has finished its call."""
        if self.batch != "forward":
            return
        self._done.add(layer)
        if self._done >= self.layers:
            self.flush()
            self._done = set()  # the forward is complete (a capacity flush keeps it)

    @property
    def pending(self) -> int:
        """Frames kept for the forward's call."""
        return sum(len(p[3]) for p in self._pending)

    def flush(self) -> None:
        """Send the kept frames (``batch="forward"``) in one call; raises on a mismatch."""
        pend, self._pending = self._pending, []
        self._pending_bytes, self._pending_groups = 0, None
        self._pending_keys = set()
        if not pend:
            return
        images: dict[Any, sf.KVImage] = {}
        frames: list[EngineFrame] = []
        for _, _, imgs, fr in pend:
            images.update(imgs)
            frames.extend(fr)
        groups = int(frames[0].q.shape[0])
        layers = sorted({p[0] for p in pend})
        try:
            self._run(layers[0] if len(layers) == 1 else -1, pend[0][1], images, frames,
                      groups, dense=bool(self.dense_layers & set(layers)), layers=layers)
        except EngineError as exc:
            # the runtime refuses a call whose memory does not fit before it stages
            # anything (other buffers on the channel, the staging pool's power-of-two
            # size): the kept layers go in two halves
            cuts = [i for i in range(1, len(pend)) if pend[i][:2] != pend[i - 1][:2]]
            if "does not fit" not in str(exc) or not cuts:
                raise
            self.stats["engine_fit_splits"] += 1
            half = cuts[len(cuts) // 2]  # between two policy calls (a call's chunks stay)
            for part in (pend[:half], pend[half:]):
                self._pending = part
                self.flush()

    def _run(self, layer: int, call: int, images: dict[Any, sf.KVImage],
             frames: list[EngineFrame], groups: int, dense: bool = False,
             layers: list[int] | None = None
             ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """One runtime call of ``frames`` over ``images`` (keyed as the frames' ``key``),
        every frame checked; ``layers``: the layers of a forward's call."""
        where = f"layers {layers[0]}..{layers[-1]}" if layers and len(layers) > 1 \
            else f"layer {layer if not layers else layers[0]}"
        sess = self._open()
        t0 = time.perf_counter()
        prm = next(iter(images.values())).params
        place = self.placement(sess, images, frames)
        order = place["order"]  # frame indices in stream order
        shifted = [_shift(frames[i].desc,
                          place["offs"][place["engine_of"][i]][frames[i].image_key])
                   for i in order]
        x = pack_frames(shifted, np.stack([frames[i].q for i in order]))
        for j, i in enumerate(order):
            f, d = frames[i], shifted[j]
            why = self.refusal(d, x[j].tobytes() if self.domain_check is not None else b"",
                               place["total"][place["engine_of"][i]])
            if why is not None:
                raise EngineError(f"engine: {self._name(f, layer)} call {call} KV head "
                                  f"{f.kv_head} row {f.row}: refused on the host ({why})")
        t1 = time.perf_counter()
        self.wall["pack"] += t1 - t0
        pcs = place["pcs"]
        imgs = []
        try:
            if pcs is None:  # one unit: the call's heads in one host array, staged by the
                # runtime's pooled resident buffer (one copy, one sync per call)
                res: Any = np.zeros(place["total"][0], dtype=np.uint8)
                for g in place["heads"][0]:
                    o = place["offs"][0][g]
                    res[o:o + len(images[g].data)] = np.frombuffer(images[g].data, np.uint8)
            else:
                for k, heads in enumerate(place["heads"]):  # one tensor per engine
                    t = sess.to(np.zeros(place["total"][k], dtype=np.uint8),
                                name=f"kv_image/{where.replace(' ', '')}/e{k}",
                                channel=pcs[k])
                    imgs.append(t)
                    for g in heads:
                        t.write(np.frombuffer(images[g].data, dtype=np.uint8),
                                at=place["offs"][k][g])
                res = imgs
            t2 = time.perf_counter()
            self.wall["upload"] += t2 - t1
            try:
                y = sess.call(x, res, params={"G": int(groups)})
            except Exception as exc:
                raise EngineError(f"engine: {where} call {call}: the {self.backend} "
                                  f"call failed: {exc}") from exc
            t3 = time.perf_counter()
            self.wall["call"] += t3 - t2
            for k, v in (getattr(sess, "last_timing", None) or {}).items():
                if isinstance(v, int | float):
                    self.timing[k] = self.timing.get(k, 0.0) + float(v)
            t4 = time.perf_counter()
            c = sess.counters() or {}
            cnt = c.get("counters") or {}
            self.wall["counters"] += time.perf_counter() - t4
            if dense:  # the same frames in the unit's dense mode
                self._dense_of(sess, layer, call, x, res, order, frames, images, groups,
                               cnt, layers)
        finally:
            for t in imgs:
                t.free()
        y = np.asarray(y)
        back = np.empty_like(y)
        back[np.asarray(order)] = y  # stream order back to the frames' order
        y = back
        total = sum(place["total"])
        self.mode = place["mode"]
        y = np.asarray(y, dtype=np.uint8)
        if y.shape != (len(frames), groups * prm.out_bytes()):
            raise EngineError(f"engine: {where} call {call}: output {y.shape}, expected "
                              f"{(len(frames), groups * prm.out_bytes())}")
        t5 = time.perf_counter()
        accs, dens = [], []
        golden_here = self.check == "full" and self.backend not in SELF_JUDGED
        for k, f in enumerate(frames):
            acc, den = sf.parse_out(y[k].tobytes(), groups, prm)
            bad = not (np.array_equal(acc, f.acc) and np.array_equal(den, f.den))
            if golden_here and not bad:
                r = sf.attend_frame(f.desc, f.q, images[f.image_key])
                self.stats["engine_golden_checked"] += 1
                bad = not (np.array_equal(acc, r.acc) and np.array_equal(den, r.den))
            if bad:
                self.stats["engine_mismatches"] += 1
                raise EngineError(
                    f"engine: {self._name(f, layer)} call {call} KV head {f.kv_head} row "
                    f"{f.row}: the {self.backend} output differs from the policy's integers"
                    f"{' or attend_frame' if golden_here else ''}")
            accs.append(acc)
            dens.append(den)
        if self.check == "full" and self.backend in SELF_JUDGED:
            # the runtime judged the frames it simulated (frames_simulated); a runtime that
            # does not say which were simulated judged none that the host can count
            sim = c.get("frames_simulated")
            if sim is None:
                raise EngineError(f"engine: {where} call {call}: the {self.backend} runtime "
                                  "did not say which frames it simulated (no "
                                  "frames_simulated): check 'full' needs every frame judged")
            if len(sim) != len(frames):
                raise EngineError(f"engine: only {len(sim)} of {len(frames)} frames were "
                                  "simulated (sample_frames): check 'full' needs every frame")
            self.stats["engine_golden_checked"] += len(frames)
        self.wall["check"] += time.perf_counter() - t5
        beats = int(cnt.get("res_beats_delivered", 0))
        self.stats["engine_calls"] += 1
        self.stats["engine_frames"] += len(frames)
        self.stats["engine_bytes_read"] += beats * sf.BEAT
        self.stats["engine_requests"] += int(cnt.get("res_requests", 0))
        self.stats["engine_cycles"] += int(cnt.get("busy_cycles", 0))
        self.stats["engine_image_bytes"] += total
        log = {"layers": layers} if layers else {}
        self.calls_log.append({"layer": layer, **log, "call": call, "frames": len(frames),
                               "image_bytes": total, "busy_cycles": cnt.get("busy_cycles"),
                               "bytes_read": beats * sf.BEAT,
                               "wall_s": round(time.perf_counter() - t0, 4)})
        return accs, dens

    @staticmethod
    def _name(f: EngineFrame, layer: int) -> str:
        return f"layer {f.layer if f.layer is not None else layer}"

    def _dense_of(self, sess: Any, layer: int, call: int, x: np.ndarray, res: Any,
                  order: list[int], frames: list[EngineFrame], images: dict[Any, sf.KVImage],
                  groups: int, cnt: dict[str, Any], layers: list[int] | None) -> None:
        """``dense_layers`` on a call: the whole call (one layer's), or in a forward's
        call the rows of each dense layer as their own dense call on the same region
        (single engine only: on an array the rows' engine is their stream position)."""
        if not layers:
            self._dense(sess, layer, call, x, res, order, frames, images, groups, cnt)
            return
        if getattr(sess, "engines", None):
            raise EngineError("engine: dense_layers with batch='forward' runs on one engine "
                              "only")
        for dl in sorted(self.dense_layers & set(layers)):
            js = [j for j, i in enumerate(order) if frames[i].layer == dl]
            # the sparse counts of these rows alone are not known (one call for all layers):
            # the paired counts are missing (None), never 0
            self._dense(sess, dl, call, x[js], res, [order[j] for j in js], frames, images,
                        groups, None)

    def _dense(self, sess: Any, layer: int, call: int, x: np.ndarray, res: Any,
               order: list[int], frames: list[EngineFrame], images: dict[int, sf.KVImage],
               groups: int, sparse_cnt: dict[str, Any] | None) -> None:
        """``dense_layers``: the call's frames once more with ``DENSE = 1`` (every
        candidate page at 8 bits, no ranking: the baseline in the same unit), for its
        cycles, bytes and requests beside the sparse call's; the model does not use the
        output. ``dense_check`` frames of the call (its first and last ...) are compared
        with ``attend_frame`` of the dense descriptor; a difference raises. ``sparse_cnt``:
        the sparse call's counters on the same frames, ``None`` when not known (a forward's
        call): a paired count the sparse side lacks is left out of the totals, not 0."""
        t0 = time.perf_counter()
        try:
            y = np.asarray(sess.call(x, res, params={"G": int(groups), "DENSE": 1}),
                           dtype=np.uint8)
        except Exception as exc:
            raise EngineError(f"engine: layer {layer} call {call}: the dense {self.backend} "
                              f"call failed: {exc}") from exc
        tm = getattr(sess, "last_timing", None) or {}
        cnt = (sess.counters() or {}).get("counters") or {}
        prm = next(iter(images.values())).params
        n = len(order)
        picks = sorted({int(round(v)) for v in np.linspace(0, n - 1, min(self.dense_check, n))})
        for j in picks:
            f = frames[order[j]]
            r = sf.attend_frame(dataclasses.replace(f.desc, dense=True), f.q,
                                images[f.image_key])
            acc, den = sf.parse_out(y[j].tobytes(), groups, prm)
            if not (np.array_equal(acc, r.acc) and np.array_equal(den, r.den)):
                self.stats["engine_dense_mismatches"] += 1
                raise EngineError(f"engine: layer {layer} call {call} KV head {f.kv_head} row "
                                  f"{f.row}: the dense {self.backend} output differs from "
                                  "attend_frame")
            self.stats["engine_dense_checked"] += 1
        st = self.stats
        st["engine_dense_calls"] += 1
        st["engine_dense_frames"] += n
        st["engine_dense_cycles"] += int(cnt.get("busy_cycles", 0))
        st["engine_dense_bytes_read"] += int(cnt.get("res_beats_delivered", 0)) * sf.BEAT
        st["engine_dense_requests"] += int(cnt.get("res_requests", 0))
        for name, src, scale in PAIRED:
            key = f"engine_dense_{name}"
            if sparse_cnt is None or src not in sparse_cnt:
                self.unknown.add(key)  # one call without it: the run's sum is not known
            else:
                st[key] = st.get(key, 0) + int(sparse_cnt[src]) * scale
        self.dense_timing["kernel_s"] = self.dense_timing.get("kernel_s", 0.0) + float(
            tm.get("kernel_s", 0.0))
        self.wall["dense"] = self.wall.get("dense", 0.0) + time.perf_counter() - t0

    @staticmethod
    def placement(sess: Any, images: dict[int, sf.KVImage], frames: list[EngineFrame]
                  ) -> dict[str, Any]:
        """Where a call's KV images go and in which order its frames are sent. One unit:
        one image of every head, the frames as given. An engine array of ``n``
        (``sess.engines``: frame f runs on engine f mod n, on its own pseudo-channel): the
        h-th head of the call on engine ``h mod n``, each engine's image holding only its
        heads, the frames interleaved so each reaches the engine holding its head; when
        the heads do not split into equal frame counts, every engine holds every head and
        the frames go as given."""
        heads = sorted(images)  # image keys: KV heads, or (layer, call, head)
        eng = getattr(sess, "engines", None)
        n = int(eng["n"]) if eng else 1
        order = list(range(len(frames)))
        mode, groups = "single", [heads]
        if n > 1:
            groups = [heads[k::n] for k in range(n)]
            per = [[i for i, f in enumerate(frames) if f.image_key in set(g)] for g in groups]
            if all(per) and len({len(p) for p in per}) == 1:
                mode = "per_engine"
                order = [per[f % n][f // n] for f in range(len(frames))]
            else:
                mode, groups = "replicated", [heads] * n
        engine_of = {i: pos % n for pos, i in enumerate(order)}
        offs, total = [], []
        for g in groups:  # units.spa_pack's layout; the operand padded to whole 4 KiB
            o, end = spa_pack.layout((h, len(images[h].data)) for h in g)
            offs.append(o)
            total.append(sf._up(end, sf.REGION_ALIGN))
        return {"mode": mode, "heads": groups, "order": order, "engine_of": engine_of,
                "offs": offs, "total": total, "pcs": list(eng["pcs"]) if eng else None}

    def totals(self) -> dict[str, float]:
        """The run's counts (``stats``) with the host wall time by phase
        (``engine_wall_<phase>_s``, ``WALL``) and the runtime's own split
        (``engine_rt_<key>``, ``RUNTIME_TIMING``): what a result document carries."""
        out: dict[str, float] = {k: int(v) for k, v in self.stats.items()
                                 if k not in self.unknown}
        for k in WALL:
            out[f"engine_wall_{k}_s"] = round(float(self.wall.get(k, 0.0)), 4)
        for k in RUNTIME_TIMING:
            if k in self.timing:
                out[f"engine_rt_{k}"] = round(float(self.timing[k]), 6)
        if self.dense_layers:
            out["engine_dense_kernel_s"] = round(self.dense_timing.get("kernel_s", 0.0), 6)
        return out

    def describe(self) -> dict[str, Any]:
        tier = {"golden": "model", "card": "fpga"}.get(self.backend, "sim_rtl")
        return {"backend": self.backend, "unit": self.unit, "tier": tier, "check": self.check,
                "engines": self.engines, "placement": self.mode,
                "every_frame_checked": self.stats["engine_frames"] > 0,
                "identity": dict(self.identity),
                **{k: int(v) for k, v in self.stats.items() if k not in self.unknown},
                "wall_s": {k: round(v, 4) for k, v in self.wall.items()},
                "runtime_timing_s": {k: round(v, 6) for k, v in sorted(self.timing.items())}}


_POOL: dict[str, list[Any]] = {}  # spec -> [engine, users]: one engine for every layer


def acquire(spec: dict[str, Any]) -> tuple[str, FrameEngine]:
    """The run's engine for ``spec`` (shared by every layer's policy; opened on its first
    call)."""
    import json

    key = json.dumps(spec, sort_keys=True, default=str)
    if key not in _POOL:
        _POOL[key] = [FrameEngine(spec), 0]
    _POOL[key][1] += 1
    return key, _POOL[key][0]


def release(key: str) -> None:
    entry = _POOL.get(key)
    if entry is None:
        return
    entry[1] -= 1
    if entry[1] <= 0:
        del _POOL[key]
        try:
            entry[0].flush()
        finally:
            entry[0].close()


__all__ = ["BATCH", "CHANNEL_BYTES", "CHECKS", "DENSE_COUNTS", "ENGINE_KEYS", "IMAGES",
           "MAX_TAIL", "RUNTIME_TIMING", "TOTALS", "WALL", "EngineError", "EngineFrame",
           "FrameEngine", "acquire", "pack_frames", "release"]
