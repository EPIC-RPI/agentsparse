"""Frames of the fused page-attention engine from a real model run (design a3, the export
seam): ``scaled_page_attention`` with ``softmax="frame"`` hands every frame it computes to
a hook; :func:`collect_frames` installs that hook on an injected model and gathers the
frames (``units.spa_frame.Frame``: identity, descriptor, int8 queries, the KV head's
resident image, the expected ``acc`` and ``den``).

The capture file is not written here: its format (``operator-frames``) and reader belong
to the hardware framework's bridge. :func:`opframes_calls` is the adapter point: it turns
frames into plain arrays and dictionaries grouped by call (frames that share one image),
in the shape that framework's reference writer takes (``calls=[{stream, resident,
expected, frames}]``), with every number from ``units.spa_frame``.

    inject_spec(model, parse_spec(clustered_frame_spec(calib=None)))
    with collect_frames(model, model_name="Llama-3.2-1B", layers={0, 5}) as frames:
        model(input_ids)
    calls = opframes_calls(frames)        # stream / resident / expected / reads per call
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from torch import nn

from torch_model_injector.attention import attention_policies
from torch_model_injector.opcapture import (
    CAPTURE_KEYS,
    CaptureAdapter,
    OperatorCaptureWriter,
    operator_unit,
)

from .units import spa_frame as sf

#: the measured clustered-page settings of the precision-scaled paged-attention study
#: ("clustered pages at long context", its spec ``c016_u4lv``); ``calib`` is a directory of
#: static scales (``calib_record``), relative to where the run starts
CALIB = "calib/llama31_8b_instruct_mfqa"
ALLOCS = {"u4lv": "4:65536", "t84lv16": "8:3,4:65536", "t84lv32": "8:5,4:65536",
          "u8": "8:65536"}


def clustered_frame_spec(budget: int = 16, alloc: str = "u4lv", calib: str | None = CALIB
                  ) -> dict[str, Any]:
    """The study's measured configuration as a policy spec: clustered packed pages, int8 centroids,
    clustered once at prefill with an 8-bit tail and the sink page, a per-row budget of the
    total bytes of the Quest 8-bit read of ``budget`` pages, KIVI-style keys (page-local
    levels, ``key_levels="page"``) and per-token value scales, ``softmax="frame"`` (the
    engine's integers). ``alloc``: the tier table, ``u4lv`` (uniform 4 bits, one setting of
    it), ``t84lv16`` / ``t84lv32`` (the measured 8/4 splits), ``u8`` (no levels). Llama-
    3.1-8B-Instruct, G = 4, D = 128, is the study's model; nothing here is model specific."""
    cfg: dict[str, Any] = {
        "block": 16, "budget": int(budget), "centroid": "int8", "cluster_at": "prefill",
        "cluster_fit": "packed", "cluster_meta": "block", "clusters": 4,
        "dense_kernel": "sdpa", "gqa": "shared", "mode": "cluster", "pad": 0.5,
        "prefill": "dense", "q_chunk": 256, "repr": "signmag", "segment": 64,
        "sink_block": True, "softmax": "frame", "sparse_tail": 64,
        "tiers": ALLOCS[alloc], "zero_filter": False}
    if alloc != "u8":
        cfg["key_levels"] = "page"
    if calib:
        cfg["calib"] = calib
    return {"policy": "scaled_page_attention", "config": dict(sorted(cfg.items()))}


RESIDENT = "kv_image"  #: the name of the resident operand in a capture


@contextmanager
def collect_frames(model: nn.Module, *, model_name: str | None = None,
                   layers: Container[int] | None = None,
                   kv_heads: Container[int] | None = None, limit: int | None = None,
                   sink: Callable[[sf.Frame], None] | None = None
                   ) -> Iterator[list[sf.Frame]]:
    """Gather the frames of every ``scaled_page_attention`` policy with
    ``softmax="frame"`` injected in ``model`` while the block runs (filtered by layer and
    KV head; at most ``limit``). ``sink`` receives each frame instead of the list (a
    writer that streams them to disk). The hooks are removed on exit."""
    pols = [p for _, p in attention_policies(model)
            if getattr(p, "name", "") == "scaled_page_attention"
            and getattr(p, "softmax", "") == "frame"]
    if not pols:
        raise ValueError("no scaled_page_attention policy with softmax='frame' is injected")
    pols = [p for p in pols if layers is None or p.layer in layers]
    out: list[sf.Frame] = []
    count = [0]

    def hook(f: sf.Frame) -> None:
        if limit is not None and count[0] >= limit:
            return
        count[0] += 1
        (sink or out.append)(f)

    for p in pols:
        p.frame_hook, p.frame_model, p.frame_kv_heads = hook, model_name, kv_heads
    try:
        yield out
    finally:
        for p in pols:
            p.frame_hook, p.frame_kv_heads = None, None


def params_of(frames: list[sf.Frame]) -> dict[str, Any]:
    """The parameters the frames were made for (one bitstream): page tokens, channels,
    queries per frame, exponent table, pad (as a fraction and, for integer parameter
    tables, in percent), the stored representation and key levels."""
    f0 = frames[0]
    p = f0.image.params
    out = {"T": p.t, "D": p.d, "G": f0.desc.g, "EXP_W": p.exp_w, "EXP_F": p.exp_f,
           "PAD": p.pad, "PAD_PCT": int(round(100 * p.pad)), "REPR": f0.image.repr,
           "LEVELS": int(f0.image.levels)}
    for f in frames[1:]:
        q = f.image.params
        if (q, f.desc.g, f.image.repr, f.image.levels) != (p, f0.desc.g, f0.image.repr,
                                                           f0.image.levels):
            raise ValueError("frames made for different parameters")
    return out


def opframes_calls(frames: list[sf.Frame], check: bool = True) -> list[dict[str, Any]]:
    """Frames grouped into calls (consecutive frames sharing one resident image, in
    order): per call ``stream`` (uint8 rows: ``pack_frame``), ``resident`` (``{"kv_image":
    uint8 image}``), ``expected`` (uint8 rows: ``out_words``) and per frame its identity
    (``model``, ``layer``, ``head`` the KV head, ``step``, ``call`` the policy's call
    number), the selection (``selected``: ``[page, kb, vb]``) and ``reads`` (the fetch
    trace of ``attend_frame``: operand, offset, bytes, purpose). With
    ``check`` every frame is recomputed from its image and must agree."""
    calls: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for f in frames:
        if cur is None or cur["_image"] is not f.image:
            cur = {"_image": f.image, "stream": [], "expected": [], "frames": [],
                   "resident": {RESIDENT: np.frombuffer(f.image.data, dtype=np.uint8)}}
            calls.append(cur)
        r = f.run()
        if check and not (np.array_equal(r.acc, f.acc) and np.array_equal(r.den, f.den)):
            raise ValueError(f"frame layer {f.layer} head {f.kv_head} step {f.step}: "
                             "attend_frame disagrees with the policy's integers")
        cur["stream"].append(np.frombuffer(f.stream_words(), dtype=np.uint8))
        cur["expected"].append(np.frombuffer(f.expected_words(), dtype=np.uint8))
        cur["frames"].append({
            "model": f.model, "layer": f.layer, "head": f.kv_head, "step": f.step,
            "call": f.call, "selected": [list(s) for s in r.selected],
            "reads": [{"operand": RESIDENT, "offset": t.addr, "bytes": t.nbytes,
                       "purpose": t.purpose} for t in r.trace],
            "requests": len(sf.requests(r.trace)), "sigma": f.sigma, "scale": f.scale})
    for c in calls:
        c.pop("_image")
        c["stream"] = np.stack(c["stream"])
        c["expected"] = np.stack(c["expected"])
    return calls


def packed_calls(frames: list[sf.Frame], capacity: int | None = None, check: bool = True
                 ) -> list[dict[str, Any]]:
    """Frames of several layers and KV heads (a whole token: every layer's frames of one
    decode step) as few calls as fit, each over **one packed region** (``units.spa_pack``):
    the images in (layer, call, KV head) order, each at its 4 KiB aligned offset, the
    frames' descriptors moved to it, the frames in (layer, KV head, step) order; a region
    holds as many consecutive images as fit ``capacity`` (default one 256 MiB channel,
    ``spa_pack.plan_groups``). The calls are in ``opframes_calls``' shape (``stream``,
    ``resident``, ``expected``, ``frames`` with their reads at region offsets); with
    ``check`` every frame is recomputed by ``attend_frame`` from the region and must give
    the policy's integers. Per call ``images``: the key, offset and bytes of each image."""
    from .units import spa_pack as pk

    cap = pk.CHANNEL_BYTES if capacity is None else int(capacity)
    keyed: dict[tuple[int, int, int], sf.KVImage] = {}
    for f in frames:
        k = (f.layer, f.call, f.kv_head)
        if keyed.setdefault(k, f.image) is not f.image:
            raise ValueError(f"frames of layer {f.layer} call {f.call} head {f.kv_head} read "
                             "different images")
    keys = sorted(keyed)
    groups = pk.plan_groups([(k, len(keyed[k].data)) for k in keys], cap)
    by_key: dict[tuple[int, int, int], list[sf.Frame]] = {}
    for f in sorted(frames, key=lambda f: (f.layer, f.call, f.kv_head, f.step)):
        by_key.setdefault((f.layer, f.call, f.kv_head), []).append(f)
    calls = []
    for grp in groups:
        pack = pk.pack_kv_images({k: keyed[k] for k in grp}, capacity=cap, order=grp)
        call: dict[str, Any] = {"stream": [], "expected": [], "frames": [],
                                "resident": {RESIDENT: pack.array()},
                                "images": [{"layer": k[0], "call": k[1], "head": k[2],
                                            "offset": pack.offsets[k],
                                            "bytes": len(keyed[k].data)} for k in grp]}
        for k in grp:
            off = pack.offsets[k]
            for f in by_key[k]:
                desc = pk.shift_desc(f.desc, off)
                r = sf.attend_frame(desc, f.q, pack.data, f.image.params)
                if check and not (np.array_equal(r.acc, f.acc)
                                  and np.array_equal(r.den, f.den)):
                    raise ValueError(f"frame layer {f.layer} head {f.kv_head} step {f.step}: "
                                     "attend_frame on the packed region disagrees")
                call["stream"].append(np.frombuffer(sf.pack_frame(desc, f.q), dtype=np.uint8))
                call["expected"].append(np.frombuffer(f.expected_words(), dtype=np.uint8))
                call["frames"].append({
                    "model": f.model, "layer": f.layer, "head": f.kv_head, "step": f.step,
                    "call": f.call, "selected": [list(x) for x in r.selected],
                    "reads": [{"operand": RESIDENT, "offset": t.addr, "bytes": t.nbytes,
                               "purpose": t.purpose} for t in r.trace],
                    "requests": len(sf.requests(r.trace)), "sigma": f.sigma,
                    "scale": f.scale, "image_offset": off})
        call["stream"] = np.stack(call["stream"])
        call["expected"] = np.stack(call["expected"])
        calls.append(call)
    return calls


def frame_signature() -> dict[str, Any]:
    """The operand signature of a fused-frame engine (the hardware framework's operator
    slot, ``harness.md``): the stream of ``pack_frame`` rows, the resident KV image, the
    ``out_words`` rows; used when a capture names a unit but no study."""
    return {"unit": "frame_engine", "golden": "none",
            "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                          "shape": ["frames", "in_row"], "layout": "row"},
                         {"name": RESIDENT, "role": "resident", "opnd": 1, "dtype": "uint8",
                          "shape": ["img_bytes"], "layout": "row"}],
            "out": {"name": "y", "role": "out", "dtype": "uint8",
                    "shape": ["frames", "out_row"], "layout": "row"}}


#: which of ``params_of``'s names describe the frames' data (descriptor flags of every
#: frame) and which a call carries; the rest are what the engine is built for
FRAME_PARAMS = ("REPR", "LEVELS")
PER_CALL_PARAMS = ("G",)


def _stem(frames: list[sf.Frame]) -> str:
    f0 = frames[0]
    return f"L{f0.layer:02d}_c{f0.call:03d}"


#: ``scaled_page_attention``'s frames for the generic capture writer (``opcapture``)
SCALED_PAGE = CaptureAdapter(calls=opframes_calls, params=params_of, stem=_stem,
                             signature=frame_signature, frame=FRAME_PARAMS,
                             per_call=PER_CALL_PARAMS,
                             order=lambda f: (f.kv_head, f.step))


class CaptureWriter(OperatorCaptureWriter):
    """The ``capture`` option of ``scaled_page_attention`` (``softmax="frame"``): the
    generic writer (``opcapture.OperatorCaptureWriter``: chosen layers, KV heads and rows,
    one capture per layer and call, ``<dir>/L<layer>_c<call>``) with this policy's
    adapter: one group per KV head (its resident image), the expected rows the policy's
    own integers (``opframes_calls``, each frame re-checked against ``attend_frame``),
    ``T``, ``D``, the exponent table and the pad as build parameters, ``REPR`` and
    ``LEVELS`` as the frames' data, ``G`` per call."""

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(dict(spec), SCALED_PAGE, "scaled_page_attention")

    @property
    def frames(self) -> list[sf.Frame]:
        return self.items

    def _resolve(self, ref: str) -> tuple[str, dict[str, Any]]:
        return operator_unit(ref)  # this module's name (tests replace it)


__all__ = ["ALLOCS", "CALIB", "CAPTURE_KEYS", "FRAME_PARAMS", "PER_CALL_PARAMS", "RESIDENT",
           "SCALED_PAGE", "CaptureWriter", "clustered_frame_spec", "collect_frames",
           "frame_signature", "operator_unit", "opframes_calls", "packed_calls", "params_of"]
