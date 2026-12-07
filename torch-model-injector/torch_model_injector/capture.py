"""``tmi capture``: record a target module's real tensors during a model run.

For each matched ``nn.Linear`` the capture writes a pair (``bridge.md``):

- ``<module>.npz``: ``input`` (the vectors entering the module, *before* the policy
  acts), ``weight`` (the first ``weight_rows`` output rows), ``bias`` (same rows, when
  the module has one), ``output`` (the module's output on those rows, *after* the
  policy and, with a shared spec, from the fixed-point path), ``position`` (document
  and token index of each sample), plus policy extras (``selected`` for
  ``topk_activation``) and, with a shared spec that has ``quant``: ``input_int`` /
  ``input_scale`` (the entry quantization of ``input``), under law ``vllm`` also
  ``input_inverse`` (the reciprocal ``fl32(qmax / absmax)`` the input codes were made
  with, one per sample; format 2), ``weight_int`` / ``weight_scale``, and ``output_int``
  (the exact integer accumulator the unit should produce for those rows, before
  dequantization).
- ``<module>.capture.json``: the manifest (shapes, dtypes, model, revision, source,
  policy, tool).

A compressed-tensors checkpoint (``compressed_checkpoint``) loads as ``tmi eval`` loads
it: ``weight`` is the dequantized view ``codes * scale`` and, with a shared spec,
``weight_int`` / ``weight_scale`` are the stored codes and scales, not re-quantized ones;
the manifest's ``source.compressed_checkpoint`` names the checkpoint. Such weight
integers are not derivable from ``weight`` (the checkpoint's own quantizer and GPTQ made
them), so the hardware side's recomputing check (``asp bridge check``) reports them as
differing.

Samples are input vectors (tokens), drawn without replacement with a seeded RNG from
the first ``max_length`` tokens of each source document. The size guard refuses a
capture whose arrays would exceed ``max_mb`` before any weight is loaded and says
which ``--samples`` / ``--weight-rows`` would fit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from . import __version__
from .docpaths import beside
from .fixed_point import SharedSpec, apply_params, attach_fixed_point, quantize_parts
from .inject import InjectedModule, inject, uninject
from .policy import Identity
from .spec import Spec, SpecError, inject_spec, parse_spec
from .target import select_modules

#: 2 since 2026-11-24: the optional ``input_inverse`` (law ``vllm``); readers take 1 and 2
CAPTURE_FORMAT = 2


def _int_dtype(bits: int) -> np.dtype:
    return np.dtype(np.int8 if bits <= 8 else np.int16 if bits <= 16 else np.int32)


def estimate_bytes(
    in_f: int,
    out_f: int,
    samples: int,
    weight_rows: int,
    *,
    bias: bool = False,
    extras_per_sample: int = 0,
    shared: SharedSpec | None = None,
) -> int:
    """Bytes one target's arrays take (float32 floats, int64 indices)."""
    n = 4 * (samples * in_f + weight_rows * in_f + samples * weight_rows)
    n += 4 * weight_rows if bias else 0
    n += 16 * samples + 8 * extras_per_sample * samples
    if shared is not None and shared.fixed_point:
        assert shared.input is not None and shared.weight is not None
        n += _int_dtype(shared.input.bits).itemsize * samples * in_f + 4 * samples
        n += 4 * samples if shared.input.codes == "multiply" else 0  # input_inverse
        n += _int_dtype(shared.weight.bits).itemsize * weight_rows * in_f + 4 * weight_rows
        n += 8 * samples * weight_rows
    return n


def source_texts(
    task: str | None, limit: int | None, text_file: str | None = None
) -> tuple[list[str], dict[str, Any]]:
    """Documents to run: a text file (documents separated by blank lines) or an lm-eval
    task's evaluation documents (rolling-loglikelihood tasks use the scored text)."""
    if text_file:
        texts = [t for t in Path(text_file).read_text().split("\n\n") if t.strip()]
        texts = texts[:limit] if limit else texts
        return texts, {"text_file": str(Path(text_file).resolve()), "limit": limit}
    if not task:
        raise SpecError("capture needs --task or --text-file")
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    if task not in tm.all_tasks:
        raise SpecError(f"unknown lm-eval task {task!r}")
    loaded = tm.load([task]) if hasattr(tm, "load") else {}
    obj = (loaded.get("tasks") or {}).get(task) if isinstance(loaded, dict) else None
    if obj is None:  # older lm-eval: get_task_dict
        from lm_eval.tasks import get_task_dict

        obj = get_task_dict([task], tm)[task]
    docs = list(
        obj.test_docs()
        if obj.has_test_docs()
        else obj.validation_docs()
        if obj.has_validation_docs()
        else obj.training_docs()
    )
    docs = docs[: int(limit)] if limit else docs
    texts = []
    for d in docs:
        if obj.OUTPUT_TYPE == "loglikelihood_rolling":
            texts.append(str(obj.doc_to_target(d)))
        else:
            texts.append(f"{obj.doc_to_text(d)}{obj.doc_to_target(d)}")
    return texts, {"task": task, "limit": limit}


def plan_targets(model: nn.Module, patterns: Sequence[str]) -> list[tuple[str, nn.Linear]]:
    found = select_modules(model, types=(nn.Module,), include=list(patterns))
    linear = [(n, m) for n, m in found if isinstance(m, nn.Linear)]
    others = [n for n, m in found if not isinstance(m, nn.Linear)]
    if others and not linear:
        raise SpecError(f"capture covers nn.Linear targets; {patterns} matched {others[:3]}...")
    if not linear:
        raise SpecError(f"targets {list(patterns)} match no nn.Linear; see `tmi targets MODEL`")
    return linear


def size_check(
    shapes: list[tuple[str, int, int, bool]],
    samples: int,
    weight_rows: int | None,
    max_mb: float,
    extras_per_sample: int,
    shared: SharedSpec | None,
) -> int:
    """Total bytes; raises ``SpecError`` naming what would fit when over ``max_mb``."""

    def total(s: int, r: int | None) -> int:
        return sum(
            estimate_bytes(
                i, o, s, min(r or o, o), bias=b, extras_per_sample=extras_per_sample, shared=shared
            )
            for _, i, o, b in shapes
        )

    need = total(samples, weight_rows)
    limit = int(max_mb * 2**20)
    if need <= limit:
        return need
    fit_s = next((s for s in range(samples, 0, -1) if total(s, weight_rows) <= limit), 0)
    biggest = max(o for _, _, o, _ in shapes)
    fit_r = next(
        (
            r
            for r in range(min(weight_rows or biggest, biggest), 0, -1)
            if total(samples, r) <= limit
        ),
        0,
    )
    hints = []
    if fit_s:
        hints.append(f"--samples {fit_s}")
    if fit_r:
        hints.append(f"--weight-rows {fit_r}")
    raise SpecError(
        f"capture of {len(shapes)} target(s) would write {need / 2**20:.1f} MB, over "
        f"--max-mb {max_mb:g}; "
        + (f"fits with {' or '.join(hints)}" if hints else "narrow --target")
        + ", or raise --max-mb"
    )


def sample_positions(lengths: Sequence[int], samples: int, seed: int = 0) -> np.ndarray:
    """``(samples, 2)`` int64 ``[document, token]`` pairs drawn without replacement."""
    total_rows = int(sum(lengths))
    if total_rows < samples:
        raise SpecError(f"the source has {total_rows} tokens, fewer than --samples {samples}")
    rng = np.random.default_rng(seed)
    flat = np.sort(rng.choice(total_rows, size=samples, replace=False))
    starts = np.cumsum([0, *lengths])
    doc_of = np.searchsorted(starts, flat, side="right") - 1
    return np.stack([doc_of, flat - starts[doc_of]], axis=1).astype(np.int64)


def capture_tensors(
    model: nn.Module,
    encoded: Sequence[torch.Tensor],
    names: Sequence[str],
    positions: np.ndarray,
    *,
    parsed: Spec | None = None,
    shared: SharedSpec | None = None,
    weight_rows: int | None = None,
    cell_targets: list[str] | None = None,
    cell_mode: str = "auto",
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any] | None]]:
    """Run ``model`` over ``encoded`` (``(1, L)`` token-id tensors) and gather, for each
    target in ``names``, the arrays of the rows in ``positions``. The model is restored
    before returning. Returns ``(arrays per target, policy {name, config} per target)``.
    """
    device = next(model.parameters()).device
    collected: dict[str, dict[str, list[np.ndarray]]] = {n: {} for n in names}
    current: dict[str, torch.Tensor] = {}

    def observer(wrapper: InjectedModule, x: torch.Tensor, entry: torch.Tensor, out: torch.Tensor):
        rows = current["rows"]
        bag = collected[wrapper.target_name]
        r = min(weight_rows or wrapper.wrapped.out_features, wrapper.wrapped.out_features)
        x2 = x.reshape(-1, x.shape[-1])
        bag.setdefault("input", []).append(x2[rows].float().cpu().numpy())
        bag.setdefault("output", []).append(
            out.reshape(-1, out.shape[-1])[rows, :r].float().cpu().numpy()
        )
        num = wrapper.numerics
        module = num if num is not None else wrapper.wrapped
        extras = wrapper.policy.extras(module, entry.reshape(-1, x.shape[-1])[rows])
        for key, value in extras.items():
            bag.setdefault(key, []).append(value.cpu().numpy())
        if num is not None:
            q, s, inv = quantize_parts(x2, num.qin)
            s = s.reshape(-1)
            bag.setdefault("input_int", []).append(
                q[rows].cpu().numpy().astype(_int_dtype(num.qin.bits))
            )
            bag.setdefault("input_scale", []).append(
                (s[rows] if s.numel() > 1 else s.expand(rows.numel())).cpu().numpy()
            )
            if inv is not None:  # law vllm: the reciprocal the codes were made with
                inv = inv.reshape(-1)
                bag.setdefault("input_inverse", []).append(
                    (inv[rows] if inv.numel() > 1 else inv.expand(rows.numel()))
                    .float().cpu().numpy()
                )
            bag.setdefault("output_int", []).append(
                num.last["acc"][rows, :r].cpu().numpy().astype(np.int64)
            )

    policies: dict[str, dict[str, Any] | None] = {}
    arrays_by: dict[str, dict[str, np.ndarray]] = {}
    try:
        if parsed is not None:
            inject_spec(model, parsed, require_match=False)
        wrapped_now = {n for n, m in model.named_modules() if isinstance(m, InjectedModule)}
        missing = [n for n in names if n not in wrapped_now]
        if missing:
            inject(model, Identity, include=missing)
        wrappers = {
            m.target_name: m for _, m in model.named_modules() if isinstance(m, InjectedModule)
        }
        for n in names:
            w = wrappers[n]
            policies[n] = (
                None if n in missing else {"name": w.policy.name, "config": w.policy.config}
            )
        if shared is not None and shared.fixed_point:
            attach_fixed_point(model, shared, cell_targets=cell_targets, cell_mode=cell_mode)
        for n in names:
            wrappers[n].observer = observer
            if wrappers[n].numerics is not None:
                wrappers[n].numerics.record = True
        with torch.no_grad():
            for d, ids in enumerate(encoded):
                rows = positions[positions[:, 0] == d, 1]
                if rows.size == 0:
                    continue
                current["rows"] = torch.as_tensor(rows, device=device)
                model(input_ids=ids.to(device))
        for n in names:
            lin, num = wrappers[n].wrapped, wrappers[n].numerics
            r = min(weight_rows or lin.out_features, lin.out_features)
            arrays = {k: np.concatenate(v, axis=0) for k, v in collected[n].items()}
            arrays["weight"] = lin.weight.detach()[:r].float().cpu().numpy()
            if lin.bias is not None:
                arrays["bias"] = lin.bias.detach()[:r].float().cpu().numpy()
            arrays["position"] = positions
            if num is not None:
                arrays["weight_int"] = num.w_int[:r].cpu().numpy()
                ws = num.w_scale.reshape(-1)
                arrays["weight_scale"] = (ws[:r] if ws.numel() > 1 else ws).float().cpu().numpy()
            arrays_by[n] = arrays
    finally:
        for _, m in model.named_modules():
            if isinstance(m, InjectedModule):
                m.observer = None
                m.numerics = None
        uninject(model)
    return arrays_by, policies


def write_captures(
    out_dir: str | Path,
    arrays_by: dict[str, dict[str, np.ndarray]],
    policies: dict[str, dict[str, Any] | None],
    *,
    model_id: str,
    revision: str | None,
    source: dict[str, Any],
    shared: SharedSpec | None = None,
    params_taken: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Write ``<module>.npz`` + ``<module>.capture.json`` per target; returns manifests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifests = []
    order = ["input", "weight", "bias", "output"]
    for n, arrays in arrays_by.items():
        keys = [k for k in order if k in arrays] + sorted(k for k in arrays if k not in order)
        np.savez(out / f"{n}.npz", **{k: arrays[k] for k in keys})
        manifest: dict[str, Any] = {
            "format": CAPTURE_FORMAT,
            "model": model_id,
            "revision": revision,
            "module": n,
            "arrays": {
                k: {"shape": list(arrays[k].shape), "dtype": str(arrays[k].dtype)} for k in keys
            },
            "samples": int(arrays["input"].shape[0]),
            "source": source,
            "policy": policies.get(n),
            "weight_rows": {"start": 0, "count": int(arrays["weight"].shape[0])},
            "tool": {"name": "torch-model-injector", "version": __version__},
        }
        if isinstance(source.get("text_file"), str):  # docpaths: beside the manifest
            manifest["source"] = {**source, "text_file": beside(source["text_file"], out)}
        if shared is not None:
            manifest["spec"] = {
                "path": None if shared.path is None else beside(shared.path, out),
                "sha256": shared.sha256,
                "params_taken": params_taken or {},
                "numerics": shared.describe(),
                "law": shared.law if shared.fixed_point else None,
            }
        (out / f"{n}.capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifests.append(manifest)
    return manifests


def capture(
    model_id: str,
    targets: Sequence[str],
    samples: int,
    out_dir: str | Path,
    *,
    policy_spec: Any = None,
    shared: SharedSpec | None = None,
    task: str | None = "wikitext",
    limit: int | None = 8,
    max_length: int = 2048,
    text_file: str | None = None,
    weight_rows: int | None = None,
    max_mb: float = 256.0,
    seed: int = 0,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    cell_targets: list[str] | None = None,
    cell_mode: str = "auto",
) -> list[dict[str, Any]]:
    """Run ``model_id`` over the source documents and write one capture pair per target.

    Returns the manifests written. Everything that can fail cheaply (spec, targets,
    size) is checked on a meta-device skeleton before weights load.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .targets import load_skeleton

    if samples < 1:
        raise SpecError("--samples must be positive")
    taken: dict[str, Any] = {}
    parsed = None
    if policy_spec is not None:
        if shared is not None:
            policy_spec, taken = apply_params(policy_spec, shared.params)
        parsed = parse_spec(policy_spec)
    skeleton = load_skeleton(model_id)
    planned = plan_targets(skeleton, targets)
    shapes = [(n, m.in_features, m.out_features, m.bias is not None) for n, m in planned]
    extras = 0
    if parsed is not None:  # a rough bound for index extras (topk ``selected``)
        for c in parsed.clauses:
            extras = max(extras, int(c.config.get("k") or 0) or max(i for _, i, _, _ in shapes))
    need = size_check(shapes, samples, weight_rows, max_mb, extras, shared)
    del skeleton

    from . import compressed_checkpoint as ckpt

    # a compressed-tensors checkpoint loads as ``tmi eval`` loads it (its stored codes kept,
    # no quantizer package): the capture's weight integers are then those codes
    compressed = ckpt.compressed_config(model_id) is not None
    texts, source = source_texts(task, limit, text_file)
    tok = AutoTokenizer.from_pretrained(str(ckpt.resolve_dir(model_id)) if compressed
                                        else model_id)
    encoded = [
        tok(t, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"]
        for t in texts
    ]
    positions = sample_positions([int(e.shape[-1]) for e in encoded], samples, seed)
    if compressed:
        model = ckpt.load_model(model_id, device=device, dtype=dtype)
        source = {**source, "compressed_checkpoint": model.tmi_checkpoint}
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=getattr(torch, dtype), attn_implementation="eager"
        ).to(device)
    model.eval()
    try:
        arrays_by, policies = capture_tensors(
            model,
            encoded,
            [n for n, _ in planned],
            positions,
            parsed=parsed,
            shared=shared,
            weight_rows=weight_rows,
            cell_targets=cell_targets,
            cell_mode=cell_mode,
        )
        revision = getattr(model.config, "_commit_hash", None)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    source = {
        **source,
        "max_length": max_length,
        "seed": seed,
        "model_dtype": dtype,
        "sampling": "tokens drawn without replacement from the first max_length tokens of "
        "each document",
    }
    manifests = write_captures(
        out_dir,
        arrays_by,
        policies,
        model_id=model_id,
        revision=revision,
        source=source,
        shared=shared,
        params_taken=taken,
    )
    written = sum((Path(out_dir) / f"{m['module']}.npz").stat().st_size for m in manifests)
    for m in manifests:
        m["_written_bytes_total"] = written
        m["_estimated_bytes_total"] = need
    return manifests


def mb(n: float) -> str:
    return f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{math.ceil(n / 1024)} KB"
