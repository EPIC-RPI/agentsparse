"""Calibrated channel permutations for group-granular SparQ (``tmi calibrate``).

Hypothesis (from the hardware side): the channels SparQ's step 1 selects are persistent per
(layer, KV head) — a few outlier channels of ``|q|`` win most of the time. If so,
relabelling the channel axis so the frequently selected channels sit next to
each other makes *contiguous* channel groups (the hardware's read unit) nearly
as good as free per-channel selection.

``profile_model`` runs the paper's SparQ (``g=1``) with ``profile=True`` over a
calibration text set and collects, per (layer, KV head, channel), how often the
channel is in the top-``r`` and its mean share of ``‖q‖₁``. ``build_permutation``
sorts channels by that frequency (ties by mass); with ``pairs=True`` the
permutation moves channel ``i`` together with ``i + d/2`` so it commutes with
rotary embeddings (``rope(P x; θ) = P rope(x; π θ)``) and can be folded into the
rows of ``W_q``/``W_k`` given a per-head frequency table — otherwise it is a
static relabelling of the cache's channel axis applied by the cache writer and
to ``q`` (the policy applies it to post-RoPE ``q``/``K``; exact either way).

``concentration`` is the static report: the fraction of selection frequency (or
mass) that lands in the top ``groups`` aligned groups of ``g`` channels under a
given channel order. The dynamic numbers — ``mean_channel_mass`` and
``mean_topr_hit`` per query — come from the policy's ``stats()`` at eval time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

PAIR_MODES = ("halves", "interleave")


def pair_permutation(score: list[float], mode: str = "halves") -> list[int]:
    """Order RoPE channel *pairs* ``(i, i + d/2)`` by summed score. ``"halves"`` keeps the
    two halves aligned (``rotate_half`` convention, so the order commutes with RoPE);
    ``"interleave"`` stores each pair adjacently (``p0, p0+d/2, p1, p1+d/2, …``) so an
    aligned group of ``g`` channels is ``g/2`` complete pairs."""
    if mode not in PAIR_MODES:
        raise ValueError(f"mode must be one of {PAIR_MODES}, got {mode!r}")
    d = len(score)
    half = d // 2
    pair_score = [score[i] + score[i + half] for i in range(half)]
    order = sorted(range(half), key=lambda i: -pair_score[i])
    if mode == "interleave":
        return [c for i in order for c in (i, i + half)]
    return order + [i + half for i in order]


def build_permutation(
    freq: list[float], mass: list[float] | None = None, *, pairs: bool | str = False
) -> list[int]:
    """Channel order: most frequently selected first (ties broken by mean mass). ``pairs``
    (``True`` = ``"halves"``, or ``"interleave"``) orders RoPE pairs instead of channels."""
    d = len(freq)
    mass = mass or [0.0] * d
    if pairs:
        if d % 2:
            raise ValueError("pairs needs an even head dim")
        mode = "halves" if pairs is True else pairs
        return pair_permutation([f + 1e-6 * m for f, m in zip(freq, mass, strict=True)], mode)
    return sorted(range(d), key=lambda c: (-freq[c], -mass[c], c))


def static_pair_doc(model_id: str, mode: str = "interleave") -> dict[str, Any]:
    """A calibration-free permutation file: every (layer, KV head) gets the same RoPE-pair
    order (pair index ascending, i.e. high to low rotary frequency) in ``mode``."""
    from torch_model_injector.targets import describe_targets, load_skeleton

    desc = describe_targets(load_skeleton(model_id))
    per_target = {}
    for a in desc["attention"]:
        d = a["head_dim"]
        perm = pair_permutation([-i for i in range(d // 2)] * 2, mode)
        per_target[a["name"]] = {"perm": [perm for _ in range(a["kv_heads"])]}
    return {
        "model": model_id,
        "pairs": mode,
        "static": True,
        "source": f"static RoPE-pair order ({mode}), no calibration",
        "summary": {},
        "dynamic": {},
        "per_target": per_target,
    }


def concentration(weight: list[float], perm: list[int], *, g: int, groups: int) -> float:
    """Share of ``weight`` (selection frequency or |q| mass) in the ``groups`` best aligned
    groups of ``g`` channels when channels are ordered by ``perm``."""
    total = sum(weight) or 1.0
    ordered = [weight[c] for c in perm]
    sums = sorted((sum(ordered[i : i + g]) for i in range(0, len(ordered), g)), reverse=True)
    return sum(sums[:groups]) / total


def head_report(freq: list[float], mass: list[float], perm: list[int], grid) -> dict[str, Any]:
    """Static concentration before/after permuting, per (g, groups) of ``grid``."""
    identity = list(range(len(freq)))
    out = {}
    for g, groups in grid:
        out[f"g{g}x{groups}"] = {
            "freq_identity": concentration(freq, identity, g=g, groups=groups),
            "freq_permuted": concentration(freq, perm, g=g, groups=groups),
            "mass_identity": concentration(mass, identity, g=g, groups=groups),
            "mass_permuted": concentration(mass, perm, g=g, groups=groups),
        }
    return out


# --------------------------------------------------------------------------- data
def wikitext_train_docs(n_docs: int, min_chars: int = 2000) -> list[str]:
    """Calibration texts: the first ``n_docs`` long documents of wikitext-2 *train*
    (the eval protocol scores the *test* split, so these are held out)."""
    from datasets import load_dataset

    ds = load_dataset("EleutherAI/wikitext_document_level", "wikitext-2-raw-v1", split="train")
    docs = []
    for row in ds:
        if len(row["page"]) >= min_chars:
            docs.append(row["page"])
        if len(docs) >= n_docs:
            break
    return docs


# --------------------------------------------------------------------------- profiling
def profile_model(
    model,
    tokenizer,
    texts: list[str],
    *,
    r: int = 32,
    k: int = 256,
    max_length: int = 4096,
    include=None,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run SparQ(``profile=True``) over ``texts`` and return per-target stats and profile."""
    import torch

    from torch_model_injector.inject import collect_stats, inject, uninject

    from .sparq import SparQ

    cfg = {"r": r, "k": k, "profile": True, **(extra_config or {})}
    report = inject(model, SparQ, cfg, include=include)
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            for text in texts:
                ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
                model(ids["input_ids"].to(device))
        out = {}
        stats = collect_stats(model)
        for name in report.targets:
            policy = report.policies[name]
            out[name] = {"stats": stats[name]["stats"], "profile": policy.profile()}
    finally:
        uninject(model)
    return out


def calibrate(
    model_id: str,
    *,
    texts: list[str],
    r: int = 32,
    k: int = 256,
    max_length: int = 4096,
    pairs: bool | str = False,
    grid: list[tuple[int, int]] | None = None,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    report_configs: list[dict[str, Any]] | None = None,
    model=None,
    tokenizer=None,
) -> dict[str, Any]:
    """Profile → permutation per (layer, KV head) → concentration report. Returns the
    calibration document (``per_target[name]["perm"]`` is what the policy reads)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from torch_model_injector.provenance import provenance

    started = time.time()
    grid = grid or [(16, 1), (16, 2), (16, 4), (4, 8), (64, 1), (8, 4), (32, 1)]
    if model is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = (
            AutoModelForCausalLM.from_pretrained(
                model_id, dtype=getattr(torch, dtype), attn_implementation="eager"
            )
            .to(device)
            .eval()
        )
    profiled = profile_model(model, tokenizer, texts, r=r, k=k, max_length=max_length)
    per_target: dict[str, Any] = {}
    agg = {key: [] for key in ("freq_identity", "freq_permuted", "mass_identity", "mass_permuted")}
    for name, entry in profiled.items():
        prof = entry["profile"]
        perms, reports = [], []
        for freq, mass in zip(prof["selection_frequency"], prof["mass_fraction"], strict=True):
            perm = build_permutation(freq, mass, pairs=pairs)
            perms.append(perm)
            reports.append(head_report(freq, mass, perm, grid))
        per_target[name] = {
            "perm": perms,
            "selection_frequency": prof["selection_frequency"],
            "mass_fraction": prof["mass_fraction"],
            "rows": prof["rows"],
            "concentration": reports,
        }
    # Model-level means of the static concentration per grid point.
    summary = {}
    for g, groups in grid:
        key = f"g{g}x{groups}"
        summary[key] = {
            m: sum(rep[key][m] for t in per_target.values() for rep in t["concentration"])
            / sum(len(t["concentration"]) for t in per_target.values())
            for m in agg
        }
    doc = {
        "model": model_id,
        "r": r,
        "k": k,
        "pairs": pairs,
        "max_length": max_length,
        "n_texts": len(texts),
        "grid": [list(x) for x in grid],
        "summary": summary,
        "per_target": per_target,
        "dynamic": {},
        "_run_meta": {
            "elapsed_s": round(time.time() - started, 1),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            **provenance(device),
        },
    }
    return doc, model, tokenizer


def dynamic_report(
    model, tokenizer, texts, perm_path: str, configs: list[dict[str, Any]], *, max_length: int
) -> dict[str, Any]:
    """Per-query concentration on the calibration texts: ``mean_channel_mass`` and
    ``mean_topr_hit`` for each config, with and without the permutation."""
    out = {}
    for cfg in configs:
        for use_perm in (False, True):
            extra = {**cfg, "profile": False, "perm": perm_path if use_perm else None}
            res = profile_model(model, tokenizer, texts, max_length=max_length, extra_config=extra)
            stats = [e["stats"] for e in res.values()]
            label = ",".join(f"{k}={v}" for k, v in cfg.items()) + (",perm" if use_perm else "")
            out[label] = {
                "config": extra,
                "mean_channel_mass": sum(s["mean_channel_mass"] for s in stats) / len(stats),
                "mean_topr_hit": sum(s["mean_topr_hit"] for s in stats) / len(stats),
                "mean_channel_overlap": sum(s["mean_channel_overlap"] for s in stats) / len(stats),
                "mean_position_overlap": sum(s["mean_position_overlap"] for s in stats)
                / len(stats),
            }
    return out


def write_calibration(doc: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))


__all__ = [
    "PAIR_MODES",
    "build_permutation",
    "calibrate",
    "concentration",
    "dynamic_report",
    "head_report",
    "pair_permutation",
    "profile_model",
    "wikitext_train_docs",
    "write_calibration",
]
