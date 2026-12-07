"""Clean model against the same model with chosen operations replaced by their hardware
definitions: the "clean model + approx" test. An integer definition of a non-linear
operation is adopted only if the model stays accurate enough with it; this harness is
that test.

One model, one fixed text set, run twice per sequence: **clean** (the reference
arithmetic: Hugging Face's own forward, bf16 weights, fp32 inside RMSNorm and softmax) and
**approx** (the same forward with one operation replaced at every site). Reported:

- **per operation**: at every call site, the replaced operation's output against the
  reference operation's output on the same input (relative error, and for the
  quantization reciprocal the share of activation codes that change);
- **per layer**: the relative RMS difference of every decoder layer's output hidden state,
  approx against clean (position 0, the BOS attention sink with its massive activations,
  left out);
- **end to end**: teacher-forced log-likelihood per token, the paired difference per
  sequence and its 95 % interval over sequences (t), greedy next-token agreement.

**Pass mark** (stated before any run, never tuned): an operation passes when the 95 %
paired interval of the mean log-likelihood difference per token lies inside
``[-PASS_NATS, +PASS_NATS]`` with ``PASS_NATS = 0.005`` (a perplexity change under 0.5 %
either way at the interval's end). The per-operation and per-layer numbers are
diagnostics, not the mark.

**Second mark** (an option, off by default: ``--second-mark``): the mean-ll mark lets a
saturating SiLU through (``silu_fx``, the control: resolved, yet inside +-0.005 on both
models), because a mean over all tokens dilutes an error that hits a few tokens hard. The
second mark adds greedy next-token agreement at least ``SECOND_MARK["min_greedy_agreement"]``
and the last hidden state's relative RMS difference (mean over sequences) at most
``SECOND_MARK["max_last_layer_rel_rms"]``: the control's own values on
Llama-3.1-8B-Instruct (greedy 0.96945, last layer 0.06859; fixed 2026-11-24),
rounded to three decimals in the direction that fails the control. Values taken from one
control on one model, not tuned on the operations under test; on Llama-3.2-1B the same
control (0.977, 0.029) passes them.

Operations (``OPS``), each replaced at every site of the model:

- ``rsqrt_fx``: the ``rsqrt(mean(x^2) + eps)`` of every RMSNorm (both per layer and the
  final norm) by the vendored ``fx_rsqrt`` cell's law (``agentsparse.harness.lib.model.
  fable5_fx.rsqrt_q``, the golden the cell is bit-exact to). The fp32 input ``v`` is
  handed to the cell exactly as ``m * 2**-p`` (its 24-bit mantissa and exponent), and the
  cell's Q30 result enters the model's fp32 multiply rounded to fp32.
- ``silu_asp``: SiLU in every MLP by our ``asp_silu`` law (``agentsparse.harness.lib.model.
  asp_silu``): the bf16 gate value to Q12 (round half even, 21 bits), the cell's integer
  law, Q12 back to bf16; the gate product stays the model's bf16 multiply.
- ``silu_fx`` (control, not asked): the vendored ``fx_silu`` law, which saturates at
  +7.99976; it shows the mark can fail.
- ``actrecip_fx``: activation quantization's reciprocal ``127 / absmax`` by the vendored
  ``fx_recip`` cell's law. This operation exists only in a quantized model, so for it both
  runs are W8A8 (every projection of every decoder layer; ``lm_head`` stays bf16): weights
  int8 per output row (``absmax / 127``, round half even, the injector's ``int8row``),
  activations int8 per token by the published checkpoint runtime's law
  (``docs/W8A8_CHECKPOINT.md`` section 2: ``q = sat(rne(x * fl32(127 / absmax)))``,
  ``s_x = fl32(absmax / 127)``, exact integer products, ``bf16(s_x * fl32(s_w *
  fl32(acc)))``); the clean run computes ``fl32(127 / absmax)``, the approx run
  ``fl32(127 * recip(absmax))`` with the cell's reciprocal. The weights are re-quantized
  from the bf16 model, not the published checkpoint's codes. The W8A8 arithmetic is the
  injector's own (``fixed_point.FixedPointLinear`` under a shared spec with ``law
  vllm``): scales ``fl32(absmax / 127)`` by a float32 division on every device (a Python
  ``amax / 127`` on CUDA is ``absmax * fl(1/127)``), codes, exact products and epilogue;
  only the approx run's codes use the cell's reciprocal.

The integer goldens are imported from the hardware framework (``agentsparse`` on
``PYTHONPATH``). SiLU runs a vectorised copy of its law and every call re-checks 512 of
its elements against the scalar golden; rsqrt and the reciprocal apply the scalar golden
to every distinct input (one value per token and norm or projection) and re-derive a few
from single elements, so a wrong law or a wrong gather stops the run.

    tmi approx-check -m meta-llama/Llama-3.2-1B \\
        --ops rsqrt_fx,silu_asp,actrecip_fx --sequences 16 --seq-len 1024 --out DIR
        [--second-mark]

(also ``python -m torch_model_injector.approx_check`` with the same arguments).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PASS_NATS = 0.005
#: the optional second mark (module docs): the control silu_fx on Llama-3.1-8B-Instruct
#: had greedy agreement 0.96945 and last-layer relative RMS 0.06859
SECOND_MARK = {"min_greedy_agreement": 0.970, "max_last_layer_rel_rms": 0.068}
SECOND_MARK_FROM = ("the control silu_fx on Llama-3.1-8B-Instruct (greedy 0.96945, last "
                    "layer 0.06859), rounded to three decimals toward failing it")
#: the W8A8 numerics of actrecip_fx: int8 per row for both operands, the reference
#: runtime's law (sharedspec, ``docs/W8A8_CHECKPOINT.md``)
W8A8_SPEC = {"format": 1, "quant": {
    "input": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
    "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
    "law": "vllm"}, "arithmetic": {"cell": "exact"}}
OPS = ("rsqrt_fx", "silu_asp", "silu_fx", "actrecip_fx")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 24: 2.064, 29: 2.045,
        31: 2.040, 39: 2.023, 63: 1.998}
SPOT = 512  # elements of every replaced call re-checked against the scalar golden


def _golden(name: str):
    try:
        return importlib.import_module(f"agentsparse.harness.lib.model.{name}")
    except ImportError as exc:  # pragma: no cover - environment
        raise SystemExit(f"approx_check needs the hardware framework on PYTHONPATH "
                         f"(agentsparse.harness.lib.model.{name}): {exc}") from exc


def t975(df: int) -> float:
    """The two-sided 95 % Student t critical value for ``df``: the table's own value, or
    for an unlisted ``df`` that of the largest listed ``df`` below it (the quantile falls
    with ``df``, so this errs toward a wider interval, never a narrower one); above the
    table, its last entry (``df`` = 63)."""
    if df < 1:
        raise ValueError(f"df = {df}: the interval needs two or more sequences")
    return T975[max(k for k in T975 if k <= df)]


# ---------------------------------------------------------------- the integer laws (torch)

def silu_law(q, table: list[int], clip16: bool):
    """The PWL SiLU law of ``asp_silu`` (``clip16=False``, its uncapped knots) or of
    ``fx_silu`` (``clip16=True``, capped knots, output clipped to 16 bits) on an int64 Q12
    tensor; returns int64 Q12."""
    import torch

    t = torch.tensor(table, dtype=torch.int64, device=q.device)
    xc = q.clamp(-(16 << 12), (16 << 12) - 1)
    u = xc + (16 << 12)
    k, frac = u >> 9, u & 511
    a, b = t[k], t[k + 1]
    sig = a + (((b - a) * frac + 256) >> 9)
    m = q * sig
    y = torch.where(m >= 0, (m + (1 << 14)) >> 15, -((-m + (1 << 14)) >> 15))
    return y.clamp(-(1 << 15), (1 << 15) - 1) if clip16 else y


def to_mant_exp(v):
    """An fp32 tensor of positive values as exact ``(m, p)``: ``v = m * 2**-p``, ``m`` a
    24-bit integer (int64), ``p`` = 24 - the binary exponent (int64)."""
    import torch

    f, e = torch.frexp(v.float())
    m = (f.double() * (1 << 24)).round().long()
    return m, 24 - e.long()


def cell_operand(m: int, p: int) -> tuple[int, int]:
    """``(v, p')`` with ``v * 2**-p' == m * 2**-p`` exactly and ``p'`` in the cells' range
    (``0 <= p' <= P_MAX``, ``v < 2**V_BITS`` of fable5_fx: 6-bit ``p``, 48-bit ``v``). A
    value of 2**24 or more (``p < 0``) moves ``p`` up to 0 by shifting ``m`` left; one
    below 2**-40 (``p > P_MAX``) shifts ``m`` right where its low bits are zero. A value
    the cells cannot hold exactly is refused (``ValueError``), never altered."""
    p_max, v_bits = 63, 48
    if p < 0:
        m, p = m << -p, 0
    elif p > p_max:
        k = p - p_max
        if m & ((1 << k) - 1):
            m = 0
        else:
            m, p = m >> k, p_max
    if not 0 < m < (1 << v_bits) or not 0 <= p <= p_max:
        raise ValueError("a value outside the cells' operand range (v < 2**48 at "
                         "0 <= p <= 63, exactly): the cell is not defined there")
    return m, p


def _cell_values(fn, m, p) -> dict[tuple[int, int], float]:
    """The cell's result ``r * 2**-30 * 2**e`` (float64) for every distinct ``(m, p)``
    (each brought into the cells' range at its value by :func:`cell_operand`)."""
    mm, pp = m.flatten().tolist(), p.flatten().tolist()
    out: dict[tuple[int, int], float] = {}
    for key in set(zip(mm, pp, strict=True)):
        r, e = fn(*cell_operand(*key))
        out[key] = math.ldexp(r, e - 30)
    return out


def cell_apply(fn, v):
    """``fn`` (``rsqrt_q`` or ``recip_q`` of fable5_fx) on every element of the fp32 tensor
    ``v`` (positive), as float64 on ``v``'s device."""
    import torch

    m, p = to_mant_exp(v)
    vals = _cell_values(fn, m, p)
    mm, pp = m.flatten().tolist(), p.flatten().tolist()
    out = torch.tensor([vals[(a, b)] for a, b in zip(mm, pp, strict=True)],
                       dtype=torch.float64, device=v.device)
    return out.reshape(v.shape)


# ---------------------------------------------------------------- statistics

class OpStats:
    """Per-operation differences, approx against the reference on the same input."""

    def __init__(self) -> None:
        self.calls = 0
        self.elems = 0
        self.max_rel = 0.0
        self.sum_sq_rel = 0.0
        self.max_abs = 0.0
        self.changed = 0  # elements whose result differs at the model's precision
        self.codes_changed = 0
        self.codes = 0
        self.spot_checked = 0
        self.rel = False  # relative differences tracked
        self.sum_sq_abs = 0.0

    def add(self, approx, ref, *, rel: bool = True) -> None:
        d = (approx.double() - ref.double()).abs()
        self.calls += 1
        self.elems += d.numel()
        self.max_abs = max(self.max_abs, float(d.max()))
        self.sum_sq_abs += float((d * d).sum())
        if rel:
            self.rel = True
            rr = d / ref.double().abs().clamp_min(1e-30)
            self.max_rel = max(self.max_rel, float(rr.max()))
            self.sum_sq_rel += float((rr * rr).sum())
        self.changed += int((approx != ref).sum())

    def as_dict(self) -> dict[str, Any]:
        out = {"calls": self.calls, "elements": self.elems, "max_abs_diff": self.max_abs,
               "rms_abs_diff": math.sqrt(self.sum_sq_abs / self.elems) if self.elems else 0.0,
               "elements_changed": self.changed,
               "share_changed": self.changed / self.elems if self.elems else 0.0,
               "spot_checked_against_scalar_golden": self.spot_checked}
        if self.rel:
            out["max_rel_diff"] = self.max_rel
            out["rms_rel_diff"] = math.sqrt(self.sum_sq_rel / self.elems)
        if self.codes:
            out["activation_codes"] = self.codes
            out["activation_codes_changed"] = self.codes_changed
        return out


# ---------------------------------------------------------------- replacements

class _RMSNormHW:
    """``forward`` of a Llama RMSNorm with the rsqrt chosen by mode (``clean``: torch, the
    exact steps of the Hugging Face forward; ``approx``: the fx_rsqrt law)."""

    def __init__(self, mod, run: Run) -> None:
        self.mod, self.run = mod, run

    def __call__(self, hidden_states):
        import torch

        mod = self.mod
        input_dtype = hidden_states.dtype
        hs = hidden_states.to(torch.float32)
        variance = hs.pow(2).mean(-1, keepdim=True)
        v = variance + mod.variance_epsilon
        ref = torch.rsqrt(v)
        if self.run.mode == "approx":
            exact = cell_apply(self.run.fx.rsqrt_q, v)
            r = exact.float()
            st = self.run.stats["rsqrt_fx"]
            st.add(r, ref)
            truth = 1.0 / torch.sqrt(v.double())
            st.max_rel_vs_exact = max(getattr(st, "max_rel_vs_exact", 0.0),
                                      float(((exact - truth) / truth).abs().max()))
            st.torch_rel_vs_exact = max(getattr(st, "torch_rel_vs_exact", 0.0),
                                        float(((ref.double() - truth) / truth).abs().max()))
            self._spot(v, exact)
        else:
            r = ref
        hs = hs * r
        return mod.weight * hs.to(input_dtype)

    def _spot(self, v, got) -> None:
        flat_v, flat_g = v.flatten(), got.flatten()
        idx = random.Random(self.run.stats["rsqrt_fx"].calls).sample(
            range(flat_v.numel()), min(8, flat_v.numel()))
        for i in idx:
            m, p = to_mant_exp(flat_v[i:i + 1])
            r, e = self.run.fx.rsqrt_q(*cell_operand(int(m), int(p)))
            assert math.ldexp(r, e - 30) == float(flat_g[i]), "rsqrt law != golden"
            self.run.stats["rsqrt_fx"].spot_checked += 1


class _SiLUHW:
    """SiLU module: clean is ``F.silu`` (bf16 in and out); approx the integer law."""

    def __init__(self, run: Run, op: str) -> None:
        self.run, self.op = run, op

    def __call__(self, g):
        import torch
        import torch.nn.functional as F

        ref = F.silu(g)
        if self.run.mode != "approx":
            return ref
        lo, hi = -(1 << 20), (1 << 20) - 1
        q = torch.round(g.float() * 4096).long().clamp(lo, hi)
        if self.op == "silu_asp":
            y = silu_law(q, list(self.run.asp.knots()), clip16=False)
        else:
            y = silu_law(q, list(self.run.fx.sigmoid_table()), clip16=True)
        out = (y.double() / 4096).to(g.dtype)
        self.run.stats[self.op].add(out, ref)
        self._spot(q, y)
        return out

    def _spot(self, q, y) -> None:
        fq, fy = q.flatten(), y.flatten()
        r = random.Random(self.run.stats[self.op].calls)
        law = self.run.asp.silu_w if self.op == "silu_asp" else self.run.fx.silu_q
        for i in r.sample(range(fq.numel()), min(SPOT, fq.numel())):
            assert law(int(fq[i])) == int(fy[i]), f"{self.op}: law != golden at {int(fq[i])}"
        self.run.stats[self.op].spot_checked += min(SPOT, fq.numel())


def w8a8_spec():
    """The shared spec of the W8A8 runs (:data:`W8A8_SPEC`)."""
    from torch_model_injector.sharedspec import parse_shared_spec

    return parse_shared_spec(W8A8_SPEC)


class _W8A8Linear:
    """A projection computed W8A8 by the injector's own fixed-point linear
    (``FixedPointLinear`` under :data:`W8A8_SPEC`, law ``vllm``); the reciprocal
    ``127 / absmax`` by mode (clean: the shared law's ``fl32(127 / absmax)``; approx: the
    fx_recip law). Scales, exact products and epilogue are the shared implementation's in
    both modes."""

    def __init__(self, lin, run: Run) -> None:
        from torch_model_injector.fixed_point import FixedPointLinear

        self.lin, self.run = lin, run
        self.fx = FixedPointLinear(lin, w8a8_spec(), check_rows=0)

    def __call__(self, x):
        import torch

        from torch_model_injector.fixed_point import quantize_parts

        if self.run.mode != "approx":
            return self.fx(x)  # the shared implementation, as it is
        fx = self.fx
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).float()
        q_ref, s_x, r_ref = quantize_parts(xf, fx.qin)  # the shared law's codes and scale
        amax = xf.abs().amax(dim=1, keepdim=True)
        safe = torch.where(amax > 0, amax, torch.ones_like(amax))
        rec = cell_apply(self.run.fx.recip_q, safe)
        r = (127.0 * rec).float()
        st = self.run.stats["actrecip_fx"]
        st.add(torch.where(amax > 0, r, torch.zeros_like(r)), r_ref)
        q = torch.round(xf * r).clamp(-fx.qin.qmax, fx.qin.qmax)
        q = torch.where(amax > 0, q, torch.zeros_like(q))
        st.codes += q.numel()
        st.codes_changed += int((q != q_ref).sum())
        self._spot(safe, rec)
        y = fx.epilogue(fx.accumulate(q), s_x)
        if fx.bias is not None:
            y = y + fx.bias
        return y.to(x.dtype).reshape(*shp[:-1], fx.out_features)

    def _spot(self, v, got) -> None:
        fv, fg = v.flatten(), got.flatten()
        st = self.run.stats["actrecip_fx"]
        for i in random.Random(st.calls).sample(range(fv.numel()), min(4, fv.numel())):
            m, p = to_mant_exp(fv[i:i + 1])
            r, e = self.run.fx.recip_q(*cell_operand(int(m), int(p)))
            assert math.ldexp(r, e - 30) == float(fg[i]), "recip law != golden"
            st.spot_checked += 1


class Run:
    """Holds the mode (``clean`` / ``approx``), the goldens and the statistics."""

    def __init__(self, op: str) -> None:
        self.op = op
        self.mode = "clean"
        self.fx = _golden("fable5_fx")
        self.asp = _golden("asp_silu")
        self.stats = {op: OpStats()}


@contextmanager
def replaced(model, run: Run):
    """Install ``run.op`` at every site of ``model`` (a Llama causal LM); restore on exit."""
    import torch

    saved: list[tuple[Any, str, Any]] = []

    def put(obj, attr, val):
        saved.append((obj, attr, obj.__dict__.get(attr, None)))
        obj.__dict__[attr] = val

    layers = model.model.layers
    try:
        if run.op == "rsqrt_fx":
            for mod in [*(ly.input_layernorm for ly in layers),
                        *(ly.post_attention_layernorm for ly in layers), model.model.norm]:
                put(mod, "forward", _RMSNormHW(mod, run))
        elif run.op in ("silu_asp", "silu_fx"):
            for lyr in layers:
                act = torch.nn.Module()
                act.forward = _SiLUHW(run, run.op)  # type: ignore[method-assign]
                saved.append((lyr.mlp, "act_fn", lyr.mlp.act_fn))
                lyr.mlp.act_fn = act
        elif run.op == "actrecip_fx":
            for lyr in layers:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    lin = getattr(lyr.self_attn, name)
                    put(lin, "forward", _W8A8Linear(lin, run))
                for name in ("gate_proj", "up_proj", "down_proj"):
                    lin = getattr(lyr.mlp, name)
                    put(lin, "forward", _W8A8Linear(lin, run))
        else:
            raise ValueError(f"unknown operation {run.op!r} (one of {OPS})")
        yield
    finally:
        for obj, attr, old in reversed(saved):
            if attr == "act_fn":
                setattr(obj, attr, old)
            elif old is None:
                obj.__dict__.pop(attr, None)
            else:
                obj.__dict__[attr] = old


# ---------------------------------------------------------------- text, forward, compare

#: The text set: wikitext-2 (raw, document level) test split, one file of the Hugging Face
#: dataset repository at a pinned revision, so every run reads the same bytes.
TEXT_SET = {
    "repo_id": "EleutherAI/wikitext_document_level",
    "filename": "wikitext-2-raw-v1/wikitext-2-raw-v1-test.parquet",
    "revision": "647234772b9554e208af6c826f23b99e3cac88c8",
}


def text_set_path() -> str:
    """Local path of the pinned text set, resolved by ``huggingface_hub`` (``HF_HOME``,
    ``HF_HUB_CACHE`` and ``HF_HUB_OFFLINE`` apply; downloaded once when online). Only that
    revision is accepted: offline, ``datasets.load_dataset`` falls back to whatever
    revision is cached, which would make the text set depend on the machine."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(TEXT_SET["repo_id"], TEXT_SET["filename"], repo_type="dataset",
                               revision=TEXT_SET["revision"])
    except Exception as e:  # LocalEntryNotFoundError offline, HTTP or network errors online
        raise SystemExit(
            f"approx_check: the text set {TEXT_SET['repo_id']}/{TEXT_SET['filename']} at "
            f"revision {TEXT_SET['revision']} is not available ({type(e).__name__}). It is "
            "read from the Hugging Face cache; with HF_HUB_OFFLINE set nothing is "
            "downloaded. Fetch it once with network access: hf download "
            f"{TEXT_SET['repo_id']} {TEXT_SET['filename']} --repo-type dataset --revision "
            f"{TEXT_SET['revision']}") from e


def text_set(tok, n: int, seq_len: int) -> list[list[int]]:
    """``n`` sequences of ``seq_len`` tokens of wikitext-2 (raw, test split, the documents
    joined by blank lines, as the injector's range probe): BOS then ``seq_len - 1``
    consecutive tokens, sequence i from token ``i * (seq_len - 1)``. The file is
    ``TEXT_SET`` at its pinned revision (``text_set_path``)."""
    import pandas as pd

    docs = pd.read_parquet(text_set_path())["page"].tolist()
    ids = tok("\n\n".join(docs), add_special_tokens=False).input_ids
    step = seq_len - 1
    if len(ids) < n * step:
        raise SystemExit(f"text set has {len(ids)} tokens, {n * step} needed")
    return [[tok.bos_token_id, *ids[i * step:(i + 1) * step]] for i in range(n)]


def forward(model, ids):
    """(per-token log-likelihood of the next token, fp32; argmax; hidden states)."""
    import torch

    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
        ll = logp.gather(-1, ids[0, 1:, None])[:, 0]
        return ll, out.logits[0, :-1].argmax(-1), out.hidden_states


def layer_errors(h_a, h_c) -> list[float]:
    """Relative RMS difference per hidden state (position 0 left out)."""
    out = []
    for a, c in zip(h_a, h_c, strict=True):
        a1, c1 = a[0, 1:].float(), c[0, 1:].float()
        out.append(float((a1 - c1).norm() / c1.norm().clamp_min(1e-30)))
    return out


def second_mark(rep: dict[str, Any], mark: dict[str, float] | None = None) -> dict[str, Any]:
    """The second mark (module docs) on a report of :func:`check`."""
    mark = dict(SECOND_MARK if mark is None else mark)
    greedy = rep["greedy_agreement"]
    last = rep["per_layer_rel_rms_mean"][-1] if rep["per_layer_rel_rms_mean"] else 0.0
    return {**mark, "greedy_agreement": greedy, "last_layer_rel_rms": last,
            "from": SECOND_MARK_FROM if mark == SECOND_MARK else "given",
            "passes": bool(greedy >= mark["min_greedy_agreement"]
                           and last <= mark["max_last_layer_rel_rms"])}


def check(model, tok, op: str, seqs: list[list[int]], device: str,
          second: dict[str, float] | None = None) -> dict[str, Any]:
    """Run clean and approx on every sequence; the per-op, per-layer and end-to-end
    report of one operation. ``second``: apply the second mark with these thresholds
    (``SECOND_MARK``'s keys); off (``None``) by default."""
    import torch

    run = Run(op)
    seq_d, tok_d, agree, n_tok = [], [], 0, 0
    lay_sum: list[float] | None = None
    lay_max: list[float] | None = None
    clean_ll = []
    t0 = time.monotonic()
    with replaced(model, run):
        for s in seqs:
            ids = torch.tensor([s], device=device)
            run.mode = "clean"
            ll_c, am_c, h_c = forward(model, ids)
            run.mode = "approx"
            ll_a, am_a, h_a = forward(model, ids)
            d = (ll_a - ll_c).double()
            seq_d.append(float(d.mean()))
            tok_d.append(d.cpu())
            clean_ll.append(float(ll_c.double().mean()))
            agree += int((am_a == am_c).sum())
            n_tok += am_c.numel()
            le = layer_errors(h_a, h_c)
            lay_sum = le if lay_sum is None else [
                a + b for a, b in zip(lay_sum, le, strict=True)]
            lay_max = le if lay_max is None else [
                max(a, b) for a, b in zip(lay_max, le, strict=True)]
            del h_a, h_c
    n = len(seqs)
    mean = sum(seq_d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in seq_d) / (n - 1)) if n > 1 else float("inf")
    half = t975(n - 1) * sd / math.sqrt(n) if n > 1 else float("inf")
    allt = torch.cat(tok_d)
    lo, hi = mean - half, mean + half
    st = run.stats[op]
    ops = st.as_dict()
    for extra in ("max_rel_vs_exact", "torch_rel_vs_exact"):
        if hasattr(st, extra):
            ops[extra] = getattr(st, extra)
    rep = {
        "op": op,
        "sequences": n, "tokens_scored": int(allt.numel()),
        "clean_mean_ll_per_token": sum(clean_ll) / n,
        "mean_dll_per_token": mean,
        "ci95_dll_per_token": [lo, hi],
        "ci_method": f"paired over sequences, t with {n - 1} df",
        "token_level_mean_abs_dll": float(allt.abs().mean()),
        "token_level_max_abs_dll": float(allt.abs().max()),
        "greedy_agreement": agree / n_tok,
        "pass_mark_nats": PASS_NATS,
        "passes": bool(lo >= -PASS_NATS and hi <= PASS_NATS),
        "per_op": ops,
        "per_layer_rel_rms_mean": [x / n for x in (lay_sum or [])],
        "per_layer_rel_rms_max": lay_max or [],
        "per_layer_note": "index 0 = embeddings, i = output of decoder layer i, the last "
                          "after the final norm (Hugging Face output_hidden_states); "
                          "position 0 left out",
        "seconds": round(time.monotonic() - t0, 1),
    }
    if second is not None:
        rep["second_mark"] = second_mark(rep, second)
        rep["passes_both_marks"] = rep["passes"] and rep["second_mark"]["passes"]
    return rep


def self_check(model, tok, seqs, device: str) -> dict[str, Any]:
    """The replaced forwards in ``clean`` mode equal the untouched model bit for bit (for
    every operation but actrecip_fx, whose clean run is a W8A8 model by design)."""
    import torch

    ids = torch.tensor([seqs[0]], device=device)
    base, _, _ = forward(model, ids)
    out = {}
    for op in ("rsqrt_fx", "silu_asp"):
        run = Run(op)
        with replaced(model, run):
            ll, _, _ = forward(model, ids)
        out[op] = bool(torch.equal(ll, base))
    again, _, _ = forward(model, ids)
    out["untouched_twice"] = bool(torch.equal(again, base))
    return out


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """The options of ``tmi approx-check`` (and of ``python -m``)."""
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--ops", default="rsqrt_fx,silu_asp,actrecip_fx",
                    help=f"comma-separated, of {', '.join(OPS)}")
    ap.add_argument("--sequences", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, help="directory for <model>__<op>.json")
    ap.add_argument("--second-mark", action="store_true",
                    help="also apply the second mark: greedy agreement and last-layer error "
                         f"(defaults {SECOND_MARK['min_greedy_agreement']} / "
                         f"{SECOND_MARK['max_last_layer_rel_rms']}, from the control case)")
    ap.add_argument("--min-greedy", type=float, default=SECOND_MARK["min_greedy_agreement"],
                    help="second mark: least greedy next-token agreement")
    ap.add_argument("--max-last-layer", type=float,
                    default=SECOND_MARK["max_last_layer_rel_rms"],
                    help="second mark: largest relative RMS difference of the last hidden "
                         "state (mean over sequences)")


def register(sub: Any, common: argparse.ArgumentParser) -> None:
    """``tmi approx-check``."""
    s = sub.add_parser("approx-check", parents=[common],
                       help="clean model against one operation replaced by its hardware "
                            "definition (docs/APPROX_CHECK.md; needs agentsparse)")
    add_arguments(s)
    s.set_defaults(func=run)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m torch_model_injector.approx_check",
                                 description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    return run(ap.parse_args(argv))


def run(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ops = [o for o in args.ops.split(",") if o]
    bad = [o for o in ops if o not in OPS]
    if bad:
        raise SystemExit(f"unknown operation(s) {bad}; one of {OPS}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="eager",
                                                 device_map=args.device)
    model.eval()
    seqs = text_set(tok, args.sequences, args.seq_len)
    meta = {"model": args.model, "dtype": "bfloat16", "attn": "eager",
            "text_set": f"wikitext-2-raw-v1 test, {args.sequences} x {args.seq_len} tokens",
            "text_set_source": dict(TEXT_SET),
            "torch": torch.__version__, "device": torch.cuda.get_device_name(args.device)
            if args.device.startswith("cuda") else "cpu",
            "self_check": self_check(model, tok, seqs, args.device)}
    print(json.dumps(meta))
    failed = [k for k, ok in meta["self_check"].items() if not ok]
    if failed:  # every number below rests on the clean forwards being the model's own
        raise SystemExit(f"approx_check: self check failed: {', '.join(failed)} (the "
                         "replaced forwards in clean mode are not the untouched model); "
                         "no report written")
    tag = args.model.rstrip("/").split("/")[-1]
    second = ({"min_greedy_agreement": args.min_greedy,
               "max_last_layer_rel_rms": args.max_last_layer}
              if args.second_mark else None)
    for op in ops:
        res = {"meta": meta, **check(model, tok, op, seqs, args.device, second)}
        (out_dir / f"{tag}__{op}.json").write_text(json.dumps(res, indent=1))
        two = ""
        if second is not None:
            sm = res["second_mark"]
            two = (f"; second mark {'PASS' if sm['passes'] else 'FAIL'} (last layer "
                   f"{sm['last_layer_rel_rms']:.4f})")
        print(f"{tag} {op}: dll/token {res['mean_dll_per_token']:+.5f} "
              f"[{res['ci95_dll_per_token'][0]:+.5f}, {res['ci95_dll_per_token'][1]:+.5f}] "
              f"{'PASS' if res['passes'] else 'FAIL'}; greedy agree "
              f"{res['greedy_agreement']:.4f}{two}; {res['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
