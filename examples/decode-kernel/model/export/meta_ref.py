# Copyright 2026 The AgentSparse Authors. Licensed under the Apache License, Version 2.0.
#
# This file is a transcription, into PyTorch, of parts of ExecuTorch at tag v0.5.0
# (https://github.com/pytorch/executorch/tree/v0.5.0): the Llama model of
# examples/models/llama (llama_transformer.py: RMSNorm, attention, FeedForward; rope.py:
# precompute_freqs_cis, apply_scaling, apply_rotary_emb), the SpinQuant Hadamard placement
# of examples/models/llama/source_transformation/spin_quant.py, and the normalised
# Walsh-Hadamard transform of extension/llm/custom_ops/spinquant. Those parts are used
# under ExecuTorch's licence, reproduced here:
#
#   BSD License
#
#   For "ExecuTorch" software
#
#   Copyright (c) Meta Platforms, Inc. and affiliates.
#   Copyright 2023 Arm Limited and/or its affiliates.
#   Copyright (c) Qualcomm Innovation Center, Inc.
#   Copyright (c) 2023 Apple Inc.
#   Copyright (c) 2024 MediaTek Inc.
#
#   Redistribution and use in source and binary forms, with or without modification,
#   are permitted provided that the following conditions are met:
#
#    * Redistributions of source code must retain the above copyright notice, this
#      list of conditions and the following disclaimer.
#
#    * Redistributions in binary form must reproduce the above copyright notice,
#      this list of conditions and the following disclaimer in the documentation
#      and/or other materials provided with the distribution.
#
#    * Neither the name Meta nor the names of its contributors may be used to
#      endorse or promote products derived from this software without specific
#      prior written permission.
#
#   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
#   ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
#   WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
#   ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
#   (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
#   LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
#   ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
#   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
#   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# The ExecuTorch source files transcribed here also carry the line "Llama 2 is licensed
# under the LLAMA 2 Community License, Copyright (c) Meta Platforms, Inc. All Rights
# Reserved.", which refers to the Llama 2 model, not to this code. The model this file
# runs is Llama 3.2 (weights not included; read at run time from a checkpoint the user
# obtains under the Llama 3.2 Community License).
#
# The quantisation ops are called, not copied: PyTorch's torch.ops.quantized_decomposed
# (BSD 3-Clause). The way they are composed (per_token_dq) follows torchao v0.7.0's
# per_token_dynamic_quant and linear_forward_8da4w (https://github.com/pytorch/ao,
# BSD 3-Clause, Copyright 2023 Meta).
"""Meta's quantised reference arithmetic for the published SpinQuant checkpoint, rebuilt
in torch from Meta's public code (recipe.md section 3), for the one accuracy check.

Nothing here is installed from Meta's export tool chain (ExecuTorch and torchao are not
on any host this study may use, and installs are not allowed). What runs:

- the quantisation ops themselves are PyTorch's ``torch.ops.quantized_decomposed``
  (``torch/ao/quantization/fx/_decomposed.py``, the installed torch): exactly the ops
  torchao's ``linear_forward_8da4w`` and ExecuTorch's ``linear_forward_8da8w`` call:
  ``choose_qparams_per_token_asymmetric``, ``quantize_per_token``,
  ``dequantize_per_token`` (8-bit asymmetric per token, int8 [-128, 127]),
  ``dequantize_per_channel_group`` (4-bit weights, groups of 32, zero points 0) and
  ``dequantize_per_channel`` (the 8-bit head);
- the model around them is a transcription of ExecuTorch ``examples/models/llama``
  (v0.5.0): RMSNorm ``x * rsqrt(mean(x^2) + eps) * w`` in float32, interleaved rotary pairs
  with ``precompute_freqs_cis(use_scaled=True, scale_factor=32)``, float32 scaled
  dot-product attention with grouped KV heads, SwiGLU, and SpinQuant's R4 online
  Hadamard on the down projection's input (``inject_fast_hadamard_transform_native_for_
  spin_quant``: a normalised power-of-two Walsh-Hadamard transform);
- every floating tensor of the model rounded to bfloat16 once, then used in float32
  (``rounding="bf16"``, the default): ExecuTorch loads the checkpoint with
  ``load_state_dict(..., assign=True)`` (the file's float32 scales replace the modules'
  buffers, so ``QuantizedGroupEmbedding``'s float16 buffer is not used), then
  ``get_eager_model`` casts the whole model to the checkpoint's dtype, taken from its first
  tensor (bfloat16 in the published file), and only then ``-d fp32`` casts it back. So the
  group scales, the head and embedding scales and the rotary ``cos``/``sin`` tables are
  bfloat16 values (traced in the source by a review; recipe.md 3.2).
  ``rounding="legacy"`` is this file's first version (float32 scales and tables, a float16
  embedding scale), kept to reproduce run 1.

The installed torch's ``choose_qparams_per_token_asymmetric`` returns float64 scales
(PyTorch 2.5, current when Meta exported, returned float32): a difference in the last
bits of the activation scale, recorded in recipe.md.
"""

from __future__ import annotations

import math

import torch
import torch.ao.quantization.fx._decomposed  # noqa: F401  (registers the ops)
import torch.nn.functional as Fn

QD = torch.ops.quantized_decomposed


def per_token_dq(x: torch.Tensor) -> torch.Tensor:
    """torchao ``per_token_dynamic_quant``: quantise and dequantise per token."""
    s, z = QD.choose_qparams_per_token_asymmetric(x, torch.int8)
    q = QD.quantize_per_token(x, s, z, -128, 127, torch.int8)
    return QD.dequantize_per_token(q, s, z, -128, 127, torch.int8, x.dtype).to(x.dtype)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalised Walsh-Hadamard transform of the last axis (ExecuTorch's simple impl)."""
    n = x.shape[-1]
    lead = x.shape[:-1]
    step = 1
    while step < n:
        y = x.reshape(*lead, n // (2 * step), 2, step)
        a, b = y[..., 0, :], y[..., 1, :]
        x = torch.stack([a + b, a - b], dim=-2).reshape(*lead, n)
        step *= 2
    lg = int(math.log2(n))
    inv = torch.tensor(1.0, dtype=x.dtype) / (torch.tensor(float(1 << (lg // 2)), dtype=x.dtype)
                                              * (torch.tensor(math.sqrt(2), dtype=x.dtype)
                                                 if lg % 2 else torch.tensor(1.0, dtype=x.dtype)))
    return x * inv.to(x.device)


def apply_scaling(freqs: torch.Tensor, scale_factor: int) -> torch.Tensor:
    low, high, old = 1, 4, 8192
    lo_wl, hi_wl = old / low, old / high
    out = []
    for f in freqs:
        wl = 2 * math.pi / f
        if wl < hi_wl:
            out.append(f)
        elif wl > lo_wl:
            out.append(f / scale_factor)
        else:
            sm = (old / wl - low) / (high - low)
            out.append((1 - sm) * f / scale_factor + sm * f)
    return torch.tensor(out, dtype=freqs.dtype)


def freqs_cis(dim: int, end: int, theta: float, scale_factor: int = 32):
    fr = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    fr = apply_scaling(fr, scale_factor)
    a = torch.outer(torch.arange(end), fr).float()
    return torch.cos(a), torch.sin(a)


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x [n, heads, hd]``; pairs (2i, 2i+1), ExecuTorch apply_rotary_emb."""
    xr, xi = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack([xr * c - xi * s, xr * s + xi * c], dim=-1).flatten(-2)


class MetaRef:
    """The published checkpoint run as ExecuTorch's eager model would (module docs)."""

    def __init__(self, sd: dict, params: dict, *, device: str, hadamard: bool = True,
                 rounding: str = "bf16") -> None:
        dv = torch.device(device)
        if rounding not in ("bf16", "legacy"):
            raise ValueError(rounding)
        bf = rounding == "bf16"

        def sc(x):
            x = x.float()
            return x.bfloat16().float() if bf else x

        self.dev, self.hadamard = dv, hadamard
        self.p = params
        self.L, self.D = params["n_layers"], params["dim"]
        self.H, self.KV = params["n_heads"], params["n_kv_heads"]
        self.HD = self.D // self.H
        self.eps = params["norm_eps"]
        self.w = {}
        for ly in range(self.L):
            for nm in ("attention.wq", "attention.wk", "attention.wv", "attention.wo",
                       "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"):
                k = f"layers.{ly}.{nm}"
                self.w[k] = QD.dequantize_per_channel_group(
                    sd[k + ".weight"].to(torch.int8), sc(sd[k + ".scales"]), None,
                    -8, 7, torch.int8, 32, torch.float32).to(dv)
            for nm in ("attention_norm", "ffn_norm"):
                self.w[f"layers.{ly}.{nm}"] = sd[f"layers.{ly}.{nm}.weight"].float().to(dv)
        self.w["norm"] = sd["norm.weight"].float().to(dv)
        self.w["output"] = QD.dequantize_per_channel(
            sd["output.weight"].to(torch.int8), sc(sd["output.scales"].reshape(-1)),
            torch.zeros(sd["output.scales"].numel()), 0, -128, 127, torch.int8,
            out_dtype=torch.float32).to(dv)
        es = sd["tok_embeddings.scales"].reshape(-1)
        es = sc(es) if bf else es.half().float()
        self.emb = (sd["tok_embeddings.weight"].float() * es[:, None]).to(dv)
        cs = freqs_cis(self.HD, 8192, params["rope_theta"])
        self.cos, self.sin = ((t.bfloat16().float() if bf else t).to(dv) for t in cs)

    def norm(self, x, w):
        return (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps)) * w

    def lin(self, x, k):
        return Fn.linear(per_token_dq(x), self.w[k])

    @torch.no_grad()
    def forward(self, toks: torch.Tensor) -> torch.Tensor:
        n = toks.shape[0]
        h = self.emb[toks]
        cos, sin = self.cos[:n], self.sin[:n]
        g = self.H // self.KV
        for ly in range(self.L):
            p = f"layers.{ly}."
            x = self.norm(h, self.w[p + "attention_norm"])
            q = self.lin(x, p + "attention.wq").view(n, self.H, self.HD)
            k = self.lin(x, p + "attention.wk").view(n, self.KV, self.HD)
            v = self.lin(x, p + "attention.wv").view(n, self.KV, self.HD)
            q, k = rope_interleaved(q, cos, sin), rope_interleaved(k, cos, sin)
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
            o = Fn.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                                v.transpose(0, 1)[None], is_causal=True)
            o = o[0].transpose(0, 1).reshape(n, self.D)
            h = h + self.lin(o, p + "attention.wo")
            x = self.norm(h, self.w[p + "ffn_norm"])
            a = Fn.silu(self.lin(x, p + "feed_forward.w1")) * self.lin(x, p + "feed_forward.w3")
            if self.hadamard:
                a = fwht(a)
            h = h + self.lin(a, p + "feed_forward.w2")
        x = self.norm(h, self.w["norm"])
        return Fn.linear(per_token_dq(x), self.w["output"])


__all__ = ["MetaRef", "fwht", "freqs_cis", "per_token_dq", "rope_interleaved"]
