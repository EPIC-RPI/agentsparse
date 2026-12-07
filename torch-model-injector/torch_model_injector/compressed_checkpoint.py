"""A published W8A8 checkpoint (compressed-tensors ``int-quantized``) as the integer reference.

``load_model(path)`` builds the Hugging Face model of a checkpoint such as
``neuralmagic/Meta-Llama-3.1-8B-Instruct-quantized.w8a8`` without its quantizer (no
``compressed-tensors`` package is needed) and keeps every quantized ``nn.Linear``'s stored
int8 codes and scales as they are, on the module (``STORED_ATTR``). When the fixed-point
path is attached (a shared spec with ``quant``, ``fixed_point.FixedPointLinear``), the
target takes those codes instead of quantizing its float weight: no re-quantization, so
the codes the published model was calibrated with (GPTQ moved about 10 to 17 % of them
away from ``round(w / s)``) are the codes the injector and the hardware multiply.

What is supported (``read_scheme`` refuses anything else, naming the field): one config
group targeting ``Linear``; weights int8, symmetric, ``strategy: channel`` (one scale per
output row), static; input activations int8, symmetric, ``strategy: token``, dynamic, or
absent (weight-only); no output activations, no KV-cache scheme, no sparsity, no zero
points (a stored ``weight_zero_point`` must be all zeros). Layers named in ``ignore``
(``lm_head``) and everything that is not a quantized ``Linear`` (embeddings, norms) stay in
the float dtype the checkpoint stores.

The module's float ``weight`` is the dequantized view ``codes * scale`` rounded to the
model dtype: a float run of the loaded model is therefore a weight-only (W8A16) model, not
the checkpoint's arithmetic; the integer run is the shared spec's fixed-point path.

What the injector computes on that path, and where it differs from the checkpoint's
reference runtime (vLLM's compressed-tensors W8A8 int8 scheme), is in
``docs/W8A8_CHECKPOINT.md``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .sharedspec import QuantSpec, SpecError

#: attribute of an ``nn.Linear`` holding its stored codes (``StoredWeight``)
STORED_ATTR = "tmi_stored_weight"
CONFIG_KEY = "quantization_config"
#: where the loaded model's config keeps the checkpoint's quantization config (renamed, so
#: transformers and lm-eval do not look for a quantizer)
KEPT_KEY = "tmi_compressed_checkpoint"


# --------------------------------------------------------------------------- scheme
@dataclass(frozen=True)
class CheckpointScheme:
    """The supported subset of a compressed-tensors quantization config, checked."""

    weight_bits: int
    activation_bits: int | None  # None: weight-only checkpoint
    targets: tuple[str, ...]
    ignore: tuple[str, ...]
    raw: dict[str, Any] = field(compare=False)

    def describe(self) -> dict[str, Any]:
        act = (
            None
            if self.activation_bits is None
            else f"int{self.activation_bits} symmetric per token, dynamic"
        )
        return {
            "format": self.raw.get("format"),
            "quant_method": self.raw.get("quant_method"),
            "weights": f"int{self.weight_bits} symmetric per output channel, static (stored)",
            "input_activations": act,
            "targets": list(self.targets),
            "ignore": list(self.ignore),
        }


def _want(cond: bool, what: str) -> None:
    if not cond:
        raise SpecError(f"compressed-tensors checkpoint: {what} (supported: int8 weights per "
                        "channel, int8 activations per token, symmetric; see "
                        "torch_model_injector.compressed_checkpoint)")


def read_scheme(config: dict[str, Any]) -> CheckpointScheme:
    """Check a model config's ``quantization_config`` against the supported subset."""
    qc = config.get(CONFIG_KEY) if CONFIG_KEY in config else config.get(KEPT_KEY)
    _want(isinstance(qc, dict), "the config has no quantization_config")
    _want(qc.get("quant_method") == "compressed-tensors",
          f"quant_method {qc.get('quant_method')!r}, not 'compressed-tensors'")
    _want(qc.get("format") == "int-quantized", f"format {qc.get('format')!r}, not 'int-quantized'")
    _want(not qc.get("kv_cache_scheme"), "a kv_cache_scheme is set")
    _want(not qc.get("sparsity_config"), "a sparsity_config is set")
    groups = qc.get("config_groups") or {}
    _want(len(groups) == 1, f"{len(groups)} config groups, expected one")
    (group,) = groups.values()
    targets = tuple(group.get("targets") or ())
    _want(targets == ("Linear",), f"group targets {list(targets)}, expected ['Linear']")
    w = group.get("weights") or {}
    _want(w.get("type") == "int" and w.get("num_bits") == 8, "weights are not int8")
    _want(w.get("symmetric") is True, "weights are not symmetric")
    _want(w.get("strategy") == "channel", f"weight strategy {w.get('strategy')!r}, not 'channel'")
    _want(not w.get("dynamic"), "weights are dynamic")
    _want(w.get("group_size") in (None, -1) and w.get("block_structure") is None,
          "weights have groups or blocks")
    _want(not w.get("actorder"), "weights have an activation order (permutation)")
    _want(group.get("output_activations") is None, "output activations are quantized")
    a = group.get("input_activations")
    bits = None
    if a is not None:
        _want(a.get("type") == "int" and a.get("num_bits") == 8, "input activations are not int8")
        _want(a.get("symmetric") is True, "input activations are not symmetric")
        _want(a.get("strategy") == "token",
              f"input activation strategy {a.get('strategy')!r}, not 'token'")
        _want(a.get("dynamic") is True, "input activations are static (stored scales)")
        bits = 8
    return CheckpointScheme(8, bits, targets, tuple(qc.get("ignore") or ()), qc)


def _local_config(model_id: str) -> Path | None:
    """``config.json`` of a local directory or of a hub id already in the cache (no network)."""
    p = Path(model_id)
    if p.is_dir():
        f = p / "config.json"
        return f if f.is_file() else None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        return None
    try:
        hit = try_to_load_from_cache(model_id, "config.json")
    except Exception:  # not a repository id
        return None
    return Path(hit) if isinstance(hit, str) else None


def compressed_config(model_id: str) -> dict[str, Any] | None:
    """The model's ``quantization_config`` when it is a compressed-tensors checkpoint found
    locally, else None (any other model, or one not on disk)."""
    f = _local_config(model_id)
    if f is None:
        return None
    try:
        cfg = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    qc = cfg.get(CONFIG_KEY)
    if isinstance(qc, dict) and qc.get("quant_method") == "compressed-tensors":
        return qc
    return None


def resolve_dir(model_id: str) -> Path:
    """The checkpoint directory (a local path, or the hub snapshot in the cache)."""
    f = _local_config(model_id)
    if f is not None:
        return f.parent
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"]))


# --------------------------------------------------------------------------- tensors
def iter_tensors(root: str | Path) -> Iterator[tuple[str, str, torch.Tensor]]:
    """``(shard, name, tensor)`` for every stored tensor, one shard at a time (CPU)."""
    from safetensors import safe_open

    root = Path(root)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = sorted(p.name for p in root.glob("*.safetensors"))
    if not shards:
        raise SpecError(f"{root}: no safetensors files")
    for shard in shards:
        with safe_open(str(root / shard), "pt") as h:
            for name in h.keys():  # noqa: SIM118  (a safetensors handle, not a dict)
                yield shard, name, h.get_tensor(name)


@dataclass
class StoredWeight:
    """One quantized ``nn.Linear`` of the checkpoint, as stored."""

    codes: torch.Tensor  # int8 (out, in)
    scale: torch.Tensor  # float32 (out, 1): the stored scale widened exactly
    scale_dtype: str  # as stored, e.g. "bfloat16"
    shard: str
    #: the checkpoint's input activation bits (8: int8 per token); None: weight-only, no
    #: activation rule stated, so the shared spec's input is not checked against one
    activation_bits: int | None = 8

    @property
    def min_code(self) -> int:
        return int(self.codes.min())

    @property
    def max_code(self) -> int:
        return int(self.codes.max())

    def describe(self) -> dict[str, Any]:
        return {
            "weights": "stored codes (compressed-tensors checkpoint), not re-quantized",
            "scale_dtype": self.scale_dtype,
            "shard": self.shard,
            "min_code": self.min_code,
            "max_code": self.max_code,
        }

    def for_spec(self, qw: QuantSpec, qin: QuantSpec, cell: bool,
                 name: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        """``(w_int, w_scale)`` for ``FixedPointLinear``, refused when the shared spec does
        not describe these codes (int8 symmetric per row; int8 per-token inputs unless the
        checkpoint is weight-only)."""
        where = name or "target"
        if (qw.dtype, qw.scheme, qw.scale) != ("int8", "symmetric", "per_row_absmax"):
            raise SpecError(
                f"{where}: the checkpoint stores int8 symmetric per-channel weight codes; the "
                f"shared spec's weight is {qw.to_json()} (use int8, symmetric, per_row_absmax)")
        if self.activation_bits is not None and (
                qin.dtype, qin.scheme, qin.scale) != ("int8", "symmetric", "per_row_absmax"):
            raise SpecError(
                f"{where}: the checkpoint's activations are int8 symmetric per token; the "
                f"shared spec's input is {qin.to_json()} (use int8, symmetric, per_row_absmax)")
        if cell and self.min_code < -qw.qmax:
            raise SpecError(
                f"{where}: the stored codes use {self.min_code}, outside the cell twin's operand "
                f"range of +-{qw.qmax}; the checkpoint runs with exact products only")
        return self.codes, self.scale


def stored_weight(codes: torch.Tensor, scale: torch.Tensor, shard: str = "",
                  zero_point: torch.Tensor | None = None, name: str = "") -> StoredWeight:
    """Check one layer's stored tensors and wrap them (codes int8 (out, in), scale (out, 1))."""
    _want(codes.dtype == torch.int8, f"{name}.weight is {codes.dtype}, not int8")
    _want(codes.dim() == 2, f"{name}.weight has {codes.dim()} dimensions")
    _want(tuple(scale.shape) in ((codes.shape[0], 1), (codes.shape[0],)),
          f"{name}.weight_scale has shape {tuple(scale.shape)}, expected ({codes.shape[0]}, 1)")
    _want(scale.is_floating_point() and bool(torch.isfinite(scale).all())
          and bool((scale > 0).all()), f"{name}.weight_scale is not finite and positive")
    if zero_point is not None:
        _want(not bool(zero_point.any()), f"{name}.weight_zero_point is not all zeros")
    return StoredWeight(codes.contiguous(), scale.reshape(-1, 1).float(),
                        str(scale.dtype).removeprefix("torch."), shard)


# --------------------------------------------------------------------------- inventory
def _kind(name: str) -> str:
    """``self_attn.q_proj.weight`` for ``model.layers.7.self_attn.q_proj.weight``."""
    parts = name.split(".")
    if len(parts) > 3 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        return ".".join(parts[3:])
    return name


def inventory(root: str | Path) -> dict[str, Any]:
    """What the checkpoint stores, per tensor kind (layer index dropped): count, dtype, shape;
    for int8 codes the range, how many are -128 and how many rows reach |q| of 127 or 128;
    for scales their range. Reads every tensor once (CPU)."""
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    scheme = read_scheme(cfg)
    kinds: dict[str, dict[str, Any]] = {}
    for _shard, name, t in iter_tensors(root):
        k = kinds.setdefault(_kind(name), {"count": 0, "dtype": str(t.dtype).removeprefix(
            "torch."), "shape": list(t.shape)})
        k["count"] += 1
        if t.dtype == torch.int8:
            ti = t.to(torch.int16)
            k["min"] = min(k.get("min", 127), int(ti.min()))
            k["max"] = max(k.get("max", -128), int(ti.max()))
            k["codes"] = k.get("codes", 0) + t.numel()
            k["codes_eq_-128"] = k.get("codes_eq_-128", 0) + int((ti == -128).sum())
            peak = ti.abs().amax(dim=1)
            k["rows"] = k.get("rows", 0) + t.shape[0]
            k["rows_reaching_127_or_128"] = k.get("rows_reaching_127_or_128", 0) + int(
                (peak >= 127).sum())
        elif name.endswith(("_scale", "_zero_point")):
            tf = t.float()
            k["min"] = min(k.get("min", float("inf")), float(tf.min()))
            k["max"] = max(k.get("max", float("-inf")), float(tf.max()))
    return {"scheme": scheme.describe(), "tensors": dict(sorted(kinds.items()))}


def inventory_markdown(inv: dict[str, Any]) -> str:
    """``inventory`` as a Markdown table."""
    lines = ["| tensor (per layer) | count | dtype | shape | values |", "|---|---|---|---|---|"]
    for kind, k in inv["tensors"].items():
        if "codes" in k:
            vals = (f"codes {k['min']}..{k['max']}; -128: {k['codes_eq_-128']:,} of "
                    f"{k['codes']:,}; rows reaching 127/128: {k['rows_reaching_127_or_128']:,} "
                    f"of {k['rows']:,}")
        elif "min" in k:
            vals = f"{k['min']:.3e}..{k['max']:.3e}"
        else:
            vals = "float, as in the model"
        shape = "x".join(str(s) for s in k["shape"])
        lines.append(f"| `{kind}` | {k['count']} | {k['dtype']} | {shape} | {vals} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- loading
def load_model(
    model_id: str,
    *,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype = "bfloat16",
    attn_implementation: str = "eager",
    float_weights: bool = True,
) -> nn.Module:
    """The checkpoint's causal LM on ``device``: float tensors as stored (cast to ``dtype``),
    every quantized ``nn.Linear`` with its stored codes on ``STORED_ATTR`` and the
    dequantized view ``codes * scale`` (in ``dtype``) as its float weight.

    ``float_weights=False`` keeps no float view (an 8B model then needs about 9 GB instead
    of 23 GB): the quantized linears run only on the fixed-point path, and a float forward
    through one of them raises ``SpecError``.

    The model is built on the meta device and its tensors assigned from the shards, so no
    random initialisation runs; modules whose non-persistent buffers are not in the
    checkpoint (the rotary embedding) are rebuilt from the config on the CPU and moved,
    as ``from_pretrained`` computes them."""
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    root = resolve_dir(model_id)
    raw_cfg = json.loads((root / "config.json").read_text())
    scheme = read_scheme(raw_cfg)
    dt = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    device = torch.device(device)
    config = AutoConfig.from_pretrained(str(root))
    if hasattr(config, CONFIG_KEY):
        delattr(config, CONFIG_KEY)
    setattr(config, KEPT_KEY, scheme.raw)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, dtype=dt, attn_implementation=attn_implementation)
    linears = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    params = dict(model.named_parameters())
    pending: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for shard, name, t in iter_tensors(root):
        base, _, leaf = name.rpartition(".")
        if base in linears and leaf in ("weight", "weight_scale", "weight_zero_point") and (
            leaf != "weight" or t.dtype == torch.int8
        ):
            pending.setdefault(base, {"shard": shard})[leaf] = t  # installed once all are read
            continue
        if name not in params:
            raise SpecError(f"{root}: tensor {name} matches no parameter of "
                            f"{type(model).__name__}")
        _set_param(model, name, t.to(device=device, dtype=dt if t.is_floating_point()
                                     else t.dtype))
        seen.add(name)
    incomplete = sorted(b for b, e in pending.items() if not {"weight", "weight_scale"} <= set(e))
    if incomplete:
        raise SpecError(f"{root}: quantized layers without codes or scales: {incomplete}")
    while pending:  # a layer's tensors may sit in different shards
        base, entry = pending.popitem()
        _install(linears[base], base, entry, device, dt, float_weights,
                 scheme.activation_bits)
        seen.add(f"{base}.weight")
    missing = sorted(set(params) - seen)
    if missing and getattr(config, "tie_word_embeddings", False) and missing == [
        "lm_head.weight"
    ]:
        model.tie_weights()
        missing = []
    if missing:
        raise SpecError(f"{root}: no stored tensor for {missing[:6]}")
    _rebuild_buffers(model, config, device)
    quantized = [n for n, m in linears.items() if hasattr(m, STORED_ATTR)]
    ignored = [n for n in linears if n not in quantized]
    for n in ignored:
        if not any(n == i or n.endswith("." + i) for i in scheme.ignore):
            raise SpecError(f"{root}: Linear {n} is float but not in the config's ignore list")
    model.config._name_or_path = str(root)
    gen = root / "generation_config.json"
    if gen.is_file():
        model.generation_config = GenerationConfig.from_pretrained(str(root))
    model.eval()
    model.tmi_checkpoint = {  # type: ignore[attr-defined]
        "path": str(root), **scheme.describe(), "quantized_linears": len(quantized),
        "float_linears": ignored}
    return model


def _install(linear: nn.Linear, name: str, entry: dict[str, Any], device: torch.device,
             dtype: torch.dtype, float_weights: bool = True,
             activation_bits: int | None = 8) -> None:
    sw = stored_weight(entry["weight"], entry["weight_scale"], entry["shard"],
                       entry.get("weight_zero_point"), name)
    sw.activation_bits = activation_bits
    _want(tuple(sw.codes.shape) == (linear.out_features, linear.in_features),
          f"{name}.weight shape {tuple(sw.codes.shape)} does not match the Linear")
    sw.codes = sw.codes.to(device)
    sw.scale = sw.scale.to(device)
    if float_weights:
        w = (sw.codes.float() * sw.scale).to(dtype)
    else:  # shape and dtype only; a float forward is refused
        w = torch.empty(sw.codes.shape, dtype=dtype, device="meta")
        linear.register_forward_pre_hook(_no_float_forward(name))
    linear.weight = nn.Parameter(w, requires_grad=False)
    setattr(linear, STORED_ATTR, sw)


def _no_float_forward(name: str) -> Any:
    def hook(module: nn.Module, args: Any) -> None:
        raise SpecError(
            f"{name}: the compressed checkpoint was loaded without float weights "
            "(float_weights=False); its quantized linears run only on the fixed-point path "
            "(a shared spec with quant, and a module policy on the targets)")
    return hook


def _set_param(model: nn.Module, name: str, value: torch.Tensor) -> None:
    owner, _, leaf = name.rpartition(".")
    mod = model.get_submodule(owner) if owner else model
    old = getattr(mod, leaf)
    if tuple(old.shape) != tuple(value.shape):
        raise SpecError(f"tensor {name}: stored shape {tuple(value.shape)}, model expects "
                        f"{tuple(old.shape)}")
    setattr(mod, leaf, nn.Parameter(value, requires_grad=False))


def _rebuild_buffers(model: nn.Module, config: Any, device: torch.device) -> None:
    """Modules left with meta buffers (computed at construction, not stored) are rebuilt
    from the config on the CPU and moved to ``device``."""
    for name, mod in list(model.named_modules()):
        if not any(b.is_meta for b in mod.buffers(recurse=False)):
            continue
        try:
            fresh = type(mod)(config=config)
        except TypeError as e:
            raise SpecError(f"module {name} ({type(mod).__name__}) has buffers that are not "
                            f"stored and cannot be rebuilt from the config: {e}") from None
        owner, _, leaf = name.rpartition(".")
        parent = model.get_submodule(owner) if owner else model
        setattr(parent, leaf, fresh.to(device))
    left = [n for n, b in model.named_buffers() if b.is_meta]
    if left:
        raise SpecError(f"buffers still on the meta device: {left[:4]}")


__all__ = [
    "STORED_ATTR",
    "CheckpointScheme",
    "StoredWeight",
    "compressed_config",
    "inventory",
    "inventory_markdown",
    "iter_tensors",
    "load_model",
    "read_scheme",
    "resolve_dir",
    "stored_weight",
]
