"""Fixed-point evaluation: the accuracy of the integer design, not of the float policy.

A *shared specification* (``spec.json`` at a study root, read by both the policy side
and the hardware unit's ``config.py``) states what must agree between them::

    {"format": 1,
     "params": {"K": 704, "N_IN": 5632},
     "quant": {"input":  {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
               "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}},
     "arithmetic": {"cell": "exact"}}

``params`` fill policy configuration fields of the same name (case-insensitive: ``K``
fills ``k``); a field set to a *different* value in the policy spec is an error, so a
parameter shared with the hardware has one source. ``quant`` and ``arithmetic`` select
the fixed-point path for every ``nn.Linear`` target a module policy is injected into:

1. **Entry.** The input is quantized when it reaches the target, *before* the policy
   acts, so the policy selects among the values the unit sees (the injector hands the
   policy ``q · scale`` in float32).
2. **Unit.** The policy calls ``module(x)``; the target is a ``FixedPointLinear`` that
   quantizes what arrives (identical integers when the policy only masks), multiplies
   integer activations by integer weights and accumulates exactly, then dequantizes
   (``s_in · s_w · acc`` in float32, in the order the law fixes) and adds any bias in
   float. With ``"cell": "exact"`` the products are exact; with ``"cell":
   "module:function"`` each product is ``function(a, b)`` — the arithmetic cell's
   bit-accurate Python twin, called on signed integer NumPy arrays (``int64``) and
   expected to return integer products elementwise.

Cell parameters (optional, still format 1): ``"arithmetic": {"cell": "module:function",
"params": {"K": 4, "CORR": 0}}`` calls the twin as ``function(a, b, K=4, CORR=0)`` —
keyword arguments with exactly these names, so one parameterized twin serves every
variant. ``params`` is an object of JSON scalars (string, number, boolean; not null)
whose keys are Python identifiers other than ``a`` and ``b``; it needs a non-exact cell.
The cell's identity everywhere (its lookup table, ``describe()``, the result record's
``variant``) is ``SharedSpec.cell_label``: ``module:function`` without parameters, else
``module:function[CORR=0,K=4]`` (parameters sorted by name, values as JSON).

Quantization (``symmetric``): ``qmax = 2**(bits-1) - 1`` (int8: ±127; -128 unused),
``s = absmax / qmax`` (``s = 1`` where absmax is 0), and the codes and the epilogue by the
spec's linear law (``quant.law``, ``sharedspec.LAWS``). ``vllm`` (the default since
2026-11-24; the published W8A8 checkpoint's reference runtime, ``docs/W8A8_CHECKPOINT.md``):
input codes ``clamp(round_half_even(x * fl32(qmax / absmax)), -qmax, qmax)``, one reciprocal
per scale group and a multiply per element, and the output ``s_x * fl32(s_w * fl32(acc))``
(for ``0 < absmax < qmax / FLT_MAX`` the reciprocal is +inf and the codes are the signs
times ``qmax``, zeros 0, as in the reference runtime: ``sharedspec.multiply_codes``). An
operand with a NaN or +-inf is refused (``ValueError``) under both laws.
``div`` (the law before, selectable by name): ``clamp(round_half_even(x / s), -qmax, qmax)``
and ``fl32(acc) * fl32(s_x * s_w)``. Weights quantized here (not stored codes) are divided
under both laws. ``per_tensor_absmax``: one scale over the whole array. For
``input`` that is everything one forward call passes (batch × window tokens), so a
token's scale depends on its neighbours; a unit that sees one vector at a time is
``per_row_absmax``. ``per_row_absmax``: one scale per last-dimension vector — per token
for ``input``, per output row (``weight[o, :]``) for ``weight``.

Exactness: with both operands of at most 8 bits the exact products run as int8
tensor-core matmuls with int32 partial sums short enough not to overflow, summed in int64
(``intkernels.int8_matmul``; float64 on the CPU). Wider operands run in float32 over input
chunks short enough that every partial sum stays below 2**24 (exact), with TF32 disabled,
and chunks are summed in float64.

Cells (``cell_mode``): with operands of at most 8 bits the cell is tabulated once over all
``(2 qmax + 1)²`` operand pairs. ``table`` (the default) executes the table as the exact
matmul plus one indicator matmul per activation value whose error row ``T - a·b`` is
non-zero (``intkernels.table_matmul``): exact, and 15.8x faster in cell time than ``gather``
(which reads one table entry per multiply-accumulate; kept as the reference) on TinyLlama's
22 ``down_proj`` targets, wikitext ``--limit 8``, an RTX A6000 (33.6 s to 2.1 s per target,
the same perplexity to every digit). ``direct`` calls the
cell on broadcast NumPy operand blocks (slow; restrict it to a few targets with
``cell_targets``). In ``gather`` and ``direct``, when ``cell(0, b) == 0`` for all ``b``,
only the non-zero inputs of each vector are visited.

Cells from their netlist (``netlist.py``, ``docs/NETLIST_EMULATION.md``): given the cell's
netlist manifest (``cell_netlist``, ``tmi eval --cell-netlist``) whose equivalence check
passed, two more modes evaluate a cell of any width bit-exactly at model scale:
``correction`` (the exact integer matmul plus ``sum E[bits of x, bits of w]``, for a cell
proved to be ``a*b + E`` with ``E`` over at most 16 operand bits) and ``bitslice`` (the gate
netlist evaluated 32 products per word, generated CUDA kernel or the torch fallback). With
a netlist, ``auto`` is ``table`` for operands of at most 8 bits, else ``correction`` when
the form is proved, else ``bitslice``.

Every call is checked: ``check_rows`` input vectors (default 2) against up to 16 outputs
are recomputed with the cell's NumPy twin itself (exact products in ``exact`` mode) and must
equal the fast path bit for bit, or the call raises. ``describe()`` reports the count.
"""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import importlib
import inspect
import sys
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .compressed_checkpoint import STORED_ATTR
from .intkernels import (
    embedding_tables,
    int8_matmul,
    int16_matmul,
    key_table_matmul,
    residual_table,
    table_matmul,
)
from .sharedspec import (  # noqa: F401  (re-exported: the parser's old home)
    SCALES,
    SCHEMES,
    SPEC_FORMAT,
    QuantSpec,
    SharedSpec,
    SpecError,
    cell_label,
    is_shared_spec,
    load_shared_spec,
)

TABLE_MAX_BITS = 8
F32_EXACT = 2**24
CELL_MODES = ("auto", "table", "gather", "direct", "correction", "bitslice")
NETLIST_MODES = ("correction", "bitslice")
EMU_BACKENDS = ("auto", "cuda", "torch")
CHECK_COLUMNS = 16


# --------------------------------------------------------------------------- spec
# The parser is ``sharedspec`` (torch-free; the hardware framework's bridge uses it too).


def apply_params(policy_spec: Any, params: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Fill policy config fields named in ``params`` (exact name, else case-insensitive).

    Returns the new policy spec (same shape as given) and ``{field: value}`` taken. A
    field the policy spec already sets to a different value is a ``SpecError``.
    """
    from .policies import get_policy
    from .spec import describe_policy

    if not params:
        return policy_spec, {}
    if isinstance(policy_spec, dict) and "clauses" in policy_spec:
        clauses, wrap = policy_spec["clauses"], "clauses"
    elif isinstance(policy_spec, list):
        clauses, wrap = policy_spec, "list"
    else:
        clauses, wrap = [policy_spec], "one"
    taken: dict[str, Any] = {}
    out = []
    for i, clause in enumerate(clauses):
        if not isinstance(clause, dict) or "policy" not in clause:
            out.append(clause)
            continue
        try:
            fields = [p["name"] for p in describe_policy(get_policy(clause["policy"]))["params"]]
        except KeyError as e:
            raise SpecError(str(e.args[0])) from None
        config = dict(clause.get("config") or {})
        for fname in fields:
            key = (
                fname
                if fname in params
                else next((p for p in params if p.lower() == fname.lower()), None)
            )
            if key is None:
                continue
            value = params[key]
            if fname in config and config[fname] != value:
                raise SpecError(
                    f"clause {i} ({clause['policy']}): config {fname}={config[fname]!r} "
                    f"disagrees with the shared spec's {key}={value!r}; set it in one place"
                )
            config[fname] = value
            taken[fname] = value
        out.append({**clause, "config": config})
    if wrap == "clauses":
        return {**policy_spec, "clauses": out}, taken
    return (out if wrap == "list" else out[0]), taken


# --------------------------------------------------------------------------- arithmetic
def quantize(t: torch.Tensor, q: QuantSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q_values, scale)``: integer-valued float32 tensor and a broadcastable scale. The
    codes follow ``q.codes`` (``sharedspec.quantize_array`` is the NumPy golden of both)."""
    codes, scale, _ = quantize_parts(t, q)
    return codes, scale


def quantize_parts(t: torch.Tensor, q: QuantSpec
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(q_values, scale, inverse)``: :func:`quantize` and, for ``multiply`` codes (law
    ``vllm``), the reciprocal ``fl32(qmax / absmax)`` the codes were made with (0 where
    absmax is 0, +inf in the degenerate range ``sharedspec`` describes; ``None`` for
    ``divide`` codes), broadcastable as the scale is. A capture
    stores it (``input_inverse``, capture format 2): a per-tensor scale does not give it
    back exactly."""
    x = t.float()
    per_tensor = q.scale == "per_tensor_absmax"
    amax = x.abs().amax() if per_tensor else x.abs().amax(dim=-1, keepdim=True)
    # Divide tensor by tensor: `amax / int` is a true division on CPU but a multiplication
    # by fl32(1/qmax) on CUDA, which moves a few scales by one ulp and with them a few
    # integers. The hardware side reproduces this rule exactly (float32 division).
    if not bool(torch.isfinite(amax).all()):  # a NaN or +-inf in the operand, any law
        raise ValueError("an operand is not finite (NaN or +-inf elements): no code is "
                         "made from it (sharedspec, non-finite operands)")
    qmax = torch.tensor(float(q.qmax), dtype=amax.dtype, device=amax.device)
    pos = amax > 0
    scale = torch.where(pos, amax / qmax, torch.ones_like(amax))
    if q.codes == "multiply":  # law vllm: one reciprocal per group, a multiply per element
        # r = +inf in the degenerate range 0 < absmax < qmax / FLT_MAX; its 0 * inf = NaN
        # is code 0 and +-inf saturates (``sharedspec.multiply_codes``, the definition)
        inv = torch.where(pos, qmax / torch.where(pos, amax, torch.ones_like(amax)),
                          torch.zeros_like(amax))
        v = x * inv
        v = torch.where(torch.isnan(v) & (x == 0), torch.zeros_like(v), v)
        return torch.round(v).clamp_(-q.qmax, q.qmax), scale, inv
    if q.codes != "divide":
        raise SpecError(f"code rule {q.codes!r}: one of divide, multiply")
    return torch.round(x / scale).clamp_(-q.qmax, q.qmax), scale, None


@contextlib.contextmanager
def _ieee_fp32() -> Iterator[None]:
    """Plain FP32 matmul (no TF32, no reduced-precision CPU paths) for exact integer sums."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_float32_matmul_precision(prec)


def exact_int_matmul(xq: torch.Tensor, wq: torch.Tensor, max_product: int) -> torch.Tensor:
    """``xq @ wq.T`` for integer-valued operands, exactly, as float64 ``(M, O)``.

    Inputs are split into chunks of at most ``2**24 // max_product`` columns so every
    partial sum is an integer below 2**24 (exact in float32 in any order).
    """
    n = xq.shape[-1]
    chunk = max(1, F32_EXACT // max(1, max_product))
    if chunk < 64:  # wide operands: float64 is exact while products · n < 2**53
        return xq.double() @ wq.double().T
    x, w = xq.float(), wq.float()
    with _ieee_fp32():
        if chunk >= n:
            return (x @ w.T).double()
        acc = None
        for lo in range(0, n, chunk):
            part = (x[:, lo : lo + chunk] @ w[:, lo : lo + chunk].T).double()
            acc = part if acc is None else acc + part
    return acc


def load_cell(
    name: str, search: Sequence[str | Path] = (), params: dict[str, Any] | None = None
) -> Callable[[Any, Any], Any]:
    """Import ``module:function``; ``search`` directories are put on ``sys.path`` first
    (the shared spec's directory, so ``model.cells:numerical`` resolves at a study root).
    With ``params`` the result is ``function(a, b, **params)``; a twin that does not take
    those keyword arguments is refused here, before any model work."""
    mod_name, _, fn_name = name.partition(":")
    for d in search:
        d = str(Path(d).resolve())
        if d not in sys.path:
            sys.path.insert(0, d)
    try:
        module = importlib.import_module(mod_name)
    except ImportError as e:
        raise SpecError(f"arithmetic cell {name!r}: cannot import {mod_name!r}: {e}") from None
    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise SpecError(f"arithmetic cell {name!r}: {mod_name} has no callable {fn_name!r}")
    if not params:
        return fn
    try:
        inspect.signature(fn).bind(0, 0, **params)
    except TypeError as e:
        raise SpecError(
            f"arithmetic cell {cell_label(name, params)}: the twin does not take these "
            f"parameters as keyword arguments: {e}"
        ) from None
    except ValueError:  # no introspectable signature (builtin, ufunc): try the call
        pass
    return functools.partial(fn, **params)


def _as_int_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.shape != shape:
        raise SpecError(f"arithmetic cell {name}: returned shape {arr.shape}, expected {shape}")
    integral = np.issubdtype(arr.dtype, np.integer)
    if not integral and (not np.all(np.isfinite(arr)) or not np.array_equal(arr, np.round(arr))):
        raise SpecError(f"arithmetic cell {name}: products must be integers")
    return arr.astype(np.int64)


def cell_table(fn: Callable[[Any, Any], Any], qa: int, qb: int, name: str = "") -> np.ndarray:
    """``table[a + qa, b + qb] = fn(a, b)`` for every operand pair (int64)."""
    a = np.arange(-qa, qa + 1, dtype=np.int64)[:, None].repeat(2 * qb + 1, axis=1)
    b = np.arange(-qb, qb + 1, dtype=np.int64)[None, :].repeat(2 * qa + 1, axis=0)
    return _as_int_array(fn(a, b), a.shape, name)


class FixedPointLinear:
    """The integer twin of one ``nn.Linear``: what a policy's ``module(x)`` calls on the
    fixed-point path. Weights are quantized once, at construction (after the policy's
    ``prepare``, so a static transform such as pruning is quantized as applied), unless the
    linear carries a published checkpoint's stored codes (``compressed_checkpoint``)."""

    def __init__(
        self,
        linear: nn.Linear,
        spec: SharedSpec,
        *,
        cell: Callable[[Any, Any], Any] | None = None,
        cell_mode: str = "auto",
        row_budget_bytes: int = 512 * 2**20,
        table_cache: dict[tuple[Any, ...], Any] | None = None,
        check_rows: int = 2,
        name: str = "",
        netlist: Any = None,
        emu_backend: str = "auto",
    ) -> None:
        if not isinstance(linear, nn.Linear):
            raise SpecError(
                f"the fixed-point path covers nn.Linear targets, got {type(linear).__name__}"
            )
        if not spec.fixed_point:
            raise SpecError("shared spec has no 'quant': nothing to evaluate in fixed point")
        assert spec.input is not None and spec.weight is not None
        if not isinstance(check_rows, int) or check_rows < 0:
            raise SpecError(f"check_rows must be a non-negative integer, got {check_rows!r}")
        self.spec = spec
        self.name = name
        self.qin, self.qw = spec.input, spec.weight
        self.law = spec.law
        self.in_features, self.out_features = linear.in_features, linear.out_features
        w = linear.weight.detach()
        stored = getattr(linear, STORED_ATTR, None)  # a published checkpoint's codes
        if stored is not None:  # taken as stored, never re-quantized (compressed_checkpoint)
            self.w_int, self.w_scale = stored.for_spec(self.qw, self.qin, cell is not None, name)
            self.weight_source: Any = stored.describe()
        else:
            wq, self.w_scale = quantize(w, self.qw)
            store = torch.int8 if self.qw.bits <= 8 else torch.int16
            self.w_int = wq.to(store)
            self.weight_source = "quantized from the float weight"
        self.bias = None if linear.bias is None else linear.bias.detach().float()
        self.max_product = self.qin.qmax * self.qw.qmax
        self.small = max(self.qin.bits, self.qw.bits) <= TABLE_MAX_BITS
        self.cell_name = spec.cell_label if cell is not None else "exact"
        self.cell = cell
        self.calls = 0
        self.elapsed_s = 0.0
        self.record = False
        self.last: dict[str, torch.Tensor] = {}
        #: ``stats.update(fx, q, s, acc)`` after each call (``stream_stats.LayerStats``)
        self.stats: Any = None
        #: ``unit.run(fx, q)`` replaces the arithmetic (``unit.UnitRunner``), or None
        self.unit: Any = None
        self._dtype: torch.dtype | None = None
        self._budget = row_budget_bytes
        self._table: torch.Tensor | None = None
        self._plan: Any = None
        self._dev: dict[str, torch.Tensor] = {}
        self._zero_free = False
        self.compacted_calls = 0
        self.check_rows = check_rows
        self.checked_rows = 0
        self.checked_products = 0
        self._rng = np.random.default_rng(zlib.crc32(name.encode()))  # same rows every run
        self.mode = "exact"
        self.emu = netlist if cell is not None else None  # netlist.EmuCell
        self.emu_backend = emu_backend
        self._emu_plan: dict[str, Any] = {}
        if cell is not None:
            if cell_mode not in CELL_MODES:
                raise SpecError(f"cell_mode {cell_mode!r}: one of {', '.join(CELL_MODES)}")
            if cell_mode in ("table", "gather") and not self.small:
                raise SpecError(f"a cell table needs operands of at most {TABLE_MAX_BITS} bits")
            if cell_mode in NETLIST_MODES and self.emu is None:
                raise SpecError(f"cell_mode {cell_mode}: needs the cell's netlist manifest "
                                "(--cell-netlist FILE.emu.json)")
            if self.emu is not None and cell_mode in (*NETLIST_MODES, "auto"):
                cell_mode = self._plan_netlist(cell_mode, table_cache)
            elif cell_mode == "auto":
                cell_mode = "table" if self.small else "direct"
            self.mode = cell_mode
            if self.mode in ("table", "gather"):
                # Keyed by the cell *with its parameters*: two variants never share a table.
                key = (self.cell_name, self.qin.qmax, self.qw.qmax)
                cache = {} if table_cache is None else table_cache
                if key not in cache:  # (table, residual plan built on first use)
                    table = cell_table(cell, self.qin.qmax, self.qw.qmax, self.cell_name)
                    cache[key] = [table, None]
                entry = cache[key]
                table = entry[0]
                self._zero_free = bool(np.all(table[self.qin.qmax] == 0))
                self._table = torch.from_numpy(table).reshape(-1).to(self.w_int.device)
                if self.mode == "table":
                    if entry[1] is None:
                        entry[1] = residual_table(table, self.qin.qmax, self.qw.qmax)
                    self._plan = entry[1]
            else:
                zero = _as_int_array(
                    cell(
                        np.zeros(self.w_int.shape, dtype=np.int64),
                        self.w_int.cpu().numpy().astype(np.int64),
                    ),
                    tuple(self.w_int.shape),
                    self.cell_name,
                )
                self._zero_free = bool(np.all(zero == 0))

    def _plan_netlist(self, requested: str, cache: dict[tuple[Any, ...], Any] | None) -> str:
        """Choose ``table`` / ``correction`` / ``bitslice`` for the netlist cell (one
        analysis per netlist, shared by every target through ``cache``)."""
        from .netlist import NetlistError, choose_mode

        emu = self.emu
        if self.qin.bits > emu.netlist.w_a or self.qw.bits > emu.netlist.w_b:
            raise NetlistError(
                f"cell netlist {emu.path.name} takes a{emu.netlist.w_a} x b{emu.netlist.w_b} "
                f"operands; the shared spec quantizes to {self.qin.dtype} x {self.qw.dtype}")
        if self.emu_backend not in EMU_BACKENDS:
            raise SpecError(f"cell emulation backend {self.emu_backend!r}: one of "
                            f"{', '.join(EMU_BACKENDS)}")
        key = ("netlist", emu.netlist_sha256, requested, self.small)
        cache = {} if cache is None else cache
        if key not in cache:
            cache[key] = choose_mode(emu.netlist, emu.signed, small=self.small,
                                     requested=requested)
        mode, corr, how = cache[key]
        self._emu_plan = {"mode": mode, "why": how, "correction": corr}
        if mode == "bitslice":
            from .netlist import cell_at_zero

            self._emu_plan["y00"] = cell_at_zero(emu.netlist, emu.signed)
        return mode

    def _emu_kernel(self, device: torch.device) -> Any:
        """The bitslice evaluator for ``device``: the generated CUDA kernel, or ``None``
        for the torch fallback (CPU, no nvcc, or ``emu_backend='torch'``)."""
        name = f"kernel@{device}"
        if name not in self._emu_plan:
            from . import netlist_cuda

            use = self.emu_backend
            ok, why = netlist_cuda.available()
            if use == "cuda" and (device.type != "cuda" or not ok):
                raise SpecError(f"cell emulation backend cuda: unavailable ({why or 'CPU'})")
            if use != "torch" and device.type == "cuda" and ok:
                self._emu_plan[name] = netlist_cuda.CudaNetlist(
                    self.emu.netlist, self.emu.signed, device)
            else:
                self._emu_plan[name] = None
                self._emu_plan["fallback_why"] = "requested" if use == "torch" else why or "CPU"
        return self._emu_plan[name]

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(
            f"FixedPointLinear has no attribute {name!r}: on the fixed-point path a policy "
            "computes through module(x); reading the float weight would bypass the integer design"
        )

    # Entry quantizes x to (q1, s1) and hands the policy fl32(q1 * s1); __call__ quantizes
    # what returns. For every amax-preserving policy (identity, unit_model, magnitude_prune,
    # topk_activation with k >= 1), (q2, s2) == (q1, s1) bit for bit in float32 under
    # round-to-nearest-even: fl32(fl32(qmax * s1) / qmax) == s1 was checked exhaustively for
    # s1 = fl32(amax / qmax) with amax over every float32 mantissa (normal range) for
    # b = 2..16, and round(fl32(q * s1) / s1) == q for every |q| <= qmax on sampled scales.
    # It holds because s1 is itself such a quotient, not for an arbitrary s (it fails for
    # many mantissas of a free s); it does not hold for subnormal scales (amax below about
    # 2e-41 at int8, 1.5e-36 at int16).
    # A future policy that drops or shrinks the amax activation of a scale group would
    # change s2 relative to capture.py's entry scale and must pass or preserve s1.
    def entry(self, x: torch.Tensor) -> torch.Tensor:
        self._dtype = x.dtype
        q, s = quantize(x, self.qin)
        return q * s

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        started = time.perf_counter()
        dtype = self._dtype or x.dtype
        shape = x.shape
        q, s = quantize(x.reshape(-1, shape[-1]), self.qin)
        if self.unit is not None:
            acc = self.unit.run(self, q)
        else:
            acc = self.accumulate(q)
            if self.check_rows:
                self.check(q, acc)
        y = self.epilogue(acc, s)
        if self.bias is not None:
            y = y + self.bias
        if self.record:
            self.last = {"input_int": q, "input_scale": s, "acc": acc}
        if self.stats is not None:
            self.stats.update(self, q, s, acc)
        self.calls += 1
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        self.elapsed_s += time.perf_counter() - started
        return y.to(dtype).reshape(*shape[:-1], self.out_features)

    def epilogue(self, acc: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """float32 output before bias and the cast to the model dtype, by the spec's law:
        ``vllm`` ``s_x * fl32(s_w * fl32(acc))``, ``div`` ``fl32(acc) * fl32(s_x * s_w)``
        (``sharedspec.dequantize_array`` is the NumPy golden)."""
        w_scale = self.w_scale.to(acc.device).reshape(1, -1)
        if self.law == "vllm":
            return s * (w_scale * acc.float())
        return acc.float() * (s * w_scale)

    def on_device(self, key: str, device: torch.device) -> torch.Tensor:
        """Per-device copies of what the fast paths reuse across calls: ``w8`` (int8
        weights), ``widx`` (``w + qmax`` as int32), ``emb`` (the error digit tables)."""
        name = f"{key}@{device}"
        if name not in self._dev:
            if key == "w8":
                t = self.w_int.to(device=device, dtype=torch.int8)
            elif key == "widx":
                t = (self.on_device("w8", device).to(torch.int32) + self.qw.qmax).contiguous()
            elif key == "emb":
                t = embedding_tables(self._plan, device)
            elif key == "wplanes":
                kern = self._emu_kernel(device)
                if kern is not None:
                    t = kern.weight_planes(self.w_int.to(device))[0]
                else:
                    from .netlist import planes_torch

                    t = planes_torch(self.w_int.to(device), self.emu.netlist.w_b)
            elif key == "wkeys":
                corr = self._emu_plan["correction"]
                t = corr.keys(self.w_int.to(device=device, dtype=torch.int64), corr.b_bits)
            else:  # pragma: no cover
                raise KeyError(key)
            self._dev[name] = t
        return self._dev[name]

    def accumulate(self, q: torch.Tensor) -> torch.Tensor:
        """Exact integer accumulation ``(M, O)`` (float64 holding integers)."""
        if self.mode == "exact":
            if self.small:
                return int8_matmul(q, self.on_device("w8", q.device)).double()
            return exact_int_matmul(q, self.w_int.to(q.device), self.max_product)
        if self.mode == "table":
            dev = q.device
            return table_matmul(
                q,
                self.on_device("w8", dev),
                self._plan,
                emb=self.on_device("emb", dev),
                widx=self.on_device("widx", dev),
            ).double()
        if self.mode == "gather":
            return self._table_accumulate(q.detach())
        if self.mode == "bitslice":
            return self._bitslice_accumulate(q.detach())
        if self.mode == "correction":
            return self._correction_accumulate(q.detach())
        return self._direct_accumulate(q)

    def _bitslice_accumulate(self, q: torch.Tensor) -> torch.Tensor:
        """The cell's gate netlist on every product, 32 (CUDA) or 64 (torch) per word."""
        dev = q.device
        wp = self.on_device("wplanes", dev)
        kern = self._emu_kernel(dev)
        y00 = self._emu_plan["y00"]
        if kern is not None:
            out = kern.matmul(q, wp, self.out_features, self.in_features, y00)
        else:
            from .netlist import bitslice_matmul_torch

            out = bitslice_matmul_torch(q.to(torch.int64), wp, self.emu.netlist,
                                        self.emu.signed, y00, self.in_features)
        return out.double()

    def _correction_accumulate(self, q: torch.Tensor) -> torch.Tensor:
        """Exact products plus the correction table over the operand bits it depends on."""
        corr = self._emu_plan["correction"]
        dev = q.device
        if self.small:
            exact = int8_matmul(q, self.on_device("w8", dev)).double()
        elif max(self.qin.bits, self.qw.bits) <= 16:
            exact = int16_matmul(q, self.w_int.to(dev)).double()  # int8 tensor cores
        else:  # pragma: no cover - quant widths stop at 16 bits
            exact = exact_int_matmul(q, self.w_int.to(dev), self.max_product)
        kx = corr.keys(q.to(torch.int64), corr.a_bits)
        return exact + key_table_matmul(kx, self.on_device("wkeys", dev), corr.table).double()

    def check(self, q: torch.Tensor, acc: torch.Tensor) -> None:
        """Recompute ``check_rows`` rows x up to 16 outputs with the NumPy twin (or exact
        int64 products) and require bit equality with the fast path."""
        q, acc = q.detach(), acc.detach()
        m = q.shape[0]
        if m == 0:
            return
        rows = self._rng.choice(m, size=min(self.check_rows, m), replace=False)
        cols = self._rng.choice(
            self.out_features, size=min(CHECK_COLUMNS, self.out_features), replace=False
        )
        rows.sort()
        cols.sort()
        qn = q[torch.from_numpy(rows).to(q.device)].cpu().numpy().astype(np.int64)
        wn = self.w_int[torch.from_numpy(cols).to(self.w_int.device)].cpu().numpy()
        wn = wn.astype(np.int64)
        a = np.broadcast_to(qn[:, None, :], (len(rows), len(cols), qn.shape[1]))
        b = np.broadcast_to(wn[None], a.shape)
        if self.cell is None:
            prod = a * b
        else:
            prod = _as_int_array(
                self.cell(np.ascontiguousarray(a), np.ascontiguousarray(b)), a.shape, self.cell_name
            )
        ref = prod.sum(-1)
        got = acc[torch.from_numpy(rows).to(acc.device)][:, torch.from_numpy(cols).to(acc.device)]
        got = got.cpu().numpy().astype(np.int64)
        if not np.array_equal(got, ref):
            bad = np.argwhere(got != ref)[0]
            r, c = int(rows[bad[0]]), int(cols[bad[1]])
            raise RuntimeError(
                f"fixed point {self.name or 'target'}: the {self.mode} path disagrees with the "
                f"{'cell twin ' + self.cell_name if self.cell else 'exact int64 products'} at "
                f"row {r}, output {c}: {int(got[tuple(bad)])} != {int(ref[tuple(bad)])}"
            )
        self.checked_rows += len(rows)
        self.checked_products += int(a.size)

    def _columns(self, q: torch.Tensor) -> tuple[torch.Tensor | None, int]:
        """Per-row indices of the non-zero inputs (padded with zero positions), when the
        cell maps 0 to 0 and the inputs are sparse enough to be worth it."""
        n = q.shape[-1]
        if not self._zero_free:
            return None, n
        nnz = int((q != 0).sum(-1).max().item()) if q.numel() else 0
        if nnz > 0.75 * n:
            return None, n
        order = torch.argsort((q == 0).to(torch.int8), dim=-1, stable=True)
        self.compacted_calls += 1
        return order[:, : max(1, nnz)], max(1, nnz)

    def _table_accumulate(self, q: torch.Tensor) -> torch.Tensor:
        assert self._table is not None
        width = 2 * self.qw.qmax + 1
        table = self._table.to(q.device)
        xi = (q.long() + self.qin.qmax) * width  # row offset into the flat table
        wi_t = (self.w_int.to(q.device).long() + self.qw.qmax).T.contiguous()  # (I, O)
        cols, n = self._columns(q)
        rows = max(1, self._budget // (n * self.out_features * 16))
        out = torch.empty(q.shape[0], self.out_features, dtype=torch.float64, device=q.device)
        for lo in range(0, q.shape[0], rows):
            hi = min(q.shape[0], lo + rows)
            if cols is None:
                idx = xi[lo:hi, :, None] + wi_t[None]
            else:
                c = cols[lo:hi]
                idx = torch.gather(xi[lo:hi], 1, c)[:, :, None] + wi_t[c]
            out[lo:hi] = table[idx].sum(dim=1).double()
        return out

    def _direct_accumulate(self, q: torch.Tensor) -> torch.Tensor:
        assert self.cell is not None
        w = self.w_int.cpu().numpy().astype(np.int64)
        qn = q.cpu().numpy().astype(np.int64)
        cols, n = self._columns(q)
        cn = None if cols is None else cols.cpu().numpy()
        rows = max(1, self._budget // (n * self.out_features * 8))
        out = np.empty((qn.shape[0], self.out_features), dtype=np.int64)
        for lo in range(0, qn.shape[0], rows):
            hi = min(qn.shape[0], lo + rows)
            if cn is None:
                a = np.broadcast_to(qn[lo:hi, None, :], (hi - lo, self.out_features, n))
                b = np.broadcast_to(w[None], a.shape)
            else:
                c = cn[lo:hi]
                a = np.broadcast_to(
                    np.take_along_axis(qn[lo:hi], c, 1)[:, None, :], (hi - lo, self.out_features, n)
                )
                b = np.transpose(w[:, c], (1, 0, 2))
            prod = _as_int_array(
                self.cell(np.ascontiguousarray(a), np.ascontiguousarray(b)), a.shape, self.cell_name
            )
            out[lo:hi] = prod.sum(-1)
        return torch.from_numpy(out).to(q.device, torch.float64)

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "cell": self.cell_name,
            "mode": self.mode,
            "cell_maps_zero_to_zero": self._zero_free if self.mode != "exact" else None,
            "calls": self.calls,
            "calls_skipping_zero_inputs": self.compacted_calls,
            "elapsed_s": round(self.elapsed_s, 3),
            "checked_rows": self.checked_rows,
            "checked_products": self.checked_products,
            "weight_source": self.weight_source,
            "law": self.law,
        }
        if self._plan is not None:
            out["table"] = self._plan.describe()
        if self.emu is not None:
            emu: dict[str, Any] = {**self.emu.describe(), "requested_mode_resolved_by":
                                   self._emu_plan.get("why")}
            corr = self._emu_plan.get("correction")
            if corr is not None:
                emu["correction"] = corr.describe()
            kerns = [v for k, v in self._emu_plan.items() if k.startswith("kernel@")]
            if any(k is not None for k in kerns):
                emu["backend"] = next(k for k in kerns if k is not None).describe()
            elif kerns:
                emu["backend"] = {"backend": "torch",
                                  "why": self._emu_plan.get("fallback_why")}
            out["netlist"] = emu
        if self.unit is not None:
            out["unit"] = self.unit.describe()
        return out


def _matches(name: str, patterns: Sequence[str] | None) -> bool:
    return patterns is None or any(fnmatch.fnmatch(name, p) for p in patterns)


def attach_fixed_point(
    model: nn.Module,
    spec: SharedSpec,
    *,
    cell_targets: Sequence[str] | None = None,
    cell_mode: str = "auto",
    check_rows: int = 2,
    stream_stats: bool = False,
    cell_netlist: str | Path | None = None,
    cell_emu: str = "auto",
) -> dict[str, Any]:
    """Put a ``FixedPointLinear`` under every injected module-policy wrapper of ``model``.

    ``cell_targets`` (globs) restricts a non-exact cell to those targets; the others
    stay quantized with exact products. ``check_rows`` input vectors per call are
    recomputed with the NumPy twin (``FixedPointLinear.check``). ``stream_stats`` records
    per-target operand histograms, ranges and accumulator magnitudes while the model runs
    (``stream_stats.LayerStats``; read them with ``detach_fixed_point(model, stats)``).
    A policy with a ``bind_numerics(fx)`` method (``unit_model``) is handed its twin, so
    it can put a unit's golden model in place of the arithmetic. ``cell_netlist`` (a
    ``<cell>.emu.json`` manifest whose equivalence check passed, for the spec's cell)
    enables the netlist modes; ``cell_emu`` picks their backend (``auto``, ``cuda``,
    ``torch``). Returns a JSON-serializable description.
    """
    from .inject import InjectedModule
    from .stream_stats import LayerStats

    if not spec.fixed_point:
        raise SpecError(f"shared spec {spec.path}: no 'quant', nothing to evaluate in fixed point")
    fn = None
    if spec.cell != "exact":
        search = [Path(spec.path).parent] if spec.path else []
        fn = load_cell(spec.cell, search, spec.cell_params)
    emu = None
    if cell_netlist is not None:
        emu = load_cell_netlist(cell_netlist, spec)
    wrappers = [m for _, m in model.named_modules() if isinstance(m, InjectedModule)]
    if not wrappers:
        raise SpecError(
            "the fixed-point path needs module-policy targets (nn.Linear); this spec injected "
            "none. For a fixed-point dense baseline inject 'identity' on the targets."
        )
    targets, cell_on, units = [], [], []
    tables: dict[tuple[Any, ...], Any] = {}  # one cell table for all targets
    for wrapper in wrappers:
        use_cell = fn is not None and _matches(wrapper.target_name, cell_targets)
        bind = getattr(wrapper.policy, "bind_numerics", None)
        if use_cell and bind is not None:
            raise SpecError(
                f"{wrapper.target_name}: policy {wrapper.policy.name!r} supplies the unit's "
                f"arithmetic, and the shared spec names cell {spec.cell_label}; give one "
                "(the unit's golden model owns its products)"
            )
        fx = FixedPointLinear(
            wrapper.wrapped,
            spec,
            cell=fn if use_cell else None,
            cell_mode=cell_mode,
            table_cache=tables,
            check_rows=check_rows,
            name=wrapper.target_name,
            netlist=emu if use_cell else None,
            emu_backend=cell_emu,
        )
        if bind is not None:
            bind(fx)
            units.append(wrapper.target_name)
        if stream_stats:
            fx.stats = LayerStats(fx)
        wrapper.numerics = fx
        targets.append(wrapper.target_name)
        if use_cell:
            cell_on.append(wrapper.target_name)
    if fn is not None and cell_targets is not None and not cell_on:
        raise SpecError(f"cell targets {list(cell_targets)} match no fixed-point target")
    out: dict[str, Any] = {"targets": targets, "cell_targets": cell_on, "unit_targets": units}
    if emu is not None:
        out["cell_netlist"] = emu.describe()
    return out


def load_cell_netlist(path: str | Path, spec: SharedSpec) -> Any:
    """The netlist manifest for the spec's cell, refused unless it names the same twin and
    parameters and its equivalence check of this netlist passed (a failed or missing check
    stops the run before any model work)."""
    from .netlist import NetlistError, load_manifest, require_equivalence

    if spec.cell == "exact":
        raise SpecError("--cell-netlist needs a non-exact arithmetic cell in the shared spec")
    emu = load_manifest(path)
    if emu.label != spec.cell_label:
        raise NetlistError(f"cell netlist {emu.path} is of {emu.label}, the shared spec names "
                           f"{spec.cell_label}")
    require_equivalence(emu)
    return emu


def detach_fixed_point(
    model: nn.Module, stats: dict[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Remove the fixed-point twins; returns per-target call counts and timings. With
    ``stats`` (a dict), each target's streaming statistics are stored there by name."""
    from .inject import InjectedModule

    out = {}
    for _, m in model.named_modules():
        if isinstance(m, InjectedModule) and m.numerics is not None:
            out[m.target_name] = m.numerics.describe()
            if stats is not None and m.numerics.stats is not None:
                stats[m.target_name] = m.numerics.stats.to_json()
            close = getattr(m.numerics.unit, "close", None)
            if close is not None:  # a unit's runtime session (the last target closes it)
                close()
            m.numerics = None
    return out


__all__ = [
    "FixedPointLinear",
    "QuantSpec",
    "SharedSpec",
    "apply_params",
    "attach_fixed_point",
    "cell_label",
    "cell_table",
    "detach_fixed_point",
    "exact_int_matmul",
    "is_shared_spec",
    "load_cell",
    "load_cell_netlist",
    "load_shared_spec",
    "quantize",
]
