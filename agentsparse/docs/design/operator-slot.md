# Operator slot and runtime: as-built design note

As-built architecture of the `operator` harness (`agentsparse/harness/operator/`) and
`agentsparse.runtime`. Operational commands and calibration numbers live in
[`agentsparse/harness/operator/README.md`](../../agentsparse/harness/operator/README.md) and
[`CALIBRATION.md`](../../agentsparse/harness/operator/CALIBRATION.md).

Goal: expose a synthesizable dataflow accelerator unit as a callable Python/PyTorch operator
with one operand signature and four interchangeable backends (`golden`, `sim`, `fastsim`,
`card`), verified bit-for-bit across backends inside a model's forward pass.

## 1. Hardware operator slot

Every unit in the slot exposes the `memory-path` request/response interface plus a framed
input stream, a framed output stream, and a 4-entry operand base/length table (`N_OPND = 4`):

```text
clk, rst_n
start, done                       one pulse each per call (a call processes cfg_frames frames)
cfg_user       [32]               static per-call control word
cfg_frames     [32]               number of input frames in this call
cfg_opnd_base  [N_OPND * 64]      byte base addresses (entry 0 = input stream; 1..3 = resident)
cfg_opnd_bytes [N_OPND * 32]      byte capacities per operand
in_valid,  in_ready,  in_data [256],  in_last      framed 256-bit input stream
req_valid, req_ready, req_addr, req_beats, req_tag resident-memory read requests (TAG_W = 2)
rsp_valid, rsp_ready, rsp_data [256], rsp_tag, rsp_last
out_valid, out_ready, out_data [256], out_last     framed 256-bit output stream
```

- **Shell & HBM routing:** The shell instantiates an AXI input feeder (`FRAME_BYTES` marks
  `in_last`), the unit's resident-read adapter, an AXI output drain (`OUT_BASE` /
  `OUT_BYTES`, dropping beats past capacity so a faulty unit cannot corrupt adjacent buffers,
  with `RESULT` reporting exact output bytes), and hardware counters (`memory-path` resident
  counters including `res_active_cycles` plus `stream` input/output counters). Each of the
  three AXI masters spans HBM pseudo-channels `0..7` (2 GiB) so outputs can chain directly as
  subsequent inputs without host copies; default placement puts the input pool on channel `0`,
  output pool on channel `2`, and resident operands round-robin across channels `4..7`.
- **Cross-channel tag ordering rule:** HBM switch return order on a single AXI tag is not
  guaranteed across *different* pseudo-channels. A unit reading two resident operands uses a
  distinct `req_tag` per operand or drains one operand's responses before issuing the next.

## 2. Runtime API (`agentsparse.runtime`)

Every operand of a call is a card-addressable tensor (`CardTensor`):

```python
sess = runtime.open(backend="golden" | "sim" | "fastsim" | "card",
                    unit="topk_matvec", params={...}, **backend_options)

t = sess.to(array, name=None, layout=None, channel=None)   # host -> card (converts layout)
a = t.cpu()                                                # card -> host ndarray
e = sess.empty(shape, dtype, name=None, channel=None)      # uninitialised output buffer
y = sess.call(*operands, out=None, cfg={})                 # CardTensor or host ndarray args
```

- **Operand signatures & `unit_info`:** Each unit declares an ordered `SIGNATURE` (`stream`,
  `resident`, `out` with dtype, shape rule, and layout such as `"row"` or `"column"`),
  accepted `PARAMS`, and `cfg_user(params)`. `runtime.unit_info(unit)` exposes these to
  `torch-model-injector`, which converts layouts once on `sess.to(...)` / `sess.load(...)` and
  passes only parameters the hardware unit accepts.
- **Zero-allocation steady state (`docs/host-overhead.md`):** On `card` (in-process XRT
  `ctypes` with `XILINX_XRT` sourced), device, xclbin, and CU context open once (~0.2 s);
  weights stay resident in HBM; host ndarrays pack in place into pooled `xrtBOMap` buffers;
  only changed CSR words are written per call; `STATUS` is busy-polled; counters are read
  only when `sess.counters()` is called.
- **Card lock:** A `card` session acquires the host's card lock (`<workspace>/.card.lock` or
  `lock_path`) in-process for its lifetime (`lock=True`). Never wrap a runtime session in an
  outer `flock` on the same file unless `ASP_CARD_LOCK_HELD=1` is set (`docs/getting-started.md`).
- **Timing & checks:** `sess.last_timing` reports `host_s`, `transfer_s`, and `kernel_s`
  (marked simulated on `sim`/`fastsim`). In `torch-model-injector`, `unit_model` verifies
  either a seeded sample of frames per forward call (`check: "sample"`) or **every output
  word of every frame** (`check: "full"`) against the golden model.

## 3. Reference unit & honesty rule

`op_topk_matvec` (`agentsparse/harness/operator/units/topk_matvec/`) implements TinyLlama
`down_proj` (`N_IN = 5632`, `N_OUT = 2048`, int8 × int8 → int32, histogram top-`K` with
low-index ties, column-major resident weights, 32-MAC beat-serial accumulation into block
RAM, and `DENSE = 1` baseline mode in the same slot).

**Honesty rule:** The card backend proves bit-exact hardware execution at full model scale
and measures real HBM traffic counters. End-to-end wall clock includes Python/PCIe dispatch
and is slower than GPU tensor cores; `wall_*` figures are never quoted as a speed-up claim,
and the baseline is always the dense configuration in the same hardware slot.
