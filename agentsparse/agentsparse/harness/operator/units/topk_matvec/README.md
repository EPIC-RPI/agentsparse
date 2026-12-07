# op_topk_matvec: the operator slot's reference unit

A top-k column-select matrix-vector unit sized for TinyLlama's `down_proj` (5632 int8
activations in, 2048 int32 results out, int8 weights resident in card memory). It is a
dataflow unit: activations stream in, a histogram-threshold selector picks the K of
largest magnitude (ties: the lower index), only those K weight columns are fetched
through the request port, and 32 multiply-accumulate lanes add them into accumulators
held in a RAM. `DENSE` (or K = 0, or K >= N_IN) reads every column: that is the baseline
in the same slot. `walkthrough.md` explains every module and the cycles-per-frame
formula. Everything below is binding for the shell and the runtime.

## Interface (operator slot, `docs/design/operator-slot.md`)

| Port | Width | Use |
|---|---|---|
| `clk`, `rst_n` | 1 | synchronous active-low reset |
| `start`, `done` | 1 | one pulse each per call; `done` the cycle after the last frame's `out_last` handshake; a call of 0 frames gives `done` the cycle after `start` |
| `cfg_user` | 32 | `[15:0]` K, `[16]` DENSE; K = 0 or K >= N_IN keeps every column |
| `cfg_frames` | 32 | frames in the call |
| `cfg_opnd_base` | 4 x 64 | flat, entry k at `[64k +: 64]`; entry 1 = weights (4 KiB aligned); others unused |
| `cfg_opnd_bytes` | 4 x 32 | unused (the sizes fix every address) |
| `in_valid/in_ready/in_data/in_last` | 256 | 32 int8 per word, activation i at bits `[(i%32)*8 +: 8]`; 176 words per frame; `in_last` not used |
| `req_valid/req_ready/req_addr/req_beats/req_tag` | 64 / 5 / 2 | tag 0 only; 16 beats per request, 4 per column, ascending; at most 16 columns (64 requests) in flight |
| `rsp_valid/rsp_ready/rsp_data/rsp_tag/rsp_last` | 256 | request order; `rsp_ready` high whenever a column is in flight; `rsp_tag`, `rsp_last` not used |
| `out_valid/out_ready/out_data/out_last` | 256 | 8 int32 per beat, y[0] first, little-endian; 256 beats per frame, `out_last` on each frame's last |

Sources: `hw/rtl/*.sv` and the harness library's `asp_fifo`, `asp_ram_sdp` and
`asp_width` (`tb.sources()`). Include directory: `hw/rtl/gen` (`params.svh` from
`model/config.py`, `mp_params.svh` from the memory-path harness). The unit has no SV
parameters.

## Golden model and signature

- `model/tkm.py::topk_matvec(x_int, w_int, K=704, DENSE=0)`: the bridge convention
  (`x` int (frames, n_in), `w` int (n_out, n_in)). It returns `{"out": int64 (frames,
  n_out), "selected": bool (frames, n_in)}`, with `selected` only when K selects, like
  the injector's `vector_matvec.matvec`. Import path:
  `agentsparse.harness.operator.units.topk_matvec.model.tkm:topk_matvec`.
- `SIGNATURE` (same module): `(x: stream int8 [frames, N_IN], w: resident int8
  [N_OUT, N_IN] layout "column") -> out int32 [frames, N_OUT]`, with the byte layouts.
  `weight_image(w, p)` gives the column layout (`w.T.astype(int8).tobytes()`: byte
  `j*N_OUT + o` is `w[o, j]`, N_IN*N_OUT bytes, no padding). `stream_words(x, p)` gives
  the input words and `out_values(beats)` decodes the output.
- `call`, `call_cycles`: the whole unit and its cycle model (ideal memory).

## Tests

- `tests/test_opunit_topk_matvec.py`: the golden model tests, `asp lint` in study mode
  (every rule, no waiver), the headers, and every module testbench at N_IN = N_OUT = 64,
  plus several other shapes.
- Full size on real frames: build the vectors with `tb/op_topk_matvec/full_layer.py` (the
  `tmi` env, from a capture and the cached checkpoint), then run `test_capture.py`
  through `tb.run_module_tb(..., test_module="test_capture")`. The env variables are in
  its docstring.

## Evidence

`results/records.jsonl` holds the evidence; `asp -C <this dir> results table` shows it.

- Simulation at full size: real layer-10 frames are bit-exact. Steady-state cycles per
  frame are 45,416..45,419 at K = 704 and 360,809 for the dense baseline. Both are from a
  req/rsp stand-in with the card port's constants. With an ideal memory the cycles equal
  `call_cycles` exactly.
- Cost: out-of-context place and route gives 4,972 LUT, 4,614 FF, 16.5 BRAM tiles and
  0 DSP. WNS is +0.657 ns at 300 MHz and +0.214 ns at 350 MHz (re-run 2026-11-23 after the
  library histogram and scan; before it, 4,947 LUT, +0.728 / +0.470 ns). In bitstream 3 on the Alveo
  U280, the unit closes 300 MHz inside `op_krnl` and matches the GPU golden model on all
  2.19 billion output words of TinyLlama `down_proj` (`../../CALIBRATION.md`). The
  walkthrough has the per-module numbers and the timing history.

## Limits

- Fixed sizes per build: N_IN a multiple of 32, N_OUT * 8 a power-of-two multiple of
  BEAT_W with at least 4 beats per column (N_OUT >= 128 at 256-bit beats). K and DENSE are per call.
- One stream operand and one resident operand. A second resident operand on another
  channel would break the one-tag ordering the MAC relies on: per-channel order is not
  guaranteed across channels.
- The histogram counts one activation per cycle. For K < 86 the front (N_IN cycles per
  frame) sets the pace instead of the column fetches.
