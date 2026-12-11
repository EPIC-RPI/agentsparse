# The element tasks as TAPA tasks

`dk_elem_tasks.h` defines one TAPA task per element task, each calling the same template
core the Vitis top (`hw/hls/<task>.cpp`) instantiates on `hls::stream`, here on
`tapa::istream` / `tapa::ostream`. Include it with `hw/hls` and `hw/hls/gen` (or the point's
rendered `params.h`) on the include path; it defines the compatibility macros itself, so
`hls_compat.h` is not read. `tapa_check.cpp` is a compile check (`g++ -std=c++17
-fsyntax-only -I<tapa>/include -I<Vitis HLS>/include -I../hw/hls -I../hw/hls/gen`).

Every task: one invocation per kernel call; S1 commands in until END, one S2 done token a
command (kernel contract 2.3, 3.2, 3.9). Word types: `hw/hls/dk_words.h`.

| Task (unit) | Signature (after `cmd`, `done`) | Commands |
|---|---|---|
| `d_state` (2) | `istream<vec_t> emb_h` (S3), `istream<vec_t> y_res` (S13), `ostream<vec_t> h` (S4), `ostream<vec_t> pr_h` (S29) | LOAD 1, EMIT 2, ADD 3; arg1 n |
| `d_norm` (3) | `istream<vec_t> h` (S4), `istream<vec_t> gain` (S36), `ostream<vec_t> nq` (S5) | NORM 1; arg1 n |
| `d_quant` (4) | `istream<vec_t> nq` (S5), `istream<vec_t> aq` (S6), `istream<vec_t> mh` (S38), `ostream<xq_t> xq` (S8), `ostream<xs_t> xs` (S9), `ostream<xq_t> pr_tap` (S30) | QUANT 1; arg0 site, arg1 n; flags A4, PROBE |
| `d_rscale` (7) | `istream<xs_t> xs` (S9), `istream<acc_t> acc` (S11), `ostream<vec_t> y_qkv` (S12), `y_res` (S13), `y_gu` (S14), `y_logit` (S15) | SCALE 1; arg0 dest, arg1 rows |
| `d_rope` (8) | `istream<vec_t> rope_tab` (S37), `istream<vec_t> y_qkv` (S12), `ostream<vec_t> qkv_r` (S16) | ROPE 1; arg1 rows |
| `d_swiglu` (15) | `istream<vec_t> y_gu` (S14), `ostream<vec_t> mq` (S7) | SWIGLU 1; arg1 n |
| `d_argmax` (16) | `istream<vec_t> y_logit` (S15), `ostream<tok_t> pr_tok` (S32) | ARGMAX 1; arg1 n |
| `d_had` (20) | `istream<vec_t> mq` (S7), `ostream<vec_t> mh` (S38) | HAD 1; arg1 n |

`cmd` is `istream<cmd_t>` (128 bits), `done` is `ostream<done_t>` (128 bits); `vec_t` is
`ap_uint<32 W_E + 1>` (W_E lanes, last above them), `xq_t` 257, `xs_t` 64, `acc_t` 129,
`tok_t` 256 bits. Every command, whatever its status and with the void flag (16), reads
each input frame its opcode names to `last` and writes each output frame (a one-word stub
when it does no work); an opcode a task does not have reads and writes nothing.

Rates: the pipelines (II = 1, stall style), the banked vector stores, the own multiplier's
DSP latency, d_had's dataflow region and its delay memories' dependence distance are in
the cores as the `DK_` macros of `hw/hls/dk_words.h` (pragmas under Vitis HLS and under a
TAPA compile, empty under g++), so a TAPA compile builds the loops this study measured
(the study's design log: the csynth intervals of the TAPA-built tasks beside the Vitis tops').
`HAD_SHARE` (`params.h`: 1, 2, 4, 8 or 16) sets how many words' worth of lanes share an
adder in d_had; every setting gives the same bits.
`SWIGLU_SHARE`, `ROPE_SHARE`, `STATE_SHARE` and `NORM_SHARE` (default 8 each; 1 is the
unshared form) do the same for d_swiglu, d_rope, d_state's ADD and d_norm's first pass:
their inputs arrive a word per 25 cycles in the kernel (d_norm's first pass is a
recurrence), so the sharing costs under 0.8 % of a token in all and takes about 54,000 LUT
out (the study's design log, "lane sharing in the slow-fed tasks"). A kernel build sets them by
rendering `params.h` at its point, as for the sizes.

Not carried over (configuration of this study's Vitis flow, `hw/hls/directives.tcl`):
`config_rtl -reset all` semantics (`hls_reset all`: every register reset, not only the
control state; the study's design log, "the generated RTL from a random start": with registers
started at random a loop's exit flags must be reset, which a card's configuration does by
its initial values but a random-start simulation does not), the active-low reset, the
LUTRAM implementation of d_had's internal FIFOs (wanted by this flow's lint only), and the
trip counts of csynth's estimate.
