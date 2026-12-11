# Walkthrough: d_qkv

The key, value and query quantisers of one ATTN phase (unit 9 of the decode kernel, `decode-kernel/contract.md`). One C++ core (`hw/hls/d_qkv.h`), each stage a template over its stream types, so the Vitis top (`hw/hls/d_qkv.cpp`) and the TAPA task share it. The arithmetic is the kernel emulator's (`model/kernel/`), the frame behaviour `dk_graph.plan`'s.

## qkv_task

The task's command loop: one invocation a kernel call, commands until END (contract C13, 2.3). BUILD goes to `build_job`; DRAIN writes `arg1` one-beat stub frames to every engine's stream round by round, frame k to every engine before frame k + 1, the order `d_anorm` reads them in (3.9 point 6 as revised 2026-11-28, status 1's drain; engine-major, the bounded FIFOs closed a cycle at l1b); an opcode the task does not have reads and writes nothing and answers 7; END answers one token whose value is the number of commands run. The held-beat valid bits start false: state is invalid after reset (3.9 point 4). Timing: a BUILD's cycles (build_job), a DRAIN's arg1 cycles (the engines' words in one cycle), then the done token in 1 cycle.

## build_job

One BUILD in the order of `dk_graph.plan` (whose step order is not normative, 3.9 point 10): S40 is read whole, then S16 while it is quantised (`quant_heads`), then to `last` (whatever the status), the status is fixed before the first output (void 0; refused count 7; misframed or stub input, or a step after 0 with the held state invalid, 8; a non-finite result 3), then S17 for every KV head (a one-word stub when the command does no work, so `kv_app` writes nothing), the `N_KV` acknowledgements, each taken only after every token write (`take_ack`), then per head the frame, `sigma` and the probe codes, all stubs when the command does no work or an acknowledgement carried a status (which leaves the task's own status unchanged: the appender reports). Why the outputs wait for the whole frame: the status must be known before the first word. Timing: KVT_WORDS input cycles, the frame's arrival (the quantisers keep up with it), the last head's pass 2, then the output words.

## take_ack

One acknowledgement (S18) after the token writes: wait while the stream is empty, then read. A plain blocking read has no dependence on the S17 writes before it, and Vitis HLS scheduled it ahead of them (in `build_job`'s second state); `kv_app` answers only a token it has, so the kernel's RTL co-simulation stopped there at toy-D (2026-11-28). The loop is an FSM region of its own that starts only after the regions before it. Why not `ap_wait()` or a protocol region: neither exists under g++ or in TAPA's software simulation, and the loop costs a cycle a check, once per head and BUILD, outside every pipeline (no II changes). Timing: one cycle a check, then the read.

## qkv_ok

Whether a BUILD is accepted: arg1 equal to QKV_ROWS and the layer below L_MAX. Combinational.

## read_kvt

Reads S40 to `last`: per KV head its kvtab entry of 3.7 (descriptor template, sigma, inv_sigma, s_k, inv_s_k, the held-beat seed). One word a cycle.

## quant_heads

The quantisers of one BUILD while S16 arrives (2026-11-29, before, the frame was read whole and the eight heads quantised after it, about 6,500 cycles a layer at l1b after the last row). A KV head's rows are contiguous in S16 (group order C4: its G_Q HEAD_DIM query rows, then HEAD_DIM key rows, then HEAD_DIM value rows), so head j can be quantised once its rows are in: `head_pass` with pass 1 of head j and pass 2 of head j - 1, for j = 0 .. N_KV, and `head_scale` after each pass 1. A frame that ends early stops the loop (the BUILD answers 8; its codes are never used). Timing: per head HEAD_ROWS / QKV_LANES trips (at least the head's arrival time) plus `head_scale`; after the frame's last word, only the last head's pass 2 ((QN + HEAD_DIM) / QKV_LANES trips) and the outputs.

## head_pass

One pipelined loop, a trip a cycle, QKV_LANES rows a trip. Pass 1 reads a word of S16 every W_E / QKV_LANES trips and takes its lanes from a shift register (a register into the multiplier, no lane multiplexer on a counter); per row one multiplier: q' = q s_k (stored, its maximum kept), the key codes code8(k inv_s_k) at once (they need no maximum), the raw values stored with their maximum. Pass 2, in the same trips, multiplies head j - 1's stored q' and values by 127 recip(max) and writes their codes; a head whose maximum was 0 gets codes 0 and no non-finite check, as `v_zero` / `q_zero` did. Two buffers a kind (head parity), so pass 1 writes one while pass 2 reads the other. Maxima and the non-finite flag are ORed over the trip's lanes first, then into the carried value. Why this shape: the same operations on the same operands as `kv_head` and `q_frame` (bit-identical; max and OR do not depend on order), 2 QKV_LANES multipliers, and a word every 16 / QKV_LANES cycles, faster than S16 arrives in the kernel (about one word every 23 cycles in the QKV stream at l1b).

## head_scale

A head's scalars after pass 1: kq_v = 127 recip(max |v|), s_v = max |v| f32(1/127), sv = sv_code(s_v inv_sigma); kq_q = 127 recip(max |q'|), s_q, kappa = s_q kappa_c and its fixed form (`kappa_fix`); every product checked. Timing: two recip_own (25 cycles each) and a few multiplier depths, once a head (S16 is not read meanwhile: about three words of arrival).

## read_rest

S16 after `quant_heads` to its `last`, read and dropped: all of a void, refused or misframed command's frame, or the words past a long frame's count. A frame of the wrong length or whose last word is the vector stub is a framing error (3.9 point 9), counted over both stages. One word a cycle.

## code8

A symmetric int8 code: round half to even (`rne_own`), clamped to [-127, 127]. Combinational.

## sv_code

The value scale code sv = clamp(rne(s_v inv_sigma), 1, 65535) (C23): an own round half to even over 2^-1 .. 2^16, saturated. Combinational.

## abs_max

The larger magnitude of two binary32 values by their bits with the sign cleared (non-negative bits order as values). Combinational.

## kappa_fix

`kappa_fixed` as the unit's spa_core (half up, C21): 16 bits of the significand, kf = 142 - exponent, the carry case; a kappa that is not positive with exponent 15 .. 254 (kf not an int8) is refused as non-finite. Combinational.

## tok_place

The appended token's place from the template: t = n_tail - 1 + step, slot, page_addr (the port tag cleared), and the held sv beat (zeros at slot 0, else the previous one, the kvtab seed at step 0) with sv at the slot (3.5). Combinational.

## write_tok

S17: word 0 with the page address, slot, sv, layer and step, the key and value code words, the held beat with `last`. 2 + 2 CODE_WORDS cycles.

## write_frame

S22: the template with n_tail + step, kappa_q, kf and g, then the query codes from byte 64, `last` on the final beat; the same code beats on S31 with PROBE. 2 + Q_BEATS cycles.

## Vendored stages

The stages below are dk-elem's shared headers at 27dc7b2 (`dk_words.h`, `dk_fp.h`, `dk_own.h`), vendored unchanged (`study.toml [[depends]] elem`); their walkthrough, goldens and tests are that study's.

## b2f

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## cmd_fields

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## done_word

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## drain_acc

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## drain_vec

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## f2b

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## f_isnan

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## f_key

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## f_nf

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## fadd_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## fadd_z

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## fmul_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## fmul_z

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## frame_bad

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## fsub_z

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## ftz_bits

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## i2f_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## key_bits

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## lane_get

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## ldexp_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## recip_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## rne_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## rsqrt_isqrt

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## rsqrt_own

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## rsqrt_quot

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## sig_eval

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## sig_split

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## status_of

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## stub_vec

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## vec_last

Vendored from dk-elem (`hw/hls/dk_words.h`, `dk_fp.h` or `dk_own.h` at 27dc7b2); see that study's walkthrough. Timing: combinational, or the cycles that study states.

## vec_stub

Vendored from dk-elem (`hw/hls/dk_words.h` at f6b300f); see that study's walkthrough. Timing: combinational.

## drain_chk

Vendored from dk-elem (`hw/hls/dk_words.h` at f6b300f); see that study's walkthrough. Timing: the frame's words, one a cycle.
