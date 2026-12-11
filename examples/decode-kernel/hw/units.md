# Units of the decode kernel: who owns each, and its state

The ownership table (2026-11-27), brought to the pins of `study.toml` later
(2026-11-27 evening; pins as of 2026-11-28 00:40): the kernel `decode-kernel` at
30a4000, `dk-elem` 46c8eeb, `dk-mem` be1b281, `dk-qkv` bdfae58,
`dk-attn` 48a8bb5, `lin4` e6bb183 (the joined `l4_eng`) and 7f72cca (its split
form, entry `lin4s`). Commit names inside the tables below are those of the row's first
writing where they differ. Sources are read at those commits, never a working tree. "Contract says" is the
owner the kernel contract 1.2 names.

| Unit (contract id) | Contract says | Owner in fact | State at the pin |
|---|---|---|---|
| `dk_seq` (0) | this study (kernel) | **dk-seq** | built here (`hw/seq/`); HLS C simulation exact; stand-alone timing not closed by csynth's estimate (the study's design log) |
| `d_embed` (1) | `dk-elem` | **dk-seq** (not in `dk-elem`): the compute half; the row read and the forced-token choice are `dk-mem`'s `e_rd` (21) | built here (`hw/glue/d_small.h`); checked in the kernel's simulations only, never through this study's HLS flow (one top a study, a framework limitation noted by the study) |
| `d_state` (2), `d_norm` (3), `d_quant` (4), `d_rscale` (7), `d_rope` (8), `d_swiglu` (15), `d_argmax` (16), `d_had` (20) | `dk-elem` | `dk-elem` | built there |
| `lin4` (5): the kernel task `l4_eng` (command decoder, activation gate, lane groups, collector) | `lin4` | `lin4` | built there (RTL) |
| `w_rd[k]` (6), `kv_app[j]` (10), `kv_mem[j]` (11), `attn_rmux[e]` (13), `d_probe` (17: `p_wr`), `g_rd` (18), `r_rd` (19), `e_rd` (21), `t_rd` (22) | framework F3, an earlier K/V-writer study of this project, this study, `dk-elem` (by unit) | `dk-mem` (2026-11-27) | built there |
| `d_qkv` (9) | `dk-elem` | `dk-qkv` | built there |
| `attn[e]` (12) | an earlier attention study of this project | `dk-attn` (`attn_k`: the unit and its adapter) | built there (RTL) |
| `d_anorm` (14) | `dk-elem` | **dk-seq** (not in `dk-elem`) | built here (`hw/glue/d_small.h`), as `d_embed` |
| `dk_top` (the TAPA task graph) | this study (kernel) | **dk-seq** (2026-11-27) | `hw/tapa/dk_kernel.cpp` (below) |
| **Glue the contract assigns to nobody** | | | |
| the bus demux and merge (`cmd_demux<N>`, `done_merge<N>`): `dk_seq`'s tagged command bus to the units' command streams, their done streams to its tagged done bus | (none) | **dk-seq** | built here (`hw/glue/glue.h`) |
| `cmd_fan<N>`: one command stream to `N` instances (`w_rd[k]`, `kv_app[j]`) | (2.3 says "for every k") | **dk-seq** | built here |
| `done_mrg<N>` (kv_app's acks, in rounds) and `done_scan<N>` (S34, S35: whichever input has a token) | (none) | **dk-seq** | built here |
| `st_wr`: the `stat` buffer's writer | (the memplan lists `stat` under `dk_seq`) | **dk-seq** | built here; a synchronous `tapa::mmap` of 64-bit words in the kernel program |

Nothing is unowned. `d_embed` and `d_anorm` are `dk-elem`'s by the contract and built here;
if `dk-elem` takes them these copies are retired.

## The kernel program (2026-11-27): `hw/tapa/dk_kernel.cpp`

One C++ file holds `dk_top` with every unit real: the file `tapa compile` builds and TAPA's
software simulation runs (host: `sim/tapa/host.cpp`). No stand-in is left on it.
Configurations: toy-D (E = 2) and toy-D1 (the same kernel with one engine serving both K/V
ports). Reference: `DkEmulatorUnit` under `model/systems/system_toyD_unit.toml`. Pins:
`study.toml`.

| Owner, pin | Units | In TAPA's software simulation |
|---|---|---|
| this study | `dk_seq`, the bus demux and merge, `cmd_fan` (w_rd, kv_app), `done_mrg` (kv_app), `done_scan` (S34, S35), `st_wr` (on a `tapa::mmap`), `d_embed`, `d_anorm` | HLS C++ |
| `dk-elem` 46c8eeb | `d_state`, `d_norm`, `d_quant`, `d_rscale`, `d_rope`, `d_swiglu`, `d_had`, `d_argmax` | HLS C++ (its cores; its one-line task bodies repeated in the kernel file, a framework limitation noted by the study) |
| `dk-qkv` 359b29f | `d_qkv` | HLS C++ (its core; against dk-elem's shared headers, F15) |
| `dk-mem` be1b281 | `e_rd`, `g_rd`, `r_rd`, `t_rd`, `w_rd[k]`, `kv_app[j]`, `kv_mem[j]`, `attn_rmux[e]`, `p_wr` (`d_probe`) | HLS C++ on TAPA's memory model |
| `dk-attn` 48a8bb5 | `attn_k` as `attn_task[e]` | its RTL, Verilated (`asp export cmodel --wrap tapa`) |
| `lin4` 7f72cca (`lin4s`) | the split engine: `l4_tdec`, `l4_tfork`, `l4_tlane` x P, `l4_tcoll` as the called tasks `lin4_dec`, `lin4_fork`, `lin4_lane`, `lin4_coll` (the l1b graph and toy-Ds; `gen_dk_top.py kernel l1b`) | their RTL, Verilated at NP = 3 for toy-Ds; placeholder headers under `tapa compile` |
| `lin4` 0d0560d | `l4_eng` (command decoder, activation gate, lane groups, collector) as `l4_eng_task`, detached | its RTL, Verilated, exported at NP = 3 from a clone at the pin (`sim/export_units.sh`, a framework limitation noted by the study) |

Not hardware in a simulated call: the memories (host vectors behind TAPA's memory model, not
HBM or DDR) and every FIFO (TAPA's software channels). A detached task's model is built
anew for each kernel call, so `l4_eng` starts each call from reset in this simulation; the
joined tasks keep no state across calls either except what the host re-loads. Back-to-back
calls without reset are covered for the HLS tasks by the 12 + 12 call (their C++ state is
static only where the unit keeps state) and for the RTL units by their own studies' stall
harness runs, not here.

The stand-in graphs `gen/dk_top_toyB.h` and `dk_top_toyD.h` (P5 attention, checked against
`DkEmulator`) keep stand-ins for `lin4`, `d_qkv`, `kv_app`, the engines, `attn_rmux`,
`kv_mem` and `t_rd`: the attention unit cannot run at toy-B's head dimension 16. Real
there: `dk_seq`, the glue, `d_embed`, `d_anorm`, dk-elem's eight tasks, dk-mem's `e_rd`,
`g_rd`, `r_rd`, `w_rd[k]`, `p_wr`.

## Branch `l1b` (2026-11-28): the 32-master structure

Pins on this branch: the kernel at 5b07974, `dk-mem` at a16fda0, the others as above.
Configurations `toy-Dm` (toy-D in l1b's structure) and `l1b` of `hw/tapa/gen_dk_top.py`.

| Unit (contract id) | Owner | On this branch |
|---|---|---|
| `sb_rd` (23), `sb_rw` (24): one master each for `sba` (embedding, forced tokens, gains, kvtab) and `sbb` (rope, status block, dump) | `dk-mem` | its tasks as they are; response streams at `dk_pack.sb_rsp_words`' depths |
| `e_rd`, `g_rd`, `t_rd` (clients 0, 1, 2 of `sb_rd`), `r_rd`, `d_probe` (clients 0, 1 of `sb_rw`) | `dk-mem` | its `*_sb` forms: no memory port, a request and a response stream |
| the status block's writer, client 2 of `sb_rw` (the contract says `dk_seq`) | **dk-seq** | `st_sb` (`hw/glue/glue.h`, task `K_stat_sb`) between `dk_seq`'s stat stream and S43/S44; `st_wr` (`K_stat`) remains for the per-task-master toys |
| `lin4` | `lin4` | the split form (four called tasks) in both configurations |

`dk_seq` itself changed in one place: the probed-steps bound of its scalar check
(`SQ_STEPS_MAX`, from the kernel's `dk_pack.probed_steps_max`). The table's unit order is
the masters' client order (the study's design log, 2026-11-28).

## Branch `l1b-x` (2026-11-28): the SLR0|1 crossing narrowed

Glue of this study (`hw/glue/glue.h`, task bodies in `hw/tapa/dk_kernel.cpp`), in the
32-master structure only (`toy-Dm`, `l1b`). `xa_*` tasks are meant to be placed above the
memory side (with `d_qkv` and the small-buffer clients), `xb_*` below it (with `kv_app` and
`sb_rd` / `sb_rw`). Every loop has the pipeline off. No unit's interface changes.

| Task (instances) | Stage | What it does |
|---|---|---|
| `xa_fan_app` (1), `xb_fan_app` (1) | `cmd_fan3` | `kv_app`'s command stream to three: above to the two `xa_*` K/V tasks and across; below to the two `xb_*` K/V tasks and `K_fan_kv` |
| `xa_kvt_merge` (1) | `kv_frames_merge` | `d_qkv`'s eight S17 streams to one (`x_kvt`): per APPEND one frame a head in head order |
| `xb_kvt_split` (1) | `kv_frames_split` | `x_kvt` back to eight (`kvtok_b`, 8 deep) for `kv_app[j]`; `GL_DEFECT 1` swaps heads 0, 1 (planted) |
| `xb_ack_merge` (1), `xa_ack_split` (1) | the same two stages, one-word frames | the eight S18 acks to one (`x_ack`) and back to `d_qkv` |
| (removed) `xa_sbq_pack`, `xb_sbq_unpack` | | the read clients' 51-bit requests: replaced by dk-mem's split below |
| `sb_arb_rd`, `sb_arb_rw` (no unit id) and `sb_rd` (23), `sb_rw` (24) | dk-mem `sbsplit` 9c1642d | each small-buffer master as an arbiter with the clients (above) and a server owning the AXI master (below), one tagged request stream (`sba_xreq` 52 bits, `sbb_xreq` 257) and one answer stream (`sba_xrsp`, `sbb_xrsp`, 257) between them; the clients unchanged; `K_stat_sb` (an sbb client) now goes above with its arbiter |

The command-level model (`model/dk_cmdsim.py`) models units on named streams, not glue
(the fans and merges of the existing graph are not in it either): these tasks move words
without changing them, so the model is unchanged. They are checked by the kernel program's
software simulation and RTL co-simulation, the planted head swap, and `asp lint
--hls-build` on the TAPA build (it scans every task of the work directory).
