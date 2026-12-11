# The memory tasks as TAPA tasks: how another study uses them

`tapa/dk_mem_tasks.h` defines the nine TAPA tasks of this study. Each is a one-line body
around its core in `hw/hls/<task>.h`. Pin this study (`[[depends]]`) and compile the
kernel's top with:

- `-I <dk-mem>/hw/hls -I <dk-mem>/hw/hls/gen -I <dk-mem>/tapa`, and `#include
  "dk_mem_tasks.h"`.
- Tool versions: TAPA 0.1.20250815 and Vitis HLS 2023.2. These are the versions verified.

Words and streams are those of the kernel contract (`decode-kernel` contract.md at
the commit pinned in study.toml).

## What the header brings in

- **This study's `params.h`** (`hw/hls/gen/params.h`, rendered from `model/config.py`).
  - Model sizes: `N_LAYERS`, `D_MODEL`, `D_FF`, `N_HEADS`, `N_KV`, `HEAD_DIM`, `VOCAB`,
    `PAGE_T`, `W_E`, `BEAT_W`. They are toy-D by default; the l1b point is `--set
    N_LAYERS=16 D_MODEL=2048 D_FF=8192 N_HEADS=32 N_KV=8 VOCAB=128256`, then `asp regress
    --regen`.
  - Build constants: `KV_RQ`, `KV_WQ`, `KV_MAX_BEATS`, `RMUX_E` (engines), `KV_BOUND` (0).
  - Unit ids: `UNIT_*`, as the kernel assigns them.
  - `TB_DEFECT`: always 0 in the design. It only plants negative controls.
  - Derived values: `G_Q`, `QKV_ROWS`, `GAIN_ROWS`, `RAW_PAGE`.
  - The header guard is `PARAMS_H`. If another study's `params.h` shares that guard, the
    two clash. Compile this header in a translation unit of its own until the kernel's
    generated layout header exists.
- **Every type and function in `namespace dkm`**:
  - stream words: `dkm::cmd_t`, `dkm::done_t`, `dkm::beat_t`, `dkm::wbeat_t`, ...;
  - command helpers: `dkm::cmd_fields`, `dkm::done_word`.

  So the header can sit beside another study's `cmd_fields` and `done_word`.
- **Macros, not namespaced**:
  - opcodes: `OP_*`;
  - statuses: `ST_*`, plus `ST_VOID` (internal);
  - flags: `FLAG_PROBE`, `FLAG_FORCED`, `FLAG_VOID` (16);
  - constants and hooks: `BEAT_BYTES`, `KB4`, `BRESP_*`, `RMUX_PORTS`, `TAB_BEATS`,
    `KVTAB_STRIDE`, `EMB_ROW_BEATS`, `VEC_W`, `DK_PIPELINE`, `DK_PARTITION`, `DK_INLINE`,
    `NB_READ`, `NB_WRITE`, `HLS_INT`, `HLS_UINT`, `HLS_UNROLL`.
  - An identical redefinition is harmless. A different value is a compile error, which is
    the safe outcome.

## Tasks

Notation used below:
- `am` stands for `tapa::async_mmap<dkm::beat_t>`.
- A stub is one word with `last` on a framed stream, or the marked word on a one-word
  stream (contract 3.2).
- Every commanded task ends at END and sends its END token(s) with the call's first
  nonzero status.
- A void command (flag 16) does no work, touches no memory, writes stubs and answers 0.

| Task | Signature (streams, then memory, then scalars) | Stream | Neighbours it assumes |
|---|---|---|---|
| `w_rd` (one per weight port) | `cmd` in, `mem` am, `wb` out (257) | S1, `w_k`, S10 | `dk_seq` sends STREAM (arg0 base beat, arg1 beats) and END. No done token. Refused or void: one zero beat with `last`. |
| `kv_mem` (one per K/V port) | `mreq` in (72), `mrsp` out (259), `aw` in (64), `w` in (289), `b` out (8), `mdone` out (128), `mem` am, `kv_bytes` u64 | S25, S26, S19, S20, S21, S35, `kv_j` | Ends after the eoc request word (S25) and the appender's end word (S19). A request word is checked a cycle after it is taken. Every read refusal is `attn_rmux`'s, made before the request reaches the port. Its own read check (0 or more than 16 beats, unaligned, across 4 KiB: zero-valued beats with `last`) is a backstop that no routed request reaches. `kv_bytes` is the buffer's size: every write burst past it is dropped and answered SLVERR. That is also a backstop, since `kv_app` refuses such a token first. Its five END counters are on S35. |
| `attn_rmux` (one per engine) | `areq` in, `arsp` out, `mreq[RMUX_PORTS]` out, `mrsp[RMUX_PORTS]` in, `rdone` out, `eng` u32, `kv_bytes` u32 | S23, S24, S25, S26, S34 | Engine `eng` serves ports `j = eng, eng + E, ...`, local port `j / E`. Bits 30:28 are stripped. Refusals: a port it does not route, an address bit above 30 set, or `addr[27:0] + 32 beats > kv_bytes`. A refused request gets exactly its count of zero-valued beats (one for a count of 0), its tag, and `last` on the final beat. At the call's first refusal it writes an early token on S34 (status 9, phase 0, value the request number from 1) before that request's first zero beat. Its three END counters follow, counter 0 being a cycle count. Each `mrsp[k]` has a two-entry buffer. |
| `kv_app` (one per KV head) | `cmd` in, `done` out, `tok` in (257, 6 words), `ack` out (32), `aw` out, `w` out, `b` in, `kv_bytes` u64 | S1, S2, S17, S18, S19, S20, S21 | `d_qkv` sends six-word frames with the held `sv` beat. `kv_mem` answers one S21 word per burst. `kv_bytes` is the port buffer's size, the same value as its `kv_mem`'s. An append whose page passes it (`page_addr + RAW_PAGE > kv_bytes`) is refused before any burst with status 5, so a token is written whole or not at all. No burst is issued on a status 2, 5, 7 or 8, a void command, a stub, or `sv` = 0. The ack is still sent: its status nonzero is the stub, and a void command acks 8. END sends the end word on S19. |
| `g_rd` | `cmd` in, `done` out, `mem` am, `gain` out (513) | S1, S2, `gains`, S36 | ROW: arg0 is the row (below `2L + 1`), arg1 must be `D_MODEL`. |
| `r_rd` | `cmd`, `done`, `mem` am, `rope` out (513) | S1, S2, `rope`, S37 | ROW: the row is the command's **step**; arg0 (the position) is information only; arg1 must be `HEAD_DIM`. |
| `t_rd` (kernel unit 22) | `cmd`, `done`, `mem` am, `tab` out (257) | S1, S2, `kvtab`, S40 | ROW: arg0 layer, arg1 beats `N_KV KVTAB_STRIDE / 32`. |
| `e_rd` (kernel unit 21) | `cmd`, `done`, `row` out (257), `tokin` out (32), `emb` am, `tok` `tapa::async_mmap<dkm::tokw_t>` (32-bit) | S1, S2, S39, S33, `emb`, `tokin` | EMBED: arg0 token, or `forced[step]` with flag FORCED. Done token value is the token. Refused (token not below VOCAB) or void: S39 stub and S33 `0xFFFFFFFF`. |
| `p_wr` (= `d_probe`) | `cmd`, `done`, `pr_h` in (513), `pr_tap` in (257), `pr_q` in (257), `pr_tok` in (256), `pr_tokin` in (32), `dump` am (write channels), `probe` u32 | S1, S2, S29-S33, `dump` | Writes the contract 3.8 record of step s. A stub input (an early `last`, S33 all ones, S32 bit 255) or a void command writes nothing and answers 8 or 0. Done tokens follow the write responses. END value is the bytes written. |

## Facts a top-level builder needs

- **Scalars.** One top scalar per task port (TAPA T1); `kv_app[j]` and `kv_mem[j]` each
  take the port's `kv_bytes` (the test graph `KvTop` passes two top scalars of one value). Invoke arguments cannot be
  expressions (T3), so `kv_mem`'s 64-bit `kv_bytes` and `attn_rmux`'s 32-bit one are two
  top scalars, and each engine's `eng` is its own scalar (`rmux_eng<e>`).
- **Bursts.** `async_mmap` merges consecutive beat indices into bursts of up to 32 beats,
  cut at 4 KiB. It limits nothing outstanding, and it drops RRESP and BRESP.
- **Rates, measured in co-simulation on TAPA's AXI RAM model:**
  - `w_rd`: 0.94 to 0.97 beats a cycle;
  - `kv_mem`: 0.96;
  - the readers' single rows pay one round trip each.
- **FIFO depths in the test graphs** (enough at the measured rates): 4 on command and
  request streams, 32 on data streams.
- **Timing.** Every task meets 300 MHz out of context with ports untimed. With the shell's
  port model (1.5 ns in, 2.2 ns out) every task misses by 0.8 to 1.3 ns on port-to-port
  paths (address adder, `ap_fifo` handshakes). The graph's FIFOs and relay stations are
  what decides real timing (the study's design log, "Cost").
- **Loop forms.** All loops are written in the forms Vitis pipelines at II = 1 under TAPA:
  - the `kv_mem` loop has depth 1;
  - `attn_rmux`'s loop has depth 3;
  - the readers' loops have depth 2.

  One exception: in this study's Vitis-top build (not TAPA), `attn_rmux` comes out at
  II = 2.
- **Known cost oddity.** `kv_app` maps its six-word frame copy to 7.5 BRAM tiles;
  registers would do.

## The small-buffer forms (kernel 2026-11-28, contract 3.10)

The platform gives a kernel at most 32 HBM masters, so the small tables sit in two
buffers with one master each.

- **Each master is two tasks** (2026-11-28, the study's design log "split"): an arbiter, placed
  with the clients, and a server, which owns the AXI master. One tagged request stream
  (`xreq`) and one answer stream (`xrsp`) join them, so only these two cross a boundary
  between the masters and their clients.
  - **`sb_arb_rd`**: `istreams<sbw_t, 3> req`, `ostreams<sbw_t, 3> rsp`,
    `ostream<sbqa_t> xreq` (`ap_uint<52>`), `istream<sbw_t> xrsp`. Clients: 0 `e_rd_sb`,
    1 `g_rd_sb`, 2 `t_rd_sb` (S41.c, S42.c). No unit id.
  - **`sb_rd` (unit 23)**: `istream<sbqa_t> xreq`, `ostream<sbw_t> xrsp`,
    `async_mmap<beat_t> sba`. Read only.
  - **`sb_arb_rw`**: the same with `ostream<sbqb_t> xreq` (`ap_uint<257>`). Clients:
    0 `r_rd_sb` (reads only), 1 `p_wr_sb`, 2 `dk_seq`'s status writer (S43.c, S44.c).
  - **`sb_rw` (unit 24)**: `istream<sbqb_t> xreq`, `ostream<sbw_t> xrsp`,
    `async_mmap<beat_t> sbb`.
  - **Link words.** `xreq` holds the client's header `[49:0]` and the client at
    `[51:50]`.
    - On sba it is 52 bits and one word a request. That includes a write's header
      (`[48]` = 1): the arbiter drops its data, and the server answers status 9.
    - On sbb, `last` is at bit 256, and a write's data words follow as sent.
    - `xrsp` carries the response words below, unchanged.
  - **Link depth: 2 or more.** Any depth of at least 1 is deadlock-free by construction.
    The beat rate (one a cycle) and the per-request latency (about 4 cycles more than the
    old single task) were measured at depth 2 with no relay stations; each relay station
    adds to the latency.
- **Clients**: `e_rd_sb`, `g_rd_sb`, `t_rd_sb`, `r_rd_sb` and `p_wr_sb` keep their per-task
  forms' commands and output streams. Each replaces its memory master with an `sbw_t`
  request/response pair.
- **Words** (`sbw_t` = `ap_uint<257>`, a beat with last at bit 256):
  - A request is a header (`[31:0]` byte offset, `[47:32]` beats, `[48]` write, `[49]` end
    of call) and, for a write, its data beats to `last`.
  - A response is the read's data beats, then a status word (`[7:0]` status, `[23:16]`
    client, `last`).
- **Wiring**: pass one `tapa::streams<sbw_t, 3, depth>` for req and one for rsp. Invoke the
  clients in client order, then the arbiter, then the server, with one `tapa::stream` each
  for `xreq` and `xrsp`; each client invoke takes the next element (tapa/dk_mem_tests.cpp
  SbaTop, SbbTop). Only the link crosses a boundary if every client sits on the
  arbiter's side of it.
- **Response depths** (required, contract 3.10). Every response stream must hold its
  client's largest response, or the master can deadlock on a client whose output is
  stalled (SbaGateShallowTop shows it).

  | Master | Client | Words at l1b |
  |---|---|---|
  | sba | e_rd | 66 |
  | sba | g_rd | 257 |
  | sba | t_rd | 161 |
  | sbb | r_rd | 9 |
  | sbb | d_probe | 1 |
  | sbb | dk_seq | 1 |

  `SBA_RSP_DEPTH` and `SBB_RSP_DEPTH` (sb_mux.h) are the largest per master, for one
  `tapa::streams` depth.
- **End of call**: each client sends an end-of-call request after its END done token. The
  arbiter sends one end-of-call word on the link after all three clients have, and both
  tasks end; neither has a done token. `dk_seq` must send its
  own end-of-call request on S43.2.
- **Refusals**: status 9 is given at one place, the master's region table
  (`model/config.py` `small_regions`, which equals the kernel's `dk_pack.small_regions`).
  - A refused read reaches the client's output as a stub. A vector row's final word
    carries all lanes `0xFFFFFFFF`. S39 and S40 get one more zero word, so they are stubs
    by length.
  - Status 8 is a write frame not `beats` long. It can leave beats written, but only in
    the stat region: sba and sbb's reader take no writes, and `p_wr_sb` writes no frame of
    the wrong length.
- **Write clients hold the whole frame before the header.** `p_wr_sb` buffers each frame
  (`P_FRAME_BEATS`, 257 beats at l1b) and only then sends its write request. `sb_rw` serves
  one whole request at a time. A header sent before its data would make it wait on a
  producer that may itself wait on a read through `sb_rw` (QCODES and `r_rd`); see the test
  graph SbbRaceTop. `dk_seq`'s stat writer must follow the same rule.
