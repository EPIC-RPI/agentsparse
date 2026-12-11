# d_qkv as a TAPA task

`dk_qkv_task.h` defines the TAPA task `d_qkv`, which calls the same template core the Vitis
top (`hw/hls/d_qkv.cpp`) instantiates on `hls::stream`, here on `tapa::istream` /
`tapa::ostream` and `tapa::istreams` / `tapa::ostreams`. Include it with `hw/hls` and
`hw/hls/gen` (or the point's rendered `params.h`) on the include path; it defines the
compatibility macros itself. `tapa_check.cpp` is a compile check (`g++ -std=c++17
-fsyntax-only -I<tapa>/include -I<Vitis HLS>/include -I../hw/hls -I../hw/hls/gen
tapa_check.cpp`).

`qkv_top.cpp` is a one-task TAPA graph of the task (its stream arrays inside, forwarders
to single top ports: a top cannot have istreams / ostreams ports, HLS 207-814), and
`compile.sh OUT` runs `tapa compile` on it as the kernel's graph does (Vitis HLS under one
host slot, `config_rtl -reset all`). The task body overloads `qkv_call` (arrays to the core
as they are, a TAPA stream array as its element handles): the handle form alone fails
Vitis (HLS 207-2709), as dk-seq found (a framework limitation noted by the study).

One invocation per kernel call; S1 commands in until END, one S2 done token a command
(kernel contract 2.3, 3.2, 3.9); unit 9.

| Port | Type | Stream | Words |
|---|---|---|---|
| `cmd` | `istream<cmd_t>` (128) | S1 | BUILD 1 (arg0 `pos0 + s`, information; arg1 `QKV_ROWS`; flags PROBE 1, VOID 16), DRAIN 2 (arg1 stub frames per engine), END |
| `done` | `ostream<done_t>` (128) | S2 | one a command; END: value = commands run |
| `qkv_r` | `istream<vec_t>` (`32 W_E + 1`) | S16 | `QKV_ROWS / W_E` words a BUILD |
| `kvtab_rd` | `istream<kw_t>` (257) | S40 | layer `l`'s `N_KV` entries, `KVT_WORDS` beats |
| `kv_tok` | `ostreams<kw_t, N_KV>` | S17 | `2 + 2 CODE_WORDS` words a token (6 at HEAD_DIM 64, 4 at 16), last on the held beat; a stub is one word |
| `kv_ack` | `istreams<w32_t, N_KV>` | S18 | one a BUILD per head, read after every S17 of the BUILD; a nonzero `[7:0]` stubs the later outputs |
| `frame` | `ostreams<kw_t, N_ENG>` | S22 | frame `j` on `j % N_ENG`: 2 descriptor beats and `Q_BEATS` query beats; a stub is one beat |
| `asig` | `ostream<w32_t>` | S28 | `sigma` per frame; stub `0xFFFFFFFF` |
| `pr_q` | `ostream<kw_t>` | S31 | with PROBE: `Q_BEATS` code beats a frame; a stub is one beat |

Parameters (`hw/hls/gen/params.h`, from `model/config.py`): `W_E`, `HEAD_DIM`, `G_Q`,
`N_KV`, `N_ENG` (the contract's `E`), `PAGE_T`, `L_MAX` and the derived `QKV_ROWS`,
`KVT_WORDS`, `CODE_WORDS`, `Q_BEATS`, `RAW_PAGE`, `KAPPA_C_BITS`. toy-D is the default;
toy-B is `HEAD_DIM=16 G_Q=2 N_ENG=1`; l1b `N_KV=8 L_MAX=16`.
