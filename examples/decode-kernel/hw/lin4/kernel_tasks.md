# lin4 in a kernel graph: the tasks, their streams and how to export them

For the kernel's integration. One page; the reasons are in the study's design log (2026-11-27, the
entries on the split form) and `walkthrough.md` (`l4_tdec`, `l4_tfork`, `l4_tlane`,
`l4_tcoll`, `l4_owed`, `l4_split`). `NP` is the kernel's `P` (2 toy-B, 3 toy-D, 24 `l1b`).

## Two forms, the same words

| Form | Tasks | Control | Use |
|---|---|---|---|
| joined | `l4_eng` (one task) | detached (no start, no done) | toy sizes; must sit in the control SLR |
| split | `l4_tdec`, `l4_tfork`, `NP` x `l4_tlane`, `l4_tcoll` | called: `ap_start`/`ap_done` once per kernel call | `l1b`: each task placed on its own |

`hw/rtl/l4_split.sv` joins the split tasks by two-word FIFOs and passes `l4_eng`'s bench
word for word (`tb/l4_split`), at NP = 2, 3 and 24.

## The split form's streams

Widths are the payload; `+ last` where the stream is framed. Names in brackets are the
unit's header labels, which `asp export` uses as FIFO argument names unless `--stream
LABEL=NAME` renames them.

| Stream | From -> to | Bits | What |
|---|---|---|---|
| S1 `c` | `dk_seq` -> `l4_tdec` [`c`] | 128 | commands (kernel contract 3.2) |
| S2 `t` | `l4_tdec` [`t`] -> `dk_seq` | 128 | one token a command; END's: value = the call's commands, status = its first nonzero status |
| S8 `x` | `d_quant` -> `l4_tdec` [`x`] | 256 + last | activation frames, one a LOADX |
| `q` | `l4_tdec` [`q`] -> `l4_tfork` [`q`] | 257 + last | the tagged stream, in command order (below) |
| `lx_k` | `l4_tfork` [`lx_k`, a bundle of NP] -> `l4_tlane` k [`lx`] | 257 + last | the tagged stream again, a run word with port k written in |
| S10 `wb_k` | `w_rd[k]` -> `l4_tlane` k [`w`] | 256 + last | weight frames, one a RUN |
| S11a `lane_k` | `l4_tlane` k [`o`] -> `l4_tcoll` [`l_k`, a bundle of NP] | 128 + last | one word a row |
| `cr` | `l4_tfork` [`cr`] -> `l4_tcoll` [`r`] | 10: void [0], code [8:1], end [9] | a run's descriptor, or the call's end |
| `d` | `l4_tcoll` [`d`] -> `l4_tdec` [`d`] | 40: status [7:0], rows [39:8] | a run's done word |
| S11 `acc` | `l4_tcoll` [`o`] -> `d_rscale` | 128 + last | rows; bit 127 on the last word of a stub or flagged frame |

**A tagged word** (`q`, `lx_k`; bit 256 is the tag):

- tag 0: an activation word (bits 255:0, with the stream's `last` on a frame's last word);
- tag 1, bit 255 = 0: a run word: void [0], code [8:1], layer [16:9], rows a port [32:17],
  port [40:33] (0 on `q`; `l4_tfork` writes k on `lx_k`);
- tag 1, bit 255 = 1: the end-of-call word (all other bits 0), one for each END.

Bundles (`[stream x NP]`): `l4_tfork`'s `lx` (NP output FIFOs `lx_0 ..`), `l4_tcoll`'s `l`
(NP input FIFOs `l_0 ..`). `l4_tlane` is one task instantiated NP times; nothing in it
depends on its index (the port index comes in the run word).

## What the graph must keep

- **The one order rule.** Commands reach the lane groups in the decoder's order, on one
  stream: connect `q` and each `lx_k` as plain FIFOs and never merge, split or reorder
  them. (A lane group loads a waiting vector before it takes a go, so the order on its
  stream is the order it acts in.)
- **Calls.** Every task is started once per kernel call and is done when the call's END
  has passed it: `l4_tdec` when END's token and the end-of-call word have left, `l4_tfork`
  when every output has taken that word, a lane group and the collector when every run
  before it has written its last word. A call that sends lin4 no END never ends. Nothing
  is reset at `done`: the vector a call leaves is the next call's.
- **FIFO depths.** None relied on beyond TAPA's minimum: every task takes its command
  stream through a two-word FIFO of its own with a registered ready, and reads a weight
  frame, a lane frame or an activation frame only for a command it has taken, so a
  producer that writes early simply waits. The depths that keep `w_rd` and `d_quant`
  moving are the kernel's (its contract 3.9, point 10).
- **Ports.** With inputs 1.5 ns after the clock and outputs 2.2 ns before it, each task
  meets 300 MHz out of context at NP = 24 (`verdict.md`, the engine's table).

## Export

```
asp -C lin4 export rtl l4_tdec  --out DIR/dec  --wrap tapa --task lin4_dec  --inline --set NP=24
asp -C lin4 export rtl l4_tfork --out DIR/fork --wrap tapa --task lin4_fork --inline --set NP=24
asp -C lin4 export rtl l4_tlane --out DIR/lane --wrap tapa --task lin4_lane --inline --set NP=24
asp -C lin4 export rtl l4_tcoll --out DIR/coll --wrap tapa --task lin4_coll --inline --set NP=24
asp -C lin4 export rtl l4_eng   --out DIR/eng  --wrap tapa --task lin4 --detached --stream w=wb --inline --set NP=24
```

The first four are the default call form (the units have `start` and `done`); `--task` may
not be the unit's own name. Each task under back-pressure and over calls with no reset:

```
python scripts/stall_streams.py OUT l4_tlane 0 2      # prints the --stream ... --calls 8 arguments
asp harness stall DIR/lane --top lin4_lane <those arguments>
```

(`scripts/stall_streams.py OUT UNIT [LANE [SESSIONS]]`: the engine bench's session cut at
its four ENDs into calls; for another NP set `ASP_PARAMS='{"NP": 24}'` for the script
only, never for `asp export`.)
