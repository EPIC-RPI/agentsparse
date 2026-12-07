# Card memory plan (`asp memplan`)

Where do a design's residents (the weights, the KV cache, the tables) go on the card,
do they fit, how many masters of what width does that take, how many bytes a decoded
token reads from each memory, and what tokens-a-second ceiling does the bandwidth
allow? `asp memplan` answers from a small plan file and a data file of the card's
memories. It is arithmetic over stated inputs: it writes no record, and every number it
leans on is printed with its source and whether it was measured, published, read from a
vendor file, simulated or assumed.

```
asp memplan docs/examples/memplan_llama31_8b.toml                   # one row per sweep point
asp memplan docs/examples/memplan_llama31_8b.toml --set wbits=4 --set ctx=16384 \
    --set attn=sparse --set w_width=256                             # one point in full
asp memplan PLAN --set ... --link                                   # + sp= lines for v++
asp memplan PLAN --json out.json                                    # every point, structured
```

`--set K=V` pins a sweep axis or overrides a parameter (`--set n_w=24`). Exit code 0
when every point fits, 1 when one is refused, 2 for a plan that does not parse.

## 1. The card data file

`agentsparse/memplan/data/u280.toml` (another card: a file beside it, `--card NAME` or a
path). Per memory kind: count, capacity, SLR, the platform's master limit and the rule
the planner applies (`masters_per_memory`: 1 for an HBM pseudo-channel, 15 for a DDR
bank), the memory's own rate, and for HBM the bank structure (16 banks of 1 KiB pages,
period 16 KiB). Per master: the sequential read rate by memory, width and clock. Per
gather: the fraction of that rate scattered bursts get, by burst length. Every entry
carries `src` and a kind; the file's header lists the kinds.

The file is the framework's one model of the card's memories: the operator kernel's memory
plan (`harness/operator/memory_plan.py`: channel counts, capacities, DDR master limit and
the DDR banks' topology names), the engine array's checks, the host stand-in's address
layout (`runtime/hostmem.py`), the simulation presets and pricing profiles with a bank map
(`hwtools/sim.py` `U280_BANK_MAP`, `estimators/hbm_pricing.py`) read their numbers from it
(`tests/test_u280_memory_model.py` checks it against a bitstream's memory topology).

What it holds for the U280 (`xilinx_u280_gen3x16_xdma_1_202211_1`):

| Item | Value | Kind |
|---|---|---|
| HBM | 32 pseudo-channels of 256 MiB, all in SLR0 | config (platforminfo, MEM_TOPOLOGY) |
| HBM pseudo-channel rate | 13.27 GB/s (raw 14.4) | published (Shuhai; PG276) |
| one 256-bit master at 300 MHz | 9.30 GB/s (0.969 beats a cycle) | measured, operator shell, in a study not included here |
| one 512-bit master at 300 MHz | 12.6 GB/s | measured, earlier HLS kernels (`estimators/hbm_pricing.py`) |
| 512-bit at 200 / 250 MHz, 128-bit at 300 | 12.67 / 13.1 / 4.7 GB/s | published (When HLS Meets FPGA HBM) |
| scattered 1 / 4 / 16-beat bursts, HBM 256-bit | 0.21 / 0.69 / 1.0 of sequential | measured (`harness/memory_path/CALIBRATION.md`) |
| bank traps | regions a multiple of 16 KiB apart share a bank | measured (same) |
| DDR4 | 2 banks of 16 GiB, bank0 SLR0, bank1 SLR1, 15 masters each | config |
| DDR, one 256-bit master at 300 MHz | 9.6 GB/s (1.000 beats a cycle), 19 bursts in flight | measured (probe32 bitstream, `op_rd_probe`, 2026-11-24) |
| DDR bank rate | 18.0 GB/s (two 256-bit masters, sequential; 16.8 GB/s scattered 512 B) | measured (same); a 512-bit or other master: 85 % of width x clock assumed, at most the bank |
| DDR short bursts, 256-bit, one master | 1 / 4 / 16 beats: 0.226 / 0.931 / 1.0 | measured (same; 1 and 4 beats sequential) |
| HBM concurrency | 1 to 28 masters, one per pseudo-channel: each 1.000 beats a cycle, 268.8 GB/s for 28 | measured (same) |
| PLRAM | 6 x 128 KiB, two per SLR | config; rate assumed |

A width and clock not in the table takes the efficiency of the nearest listed clock at the
same width (or the memory's default efficiency) and is listed under the point's
assumptions.

## 2. The plan file

TOML. Every number may be an expression (a string) over the parameters defined before it:
`+ - * / // % **`, comparisons, `and or not`, `a if c else b`, `ceil floor min max int
round`. Nothing else parses.

| Key | What |
|---|---|
| `title`, `card` (default `u280`), `clock_mhz` (default 300) | every clock above 0; `read`, `frames` and `cycles_per_token` 0 or more (a negative read would cancel another resident's); a memory index (`HBM[40]`) must exist on the card. Each is refused with a message, exit 2 |
| `[kernel]` `name`, `shell` | the compute unit is `<name>_1`; `shell = "operator"` reserves `HBM[0:7]` for the operator shell's own masters and checks engine arrays against its rules |
| `reserve = ["HBM[0]", ...]` | memories no resident may use |
| `[sweep]` | axes, each a list; the plan is evaluated at their product |
| `[params]` | named numbers or expressions, in order |
| `[source]` | `name = "kind: text"` per input, kind one of measured, simulated, published, config, derived, assumed; the assumed ones are listed with every point |
| `[[unit]]` | `name`, `count` (instances), `phase`, `width` (bits, default 256), `clock_mhz`, `cycles_per_token` (per instance, optional), `args` (kernel argument names: a pattern, or a table per memory kind, with `{k}` the instance), `engines` (operator shell: the unit replicated as an engine array) |
| `[[resident]]` | `name`, `unit` (who reads it), `bytes`, `shards` (default: the unit's count; a multiple of it, instance i holds a contiguous block), `memory` (kinds or ranges in order of preference: `["HBM", "DDR"]`, `"HBM[24:31]"`), `read` with `per = "token"` or `per = "frame"` and `frames` (frames a token), `shape` (`stream` or `gather`, with `beats` a burst), `share` (a tag: residents with the same tag may share their instance's master), `beside` with `assume` (its own master on the memory of another resident's master; below) |

## 3. Placement

Greedy, residents in file order, instance by instance (`agentsparse/memplan/place.py`):

- An instance reads a memory through one master bound to that memory alone. Everything
  it holds there sits inside it, so no master crosses the HBM lateral switch, and a
  shard larger than one memory is refused, never spilled into a neighbour.
- `beside = "<resident>"` with `assume = "<the latency this resident's reads may take>"`: the resident gets its own master on the memory of that resident's master for the same instance (else its first), past the card's masters a memory (one for an HBM pseudo-channel). For a small table beside a large stream: the masters of one memory take turns at its controller, so the plan states the assumption, the placement warns of it and the connectivity file carries it as a comment; it is not measured. The named resident comes earlier in the file. Before, such tables were bound by hand after `no memory left for a new master`.
- Two residents of one instance share a master only when they declare the same `share`
  tag; otherwise each takes its own master, and on HBM its own pseudo-channel (one master
  a pseudo-channel: two on one were never measured). A DDR bank takes up to 15 masters,
  which share its rate. A shared master sits inside the range every resident of its tag
  declares for that kind (`"HBM"` and `"HBM[24:31]"` together: a pseudo-channel of
  24..31); ranges that do not meet are refused, never placed outside one of them. Known
  conservative refusal: the intersection is taken over every resident of the tag that
  lists the kind, also one that ends up on its next kind (a resident with
  `["HBM[0:3]", "DDR"]` that goes to DDR still narrows its tag's HBM range), so a plan
  with a placement can be refused; give such residents different tags.
- A resident tries its `memory` list in order. Its instance's existing master for that
  kind must have room (else the next kind); a new master takes the memory with the
  fewest masters, then the lowest index, that has room. Nothing that fits nowhere is
  dropped: the point is refused with the reason per kind tried.
- **Bank-trap offsets.** On HBM each region starts on its own bank window: base offset =
  a residue modulo 16 KiB, residues 1 KiB apart for sequential reads and bursts of 16
  beats or more, 4 KiB for 4-beat gathers (2 KiB for 8-beat, not measured). This is the
  measured trap and its fix (`harness/memory_path/CALIBRATION.md` sec. 4: four streams
  whose regions are a multiple of 16 KiB apart read at 0.943 of the port, 1 KiB off the
  period at 0.999). A window is taken modulo the 16 KiB period: a wide one that starts
  near its end (three 3-beat gathers take 6 KiB windows at 0, 6 and 12 KiB) also covers
  the first banks. With more concurrent regions in one pseudo-channel than windows the
  point is placed with a warning. Offsets are inside one buffer per memory, and they are
  **advisory**: no tool applies them today (the runtime allocates its own buffers, 4 KiB
  aligned, first fit, and XRT places them on the card), so the ceiling assumes a layout
  you must make by hand (a consumer is proposed, not built). DDR and PLRAM
  regions start on 4 KiB boundaries.

On the two examples the greedy order gives the hand-made layout; no solver is used.

## 4. The ceiling

A token runs the units' phases one after another (batch 1); a phase lasts as long as its
longest term: a master's bytes over its rate (gathers at the measured fraction), a
memory's bytes from all its masters over the memory's rate, or a unit's
`cycles_per_token` at its clock. The ceiling is one over the sum; the binding constraint
printed is the longest phase's longest term. Not in it: contention between masters on
different memories (the planner treats channels as independent, which has not been
measured with several of our masters at once), writes (a KV append), host dispatch,
prefill, sampling. Read every ceiling as an upper bound.

## 5. Link-time binding

`--link` prints one `sp=<kernel>_1.<argument>:<MEMORY>` line per master, the format
`harness/operator/fpga/build.py` writes into a link configuration, for a kernel whose
masters carry the plan's argument names. For `shell = "operator"`, a unit marked
`engines` also gets the `asp deploy build` options that bind an engine array
(`--engines op_spa=8 --engine-pcs 8,...`; engine arrays are experimental and frozen, `docs/ROADMAP.md`), checked by the engine array's own rules
(`harness/operator/engines.py`: a power of two 1..32, least-loaded dispatch 1..16,
distinct pseudo-channels, none of the shell's). A master of an engine on another memory than HBM is printed as a gap:
the operator shell gives an engine one HBM master today.

## 6. The two examples

`docs/examples/memplan_llama31_8b.toml` and `memplan_llama32_1b.toml`: decode at batch 1,
weights sharded over 24 HBM masters (28 for 8B int8, which does not fit 24), the KV image
of KV head h on the pseudo-channel of attention engine h (metadata and bit planes
sharing its master), the KEY/VAL planes moved to DDR by the placement where the
pseudo-channel is full, the embedding table in DDR. The attention inputs are the engine
study's simulated numbers (a study not included here: frame bytes and cycles
at 4k and 16k tokens, a line through the two); the 1B engine is that engine halved for a
head dimension of 64, which does not exist.

Tokens a second, 256-bit masters (512-bit weight masters in brackets):

| Model | weights | context | where the planes go | dense attention | sparse engines |
|---|---|---|---|---|---|
| 8B | int4 | 4k | HBM | 47.2 (60.1) | 54.5 (72.4) |
| 8B | int4 | 16k | HBM | 30.5 (35.4) | 50.5 (65.6) |
| 8B | int4 | 64k | DDR | 7.3 (6.9) | 39.1 (47.6) |
| 8B | int8 | 4k | HBM | 27.4 (34.5) | 32.4 (42.9) |
| 8B | int8 | 16k | DDR | 17.1 (18.5) | 29.6 (38.2) |
| 8B | int8 | 64k | DDR | 6.8 (6.5) | 22.1 (26.5) |
| 1B | int4 | 4k / 16k / 64k | HBM | 261.9 / 149.1 / 54.7 | 321.9 / 288.4 / 203.6 |
| 1B | int8 | 4k / 16k / 64k | HBM | 153.8 / 106.4 / 47.7 | 172.7 / 162.5 / 131.6 |

Every sparse point is bound by the weight masters. A dense point is bound by the weight
masters too, except where the dense read outgrows them: the KV masters (8B int4 at 16k
with 512-bit weight masters; 1B int4 from 16k, int8 at 64k), or the DDR banks and
masters wherever the planes are in DDR.

### Against the hand calculation it replaces

These tables were first worked out by hand with a scratch script. The planner
agrees with it to 0.1 tokens a second on every 8B int4 sparse point, the 8B int4 dense
points at 4k and 16k with 256-bit masters, and the 1B sparse ceiling (322 / 289 / 204);
the 0.1 is the embedding row, which the planner reads and the script did not. Where they
differ, the planner is right on the layout the hand calculation itself described:

| Point | Planner | By hand | Why |
|---|---|---|---|
| 8B int4, dense, 512-bit, 4k / 16k | 60.1 / 35.4 | 63.9 / 41.4 | the hand column is labelled "512-bit weight masters" but its arithmetic gave the KV readers 512 bits too; with 512-bit KV masters the planner gives 63.9 / 41.4 as well |
| 8B int4, dense, 64k | 7.3 (6.7 with the assumed DDR rate) | 6.3 | the layout keeps headers and centroids in HBM and moves only the planes to DDR; the hand figure read all 273.5 B a token-head from DDR (7 % more DDR bytes) |
| 8B int8, dense, 4k | 27.4 | 26.6 | the hand table says the KV fits in HBM (it does, on the 4 PCs left) but quoted the figure for KV in DDR |
| 8B int8, sparse, 4k / 16k / 64k | 32.4 / 29.6 / 22.1 | 33.5 / 32.0 / 27.0 | with 28 weight PCs only 4 remain, so 4 engines of two KV heads each, two waves a layer; the hand table used 8 engines in one wave and said so in a caveat ("3-20 % fewer"); the planner puts the loss at 3 / 8 / 18 % |
| 8B int8, dense, 16k / 64k | 17.1 / 6.8 (16.2 / 6.2 assumed DDR) | 15.6 / 5.9 | the header bytes again |
| 8B int8 capacity | 268.13 of 268.44 MB a weight PC | 268.0 | the planner counts one fp16 scale per output row (3 MB in all); the margin is 0.3 MB, not 0.4 |

Placements agree: 8B int4 takes 161.2 MB on each of 24 weight PCs and 37 / 148 MB of KV
on each of 8 KV PCs at 4k / 16k; at 64k 54.5 MB of metadata stays on each KV PC and
4.29 GB of planes go to the two DDR banks, from which a sparse token reads 152.6 MB.

## 7. Limits

- Channels independent, phases additive, reads only: see section 4. The card sweep
  (probe32, 2026-11-24) measured 1 to 28 concurrent 256-bit masters on their own
  pseudo-channels at 1.000 beats a cycle each, so independence holds there; not measured:
  512-bit masters, 29 to 32 HBM masters, two masters on one pseudo-channel. On DDR, two
  banks each loaded by two masters gave 21.9 GB/s, not 36: the bank rate is not additive
  over banks under that load.
- DDR rates measured for 256-bit masters at 300 MHz only.
- SLRs are printed, not planned: all HBM ports are in SLR0 and bank1 is in SLR1; the
  planner does not place units or count crossings.
- Shard counts and engine counts are inputs (an expression may choose them); the planner
  refuses what does not fit but does not search for the count that maximises the ceiling.
