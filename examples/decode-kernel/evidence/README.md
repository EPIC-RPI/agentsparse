# Evidence of the bitstream on the card

Every number published about the 1B decode kernel on the card, with its source. The bitstream
is `link_1b_n2` (`dk_top.xclbin`, 75,589,167 bytes, sha256
`fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec`; a release asset, not in
this tree; `link/xclbin.sha256` holds the digest), linked from the integration study (dk-seq) at
`7258d8c`; card runs of 2026-11-30, Alveo U280, shell `xilinx_u280_gen3x16_xdma_base_1`,
XRT 2.16.204.

## The table

`numbers.csv`, one row a number, written by `derive.py` from the files in this directory and
`evidence/records.jsonl` (`python evidence/derive.py --check` rewrites it and fails if a
recomputed value leaves the value the notes published). Columns:

| column | meaning |
|---|---|
| `group` | cycles (this bitstream), previous (the counter bitstream before it), rate, ratio, clock, exact (bit-exact calls), util (utilisation by group), unsourced |
| `value` | recomputed from the sources here |
| `published` | the value as written in the project's notes and slides, when it was |
| `status` | `sourced` (read from a record or a report), `derived` (arithmetic on sourced values, stated in `derivation`), `unsourced` (in the notes, no committed source: kept as a row, value empty, not carried) |
| `source_files`, `record_ids` | the files and record ids the value comes from |
| `producer` | the script or tool that produced the source |
| `bitstream_sha256`, `source_commit` | the bitstream and this study's commit the run was made from |

2026-12-02: 113 rows, 29 sourced, 77 derived, 7 unsourced. Every sourced or derived row that
has a published value agrees with it within the rounding of the notes, with three remarks
(in the rows' `note`): the measured clock is 294.96 MHz (the notes truncate it to 294.9); the
xclbin's own clock table says 299 MHz (the 299.8 MHz in the notes is v++'s log line); the
agent-written share is 78.6 % on this bitstream (78.7 % was the first bitstream's).

## How the per-token numbers are made

From two card runs of the same call with probes off, 8 steps and 1 step (dense 64k: 7 and 1,
its last position being the dense tail limit): ms a token = (T8 − T1) / 7 from the host's kernel
time (`run.log`), cycles a token the same on the kernel's free-running cycle counter (status
word 111, phases in words 112-117, kernel contract 3.9), the clock their ratio. These timing
runs have run records of their own (`run_record.jsonl`, not imported into
`evidence/records.jsonl`: they compare nothing); the call itself was compared bit for bit in a
separate probe-2 run, whose record is in `evidence/records.jsonl`.

## Files

| Path | What |
|---|---|
| `card_n2/<call>/` | the compared probe-2 runs: `run.log`, `read.log` (the comparison, field by field), `job.toml`, `call.json` |
| `card_n2/<call>_p0`, `_n1` | the probe-off 8-step and 1-step runs: `run.log`, `job.toml`, `run_record.jsonl`, `stat_words.txt` (the status block, dumped from the run's 20 MB `sbb` read-back by `dump_stat.py`) |
| `card_n2/clock_split.as_run.json` | the per-token figures as computed on the day (`derive.py` checks it reproduces them) |
| `card_n2/xclbin_info.txt`, `xbutil_platform.txt` | `asp xclbin info` and `xbutil examine -r platform` on the day |
| `card_short/` | the same for the short-context runs (200, 512, 1,024 tokens) and the two 1,024-step generations |
| `card_clk/` | the previous (counter) bitstream's probe-off runs of the six main calls (sha256 `bf3a1d17...`) |
| `link/` | the link's clock lines, timing summary rows, routed utilisation rows, floorplan summary and stage log, verbatim extracts |
| `records.jsonl` | the 22 card records of this bitstream (ids, digests and comparisons as recorded; the machine's paths replaced by placeholders) |
| `relink/` | the repeat link from clean clones (`compare.md`: the link against the original's digests, clock, slack and utilisation) and its card evidence set (`compare_cycles.tsv`, `compare_bytes.tsv`, the session log `rep.log`) |
| `OWED.md` | what is still owed before a claim about this bitstream is complete, item by item |
| `BROKEN_RECORDS_dk-mem.md` | three negative-control records of the memory unit that are broken runs counted as caught |
| `scripts/` | the drivers that ran the card sessions, as run (the machine's paths replaced by placeholders such as `<data>/`) |
| `job_digests.tsv` | each job file's sha256 as run (the digest its run record names) beside its sha256 here: the files here have the machine's paths replaced, so only the second matches them |
| `dump_stat.py`, `derive.py`, `numbers.csv` | the status-block dump, the derivation, the table |

The K/V and `sbb` read-backs (tens of MB a call) are not committed; they are kept with the
project's preserved card outputs.

## What "bit-exact" means here

Each compared call is checked against the reference run of a GPU mirror of the kernel's NumPy
emulator (`dk-export`, `model/card_l1b.py`) by `card/l1b_read.py`. Equal, bit for bit, in all 21
calls: every step's token, fed-back token, top-2 ids and values, and the appended K/V words
(`k_new`, `v_new`, `sv_new`); in the 19 probe-2 calls also the block inputs (`block_in`). Not
compared: the eleven quantiser-code and zero-point probes (the references hold none; each
probe-2 `read.log` says "the reference has no such probe"). Of the status block only the magic
word, the status, `steps_done` and the echoed `eos`, `mode`, `probe`, `n_steps`, `pos0` are
checked; the timing words are printed, not compared. The mirror itself was tied to the
NumPy emulator on two calls, on earlier bitstreams (sparse 4k from the card's own buffers, and
the sparse 16k reference); the rounding rule at exact halves was exercised at four of the
quantisers, not at `down_in`, `head_in`, `k`, `o_in`, `v`. Accuracy (task scores) was not
measured on this bitstream: the accuracy tables are GPU runs of the same integer model
(`dk-export`, `lc/tables_lck1_hadq.md`).
