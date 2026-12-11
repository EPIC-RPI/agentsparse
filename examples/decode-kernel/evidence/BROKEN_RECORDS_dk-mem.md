# Records known to be broken (not retracted yet)

Written 2026-12-02 on branch `release-1b` (from the commit linked into the bitstream on the
card, tag `linked-1b-n2` = `808d739`). Nothing in `records.jsonl` is changed here.

| Record | What it claims | What it is |
|---|---|---|
| `20261129T111748-77b196` | a planted-fault (negative-control) run, counted as caught | a broken run: the bench stopped before any comparison (`cannot open .../build/3-3/vectors/cases.txt`), `ok: false`, note "portable g++ build, no vendor headers" |
| `20261129T111829-c90959` | the same, second planted fault | the same failure |
| `20261129T111910-c2632e` | the same, third planted fault | the same failure |

- Found by the later branch `n3-mem` (the study's design log, 2026-11-30: "F10 broken runs ...
  although asp printed CAUGHT: they should be retracted").
- So the study's design log's n1 entry, "planted faults 2, 3, 7 each fail", rests on these three runs
  and is **not shown**: the plants of F4 and F5 have no valid negative control at this commit.
  The other checks of that entry (golden tests, g++ and Vitis C simulation bit-exact on 29
  cases, the hand-made control that fails `kvmem_wbad`, the stall harness, co-simulation) are
  not affected.
- What it takes: the framework fix that stops a bench failing before its first comparison from
  counting as a catch (in progress elsewhere on 2026-12-02), then `asp results retract` of the
  three records and the three plants re-run at `808d739`, with the study's design log line
  corrected to what the re-runs show.
