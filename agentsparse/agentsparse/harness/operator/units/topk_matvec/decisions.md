# Decisions: op_topk_matvec

Dated entries; record ids refer to `results/records.jsonl`.

## 2026-11-20: timing fixes for the operator kernel

The kernel link placed the unit at routed WNS -0.224 ns (TNS -35.4 ns, 492 failing
endpoints). v++ scaled the clock to 281 MHz. All ten worst paths ran inside the threshold
scan: the 129:1 histogram read, the `above + count` add and the `>= k` compare drove the
bin and `above` registers' clock enables in one cycle (10 logic levels). Out of context
the same RTL had met 300 MHz by only +0.129 ns (record 523832). The fixes, in order:

1. **`tkm_threshold`, two stages.** The read pointer reads one bin per cycle, whatever has
   been decided. The count is registered. The decision compares two registers: the count
   and the elements still needed. Cost: one cycle per frame (front + 1).
2. **`tkm_loader`, `tkm_select`: no 32:1 lane multiplexer.** Both words shift down one
   element per step. The loader registers the magnitude before the histogram's 129
   compares. The pass counts its tie budget down, and it advances on the FIFO's registered
   room alone, so the keep decision drives no enable. Front + 1 more cycle (the registered
   `loaded`). Same change.
3. **`tkm_mac`, accumulator word registered before the add.** After fixes 1 and 2, all 40
   worst routed paths ran from the accumulator RAM's output through the 28-bit adder into
   its data input (+0.345 ns at 300 MHz, +0.096 ns at 350 MHz). The word is now
   registered once more (the block RAM's output register) and the products with it. The
   back takes one cycle more per frame. A word is read again no sooner than 4 beats after
   it, so a column must be at least 4 beats (N_OUT >= 128 at 256-bit beats). The small
   test shape moved from N_OUT = 64 to 128.

Result, routed out of context: +0.728 ns at 300 MHz (record 3b7fbd) and +0.470 ns at
350 MHz (bb8abd). Area went from 4,451 to 4,947 LUT and from 3,415 to 4,613 FF.
ASAP7 pre-layout, memories stubbed: +742.5 ps at 300 MHz, slack-implied fmax 386 MHz
(628064). The cycle formulas are now:
- front = N_IN + (129 - T) + 5;
- back = 64 K + L + i0 + 267.

## 2026-11-20: mutation survivors (`asp mutate`, N_IN 64, N_OUT 128, 20 mutants per module)

Each surviving mutant is either killed by a new testbench check or argued equivalent below.

- `tkm_threshold` read pointer saturating at 0 (`'0` -> `'1`), and the pointer's reset
  value. Both are killed now: the testbench checks that the pointer never leaves
  0..MAX_MAG. An out-of-range read of the histogram would be X.
- `tkm_threshold` `thr` / `take` reset values. Killed now: the header states 0 after reset
  and the testbench checks it. `!rst_n` stuck at 0 is killed by the new reset-mid-scan
  case.
- `tkm_threshold` `v_q` reset value. Equivalent in behaviour: after reset the state is
  IDLE, so `v_q` is recomputed (0) before any use. `found` acts only in SCAN.
- `tkm_select` `word_q + 1` -> `word_q - 1` (two places). Equivalent at this point only:
  N_IN = 64 gives a 1-bit word index, where +1 and -1 are the same. The N_IN = 96 and 128
  shapes of `tests/test_opunit_topk_matvec.py` and the full-size replay read 3 and more
  words and would fail. A mutation run at N_IN >= 128 would kill these two.
- `tkm_select` `word_q` reset value. Equivalent: `go` sets the word before it is used.
- `tkm_loader` `active_d = 0` at the end of a top-k frame -> 1. Equivalent: `active_q`
  matters only through `more`, which is 0 once all IN_WORDS words are taken. It is kept
  for the reader ("the frame is done").
- `tkm_mac` `l < LANES` -> `l <= LANES` in the product loop. Equivalent: the extra
  iteration writes beyond the packed array and is dropped.
- `tkm_mac` `v0_q` / `v1_q` reset values. Killed now: the testbench checks that nothing
  is in flight and no RAM write happens right after reset.
- `tkm_mac` `first_q` reset value. Equivalent: `go` sets it before the frame's first beat.

Scores of the reruns with the strengthened testbenches (same seed, same 20 mutants):

| Module | Killed / (killed + survived) | Record |
|---|---|---|
| tkm_threshold | 18 / 19 | 14d0e7 (first run 13 / 19, 21509b, retracted) |
| tkm_select | 16 / 19 | b9f2dd |
| tkm_loader | 18 / 19 | 2671b3 |
| tkm_mac | 17 / 19 | a5602d (first run 15 / 19, cdcdd2, retracted) |

Every survivor left is argued equivalent above.

`asp mutate` at an overridden point still includes only build/<point>/gen, so it misses
the committed `mp_params.svh`; `asp regress` had that fixed. These runs went through a
scratch shim that appends `hw/rtl/gen` to the include path (`run_cocotb` wrapped, nothing
in the package changed).

## 2026-11-23: records re-run after the library histogram and scan

`tkm_front` instantiates the library's `asp_histogram` and `asp_kth_scan` since 2026-11-23
(and `asp_width` was rewritten the same day), so every record that compiled the front or the
top was stale. The unit is not a git repository root, so `asp next` here reports no stale
record at all; the list was taken by hand (every active record but the timing history,
0625fb and 523832, which describe earlier RTL on purpose). Re-run on a work branch, in
one process per run so each record carries `source.package_sources`:

- Full-size replays (`tb/op_topk_matvec/test_capture.py` through `record.py`'s writer, the
  same `full_layer.py` vectors, rebuilt and equal to the old ones byte for byte): all 12
  records reproduce every metric exactly (cycles, requests, bytes, cycles per frame), e.g.
  K = 704 ideal 187,077 cycles (2b469c, was 139a94), dense card-port stand-in 721,792
  (16a2be, was fc80fd). The old twelve had been recorded on a modified tree.
- `asp regress --set N_IN=64 --set N_OUT=128 --through sim_rtl`: the eight module benches
  and the top pass; golden 79 of 79 in the `tmi` env (2b7fe6; in `asparse-hw` two
  injector/torch tests skip, 128b17).
- Out-of-context place and route (`vivado.ooc`, as `viv_f300` / `viv_f350`): 300 MHz
  4,972 LUT, 4,614 FF, WNS +0.657 ns, 0.467 W (b301d4, 969067; was 4,947 / 4,613 /
  +0.728 / 0.462); 350 MHz 4,991 LUT, 4,622 FF, WNS **+0.214 ns** (ac6963; was 4,970 /
  4,620 / +0.470). The library's histogram adds the 0.5 % of LUT measured at that swap in
  synthesis; the 350 MHz margin fell by 0.26 ns. Both clocks still close.
- ASAP7 pre-layout (`asp asic --memory stub`, TT): 5,803.7 um2, WNS +1,789 ps (6fec13)
  against 10,400.8 um2, +742.5 ps (628064). Most of that is not the swap: 628064 predates
  the package's TT liberty correction (its worst path was built of `CKINVDC`
  cells, which the uncorrected file gave zero area), and the new run's worst path is the
  same `u_issue.next_q` chain. Not comparable as a before/after of the swap.
- Mutation (`asp mutate --module M --max 20 --seed 1 -j 4`, the same 20 mutants each):
  `tkm_select` 16 killed, 1 survived, 2 equivalent (1cc2ae; was 16 / 3 survived, b9f2dd):
  the two `word_q + 1 -> - 1` survivors argued equivalent above are now proven equivalent
  by the tool (yosys `equiv_induct` under `op_topk_matvec`). `tkm_loader` 18 / 1 (5183b4,
  unchanged). `tkm_mac` 17 killed, 1 survived, 1 equivalent (97afc7; was 17 / 2): the
  `l < LANES -> <=` mutant argued above is now proven equivalent. `tkm_threshold`'s run
  (14d0e7) has no successor: the module is gone (the library's mutation runs cover
  `asp_kth_scan`).
- Retracted, 32 records: 29 superseded, each reason naming its re-run; 3 of deleted
  modules (14d0e7, and the `tkm_histogram` / `tkm_threshold` bench records 2e218b, 5c6492).
