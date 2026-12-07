# Two patterns earlier studies needed more than once

Read this when a module selects the top k of a vector, or sums or compares a wide value
into a decision. Each pattern names where it was built and what it cost, with the record
ids of those studies; your own numbers still come from your own records.

## Top-k by magnitude histogram, not by a sorted list

Pass 1 counts the elements per magnitude bin; a scan walks the bins from the top until
the count reaches k, giving the threshold T and the tie budget `take = k - count(> T)`;
pass 2 keeps every element above T and the first `take` equal to T (ties: lower index).
Cost is flat in k; the price is a second pass over the input and up to one cycle per bin.
- Study topk-matvec (`mag_histogram`, `threshold_scan`, `topk_select`; int8, 129 bins):
  2,249 / 2,264 / 2,263 LUT routed at K = 704 / 1056 / 1408 (9f492d, f29665, bf7f74)
  against 1,511 dense (ec3623); the insertion list it replaced took 42,957 LUT at K = 704
  (b42127) and 83,300 at K = 1408 (a602ef) in synthesis. About 2x the dense time: at
  K = 704 `cycles_per_vector` 11,338.67 against 5,637, `latency_cycles` 11,389 against
  5,636 (6edcee, 24771f); the input is read twice.
- The package's operator reference unit (`harness/operator/units/topk_matvec`,
  `tkm_histogram`, `tkm_threshold`, `tkm_select`) uses the same method at full size.
- Wide scores (an attention study, 22-bit keys): a radix form, `RADIX_W` bits of the
  k-th key resolved per pass with a 16-bin histogram (`as_digit`, `as_hist`,
  `as_thresh`, `as_select`).

## The scan's trap: one cycle may read, add or compare, not all three

All three scans above first read a bin, added it to a running count and compared the sum
with k in one cycle, driving the scan's enables. In the operator unit that path met 300
MHz out of context by +0.129 ns (523832) and came back at -0.224 ns inside the card kernel
(the clock fell to 281 MHz; `harness/operator/README.md`). `tkm_threshold` now reads one
bin per cycle whatever was decided, registers the count, and compares two registers: one
cycle more per frame. With two further cuts of the same kind (`decisions.md` of that unit)
it routed out of context at +0.728 ns (3b7fbd, recorded on a modified tree; +0.657 ns, b301d4, once
the library's histogram and scan replaced the unit's own); the three
cuts together cost about 500 LUT and 1,200 FF, not measured one by one.
The same trap in a sum: an attention study's `as_dot` summed 8 registered products in one stage,
16 logic levels, routed -0.129 ns (8e620f); three adder stages (sums of 4) gave +0.287 ns
at 10 levels (39805a), one cycle more latency. Its selector at N_BLK_MAX = 2048 (score RAM
output, compare, write enable in one cycle) misses by 0.221 ns in synthesis (e4f959).
- A positive out-of-context slack below 0.35 ns is not a pass for a card kernel: `asp
  synth` warns (`TIMING MET (WARNING ...)`). Cut the path before you record it as done.
- Each cut adds a cycle: put it in the golden timing function and the `Latency:` header.
