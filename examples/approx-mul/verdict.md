# Verdict: approx-mul

The author's direct answers to the brief's questions. Every number cites the record it
comes from; the dossier (`asp dossier`) derives its own answer from the records beside each.
Numbers without a record id are marked "measured during development" and were not re-run
for this repository.

## Answer: Q1

On uniform operands (all 65,536 pairs) the two sign forms have the same error magnitude
without correction: mean error distance 0.125 at K = 2 (768c51 sign-magnitude, 7eef64
Baugh-Wooley), 3.34 at K = 4 (435271, 6868e1) and 32.8 at K = 6 (a12963, 79ea35), and at
K = 8 176 for sign-magnitude (c69776) against 347 for Baugh-Wooley (161cb6). The difference is
the sign: the Baugh-Wooley error is all bias (-3.34 at K = 4, 6868e1), the sign-magnitude
error has zero mean (435271). The correction constant removes most of the Baugh-Wooley
bias (-0.37 at K = 4, 723036) but raises every form's error rate to 99 % (3059ed, 723036).

## Answer: Q2

On the FPGA no working variant is smaller than exact. Routed out of context at 300 MHz,
the registered cell is 64 LUT exact (4d7e58; the baseline is recorded once per candidate
point) against, for sign-magnitude, 103 LUT at K = 0 (153b63), 98 at K = 2 (14cc4e), 97
at K = 4 (819de7), 94 at K = 6 (9477a6) and 93 at K = 8 (e4b997); the 16 lanes with their reduction (datapath) are
1,223 LUT exact (154e1a) against 1,684 at K = 6 (f29980) and 1,556 at K = 8 (154f3a); the
whole 16-lane replay core is 1,410 LUT exact (016b66) against 2,144 LUT at K = 0
(503a24), 2,147 at K = 2 (132f7c), 2,164 at K = 4 (5ce7b5), 1,973 at K = 6 (e799bd) and
1,885 at K = 8 (b21e21). Every
routed point meets 300 MHz. No FPGA cost uses a DSP: Vivado builds the exact 8x8 product
from LUTs with its default synthesis options, and the approximate cells are bit-level
logic it cannot map to a DSP multiplier (`decisions.md`, "Why the FPGA cells use no DSP").

Out-of-context *synthesis* of the same cores misses 300 MHz with five sign-magnitude
cells, a negative result recorded `ok: false`: K = 0 (WNS -0.34 ns, 1c525c), K = 8
(-0.008 ns, 637509) and the corrected K = 4 (-0.349 ns, b581bb), K = 6 (-0.156 ns,
7fc953) and K = 8 (-0.518 ns, 407abc); exact synthesises with +0.777 ns (4f62c6). Placement and routing close
what synthesis estimates as missed; the answer uses the routed records.

In ASAP7 post-route at 300 MHz (TT) the registered cell is 48.1 um2 exact (391ccf; the
same layout at each K) against 49.8 um2 at K = 4 (0c18e4), 43.2 um2 at K = 6 (861339)
and 38.1 um2 at K = 8 (41cc52): K = 4 is 3.5 % larger than exact, K = 6 10 % and K = 8 21 % smaller. The datapath
is 891.7 um2 exact (b4defe) against 781.4 um2 at K = 6 (99c78c, -12.4 %) and 738.5 um2 at
K = 8 (a2e079 against 2a1b19, -17.2 %); K = 6 was placed at 30 % core utilization after a
routing failure at 40 %, exact and K = 8 at 40 % (the records' notes). Hold and setup close
at every routed point.

In the whole 16-lane core with its RAMs as flip-flops (about 84 % of each core's area) the
difference disappears: routed in ASAP7 during development, every K lay within 1.4 % of
exact with no trend in K, about the flow's measured run-to-run area spread of 1 %, so it
is not resolvable (measured during development, not re-run for this snapshot: about 50
minutes of OpenROAD per core). The pre-layout core areas of this repository read 9,587.7
um2 exact (45dc84) against 9,382.0 um2 at K = 6 (7ed83e) and 9,264.9 um2 at K = 8
(cdabf6); pre-layout overstates the sign-magnitude saving at the cell and datapath scopes
(`decisions.md`), so it does not answer the core-scope question either.

Power of the datapath, with the routed netlist simulated on 512 rows of the layer-10
capture (gate-level activity; `scripts/dp_power.py`): 1.153 mW exact (13feb6) against
0.947 mW at K = 6 (486e07), x0.82, and 0.946 mW at K = 8 (854703 against 326963), x0.82.
At default activity the same layouts read 2.39 and 1.58 mW (116fc4, b589f5, x0.66);
default activity is an estimate, not a measurement. The power saving at K = 6 is about
18 %, more than the area saving (12.4 %).

## Answer: Q3

Only the sign-magnitude form is usable, and its loss grows steeply from K = 4 on: on all 22
`down_proj` layers the perplexity is 14.8534 at K = 2 (716752), 14.8694 at K = 4 (69c9bf),
14.9933 at K = 6 (403382) and 15.2609 at K = 8 (76f07a) against 14.8312 exact (abf1a4), i.e. +0.15 %,
+0.26 %, +1.09 %, +2.90 %. The knee is between K = 4 and K = 6, where the loss quadruples;
layer 10 alone ranks the same way (14.8370 at K = 2, 40317a; 14.8377 at K = 4, 23abc7;
14.8454 at K = 6, 35befb; 14.8698 at K = 8, b87cbb). The Baugh-Wooley form costs +3.5 % already at K = 2 on all layers
(88bc2d) and is catastrophic on one layer from K = 6 (4.3e6, 4a17db), as is the library's
`mul_trunc6` (1.3e7, bacedd).

## Answer: Q4

No K is worth using in this landing spot. On the FPGA every working variant is larger than
exact at every scope (e799bd against dc89d6 in the core, f29980 against 154e1a in the
datapath); in the replay core with its memories the ASAP7 saving is below the
route-to-route spread (measured during development). The one place a saving shows is an
ASAP7 multiplier array without its memories: sign-magnitude K = 6 saves 12.4 % of the
datapath area (99c78c against b4defe) for +1.09 % perplexity (403382); K = 4, at +0.26 %
(69c9bf), saves nothing (its cell is 3.5 % larger than exact, 0c18e4 against 391ccf). It
would become worth it only for an ASIC whose area or power is dominated by the multiply
array and which accepts about 1 % perplexity: at gate-level activity on real data the
K = 6 datapath draws 0.82x the exact one's dynamic power (486e07 against 13feb6), a saving
of about 18 % next to 12.4 % in area: a modest reason beyond area. That design was not
costed here.
