# Verdict: topk-matvec

The author's direct answers to the brief's questions. Every number cites the record it
comes from; the dossier (`asp dossier`) derives its own answer from the records beside each.
Numbers without a record id are marked "measured during development" and were not re-run
for this repository.

## Answer: Q1

Accuracy is set by the sparsity, not by the int8 arithmetic. Scored with float32
log-likelihoods, word perplexity is 14.7902 dense (6f44b8), 17.3179 at K = 1408 (ea30d1),
19.5539 at K = 1056 (fecd6b) and 26.0691 at K = 704 (f246d2) in float; in the int8 design
14.8312 dense (54b4a7), 17.3477 at K = 1408 (3cb8a2), 19.6898 at K = 1056 (32b7aa) and
26.2836 at K = 704 (ba15ae). int8 adds +0.03 to +0.21 on top of the sparsity, which costs
+2.5 (K = 1408) to +11.3 (K = 704). The brief's earlier figures (14.81 / 17.35 / 26.03)
were scored in bf16; none moved by more than 0.05 when re-scored.

## Answer: Q2

Yes, at a cost flat in K: a magnitude histogram with a threshold scan selects exactly the
policy's set, costed here on a 16-output slice of the 2,048-output layer without the
5,632 B activation buffer it reads twice. The set is the policy's with `tie="low_index"`.
The unit's cost covers N_OUT = 16 MAC lanes (contract assumption 3): the layer has 2,048
outputs, so these numbers are for 1/128 of it, and how the selector would be shared by
128 slices was not built or costed. The activation buffer (N_IN = 5,632 bytes, a
synchronous RAM outside the unit, contract assumption 2) is not in any cost below.

Routed out of context at 300 MHz (N_IN = 5632, N_OUT = 16) the unit takes 2,249 LUT at
K = 704 (152d77), 2,264 LUT at K = 1056 (6f01d1) and 2,263 LUT at K = 1408 (2ccf0a),
against 1,511 LUT for the dense baseline (ceb8ef), with positive slack everywhere. No DSP
and no BRAM is used on either side. The insertion list it replaces needed 42,957 LUT at
K = 704 and 83,300 LUT at K = 1408 in synthesis (measured during development; that design
is not in this repository).

In ASAP7 post-route at 300 MHz the unit is 3,003.5 um2 at TT (dfe953) and 3,020.2 um2 at
SS (162f5e) at K = 704, against 1,241.3 um2 (b28a4f) and 1,244.5 um2 (944481) for the dense
baseline at the same corners: x2.42 TT, x2.43 SS. Setup and hold close at both corners
(hold +62.8 ps TT, +77.3 ps SS), DRC 0; slack-implied fmax 565 / 447 MHz against
853 / 682 MHz dense. The worst paths are the selector's threshold scan (`rd_bin` ->
`above_q`, reg2reg) and the 32-bit `cols_read` counter's carry chain (in2reg). At
K = 1408 the routed TT area is 3,020.2 um2 (f8cd1c) against the dense 1,241.3 um2 recorded
at that point (bd6f78, the same dense layout): x2.43, the cost is flat in K in ASAP7 too.
Pre-layout (`synth_asic`) reads 2,819.3 against 1,147.0 um2 at TT (0435d6, b2e2a4) and
2,952.4 against 1,201.2 um2 at SS (12161c, bb39b7), x2.46 at both corners; the pre-layout
area is 0.94x the routed one at TT and 0.98x at SS.

Power, which the brief does not ask for (dossier column "Dyn. power"): post-route dynamic
power at gate-level activity on the study's testbench is 2.82 mW (91d453) against 1.57 mW
(e95bb1) at TT, x1.80, and 2.24 mW (3b3e27) against 1.24 mW (fd4a2e) at SS, x1.81. The
candidate is busy about twice as long per vector (11,338.67 cycles, b781d4, against
5,637, 0efb95; x2.01), so its dynamic energy per vector is about 3.6 times the dense
unit's: 106.5 against 29.5 nJ at TT (x3.61; x3.64 at SS), taking each run's mean power as
the power of every vector (derived from these records, not a record itself). Over the
whole testbench run that both power records average (175,983.5 against 90,220.5 cycles,
x1.95: the same tests and vectors, including four jobs cut short by a reset, two of them
at a fixed cycle count), the ratio is x3.50 at TT and x3.53 at SS. Both figures are for
the 16-output slice and leave out the activation buffer's two reads per vector.

## Answer: Q3

About 2x slower than dense per vector, because the unit reads the 5,632 B activation
buffer twice (selection pass, then filter pass) and column reads were never the
bottleneck in the brief's harness. In that harness (a column RAM that delivers one column
per cycle) it takes 11,389 cycles per vector at K = 704 (b781d4), 11,391 at K = 1056
(c01482) and 11,392 at K = 1408 (212fd6), against 5,636 for the dense unit (0efb95). On the
real layer-10 capture it takes 2.0222 cycles per activation at K = 704 (f8f7b6), 2.0227
at K = 1056 (bbef32) and 2.0230 at K = 1408 (db3b3a), every one of the 50 captured vectors
bit-exact and in agreement with the policy. Across the 16-output slice it reads 12.5 %,
18.75 % and 25 % of the weight bytes: 11,264 B (b781d4), 16,896 B (c01482) and 22,528 B
(212fd6) against 90,112 B (0efb95) per vector. The activation reads are not in
`bytes_read`: 11,264 B per vector for the candidate (two passes) against 5,632 B for the
dense unit.

## Answer: Q4

If weight fetch dominates, the column fraction gives the unit an 8x / 5.33x / 4x speedup at
K = 704 / 1056 / 1408, and the selector's non-overlapped first pass and scan take that back
to 7.12x at K = 704 (20fb53), 4.93x at K = 1056 (5608ff) and 3.77x at K = 1408 (a1b738):
11 %, 8 % and 6 % of the candidate's time. With `down_proj` holding 26.2 % of a decoder
layer's weight bytes that is a layer speedup of 1.29 at K = 704 (198c70), 1.26 at
K = 1056 (7a093c) and 1.24 at K = 1408 (ab682f), or 1.40 (de3445), 1.36 (efedc2) and 1.32
(05acf4) over the MLP block alone. These are projections on the calibrated HBM port
profile, not measurements; overlapping the next vector's histogram pass would recover the
preamble share (not built).
