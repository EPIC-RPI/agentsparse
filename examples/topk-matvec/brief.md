# topk-matvec

## Unit
Per-row top-k activation sparsity on the input of an MLP layer's second linear
(`down_proj`): of the N_IN activations entering the layer, only the K largest in magnitude
are kept, so the matrix-vector product reads K of the N_IN weight columns. The unit selects
the K columns and computes the product for N_OUT outputs with int8 activations and
weights. How the selection is done is open to design.

## Landing spot
A compute block next to weight memory: the saving is the weight columns never read. Treat
weight memory as a synchronous column RAM for now; whether it should sit on the memory-path
harness instead is a question to answer, not an assumption.

## Workload
TinyLlama-1.1B (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`), `mlp.down_proj` in all 22 layers
(N_IN 5632, 2048 outputs), wikitext. Real activations and weights for the hardware come
from `tmi capture`.

## Baseline
The same unit with K = N_IN (dense: every column read).

## Questions
1. Accuracy against K, in float and in the int8 arithmetic the unit implements. An earlier
   float run found perplexity 14.81 baseline, 17.35 at K=1408, 26.03 at K=704 (8 documents).
2. The existing design selects by streaming insertion sort and costs about 57k LUT at
   K=704, N_IN=5632. Is there a selection architecture that makes K=704 to 1408 practical
   (a threshold or bucket select, for example), and what does it cost in LUT at 300 MHz and
   in ASAP7 area, as a function of K?
3. Cycles per input vector against the dense baseline, and the fraction of weight bytes
   read.
4. Projection: if weight fetch dominates the layer, what layer-level speedup does the
   measured column fraction imply, and what does the selector's latency take back?

## Limits
Stop at out-of-context place and route and ASAP7 post-route; no bitstream. The existing RTL
may be rewritten freely: the result must meet the style contract with no waivers.
