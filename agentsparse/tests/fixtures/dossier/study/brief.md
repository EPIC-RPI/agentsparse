# fixture-gather

## Unit
A block gather on the read path: for a list of block indices, fetch BLOCK beats per index
and forward them in index order. Synthetic study for the dossier tests; every number in its
records is made up.

## Landing spot
A data-movement engine in front of a compute array, reading from eight HBM channels.

## Workload
Synthetic index lists; perplexity on a small model for the accuracy link.

## Baseline
The memory-path pass-through unit on the same job.

## Questions
1. Is the gather unit bit-exact against its golden model at BLOCK = 1 and 4?
2. What are its area and timing in ASAP7?
3. Port efficiency against the pass-through baseline as a function of BLOCK.
4. What speedup does that imply at the landing spot?
5. Perplexity under the integer arithmetic the unit implements.
6. Power after place and route.
7. How many testbench mutants are killed?

## Limits
Card runs allowed. Open.
