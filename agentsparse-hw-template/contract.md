# Interface contract: <study name>

Written by the agent, approved by the researcher before any hardware (contract `brief.md`
in the agentsparse package). Status: **draft**.

## 1. Restatement
The unit in the agent's words, with a worked numeric example small enough to check by hand.

## 2. Interface
Every port group, width and handshake; the harness chosen and why; where the landing
spot's real interface differs from the harness's.

## 3. Data formats
Element types, packing, byte order, memory layout.

## 4. Parameters
Names (as in `model/config.py`), ranges to sweep, and which are shared with the policy.

## 5. Assumptions invented
Everything the brief left open that the agent decided, each marked *provisional* until
measured.

## 6. Correctness definition
What bit-exact means here, tie-breaking rules, the agreement check against the policy.

## 7. Module plan
The intended hierarchy, one line per module, each with its golden function and the
library module it uses, or why none fits (`asp lib find <words>`). The walkthrough
follows this map.

## 8. Evidence plan
For each question in the brief: the link, the tier it will be answered at, the baseline.
One `link at tier` pair per kind of evidence (`Q2: function at `model`; accuracy at
`eval``). Expected outcomes as quantities (bytes, requests, cycles), not rankings.

## 9. Boundary and state (optional)
Optional: what the costed unit holds and what stays outside it, the state the algorithm
implies, and an expectation against the baseline (contract `brief.md`, section 9). Delete
this section, or replace this text with lines such as:
- **Slice:** 16 of the layer's 2,048 output rows (N_OUT = 16).
- histogram: `N_BINS * CNT_W` bits in flip-flops
