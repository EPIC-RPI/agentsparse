# Worked examples

Two finished studies, kept as they were handed over (brief, contract, RTL, golden model,
records, verdict, dossier and design browser), and a frozen snapshot of a whole decode
kernel assembled from eight studies. Like the framework, they were written by AI
coding agents and directed and reviewed by people, and they are experimental: read them
for what a study's evidence trail looks like, not as tuned designs.

| Directory | Question | Evidence it reaches |
|---|---|---|
| [`topk-matvec/`](topk-matvec/README.md) | Exact top-K column selection for a sparse matrix-vector unit: can the selector's cost stay flat in K? | RTL simulation on captured layer inputs, routed FPGA (out of context), ASAP7 post-route, model perplexity, a memory-port projection |
| [`approx-mul/`](approx-mul/README.md) | Approximate 8x8 multipliers in a linear layer: what do they save, and what do they cost in accuracy? | exhaustive error, model perplexity, routed FPGA (out of context), ASAP7 post-route, gate-level power |
| [`decode-kernel/`](decode-kernel/README.md) | A whole Llama-3.2-1B decode kernel for one Alveo U280, HBM only: does a design joined from several studies' RTL and HLS units run on the card as its emulator says? | card runs equal to their references bit for bit on the compared fields, at 16 to 65,535 positions, dense and sparse attention; measured clock, per-token time, utilisation by origin, one repeat link; design browsers of its two RTL units ([linear engine](decode-kernel/hw/lin4/design.html), [attention unit](decode-kernel/hw/attn/design.html)); a limits page |

Start with each directory's `README.md`; for the two studies, then `verdict.md` (every number has a record id
behind it) and `design.html`.

Each example is a snapshot of a study that was developed as its own git repository, which
is how `asp new` makes studies; its history is not included here. Inside this repository
`asp next` therefore reports "not a git repo" and does not judge whether a record is
stale. Each README says how to re-run the study and what `asp` still reports. The records
were made with the framework as it was shortly before this release; no measured value is
expected to differ.

`decode-kernel/` is different: it is not one study but the files of eight, joined in one
TAPA task graph and checked by its own scripts, so `asp next` and `asp dossier` do not apply
to it, and no further work on it is planned. Its README says what runs with open tools,
with the vendor tools, with Meta's weights and on the card. It includes no model weights.

The two studies' captures under `captures/` (a few megabytes each) are activations and weight rows of
TinyLlama-1.1B on wikitext; each example's `NOTICE` and `data/ATTRIBUTION.md` name the
sources and their licences.
