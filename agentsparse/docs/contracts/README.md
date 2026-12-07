# Contracts

The interfaces every part of the framework is built against. A component conforms to these
or files a change request; it never redefines one locally.

| Contract | File | Version | Governs |
|---|---|---|---|
| Evidence and results | `results.md` | 1.9 | what a number is, how it is recorded, how it is compared |
| Study layout and CLI | `study.md` | 1.12 | what a study repo contains and what it calls from the package |
| Understandable hardware | `hardware-style.md` | 1.4 | rules for SystemVerilog and HLS C++ sources, and the golden-model mirror |
| Harness interfaces | `harness.md` | 1.4 | how a unit plugs into a landing-spot harness |
| Algorithm bridge | `bridge.md` | 1.1 | captured tensors, the shared specification, agreement checks |
| Study brief | `brief.md` | 1.5 | how a study is requested, how loose inputs are made precise, and the human gates |

## What a study is for

A study produces a feasibility answer for a hardware unit across four questions stored
under **five** record `link` values (`function`, `accuracy`, `cost`, `behaviour`,
`projection`), each resting on recorded evidence:

1. **Function & Accuracy** (`link: function` and `link: accuracy`) — the unit computes what
   the algorithm needs (bit-exact against a golden model the researcher can read), and the
   algorithm keeps acceptable task accuracy under the exact arithmetic the unit implements.
2. **Cost** (`link: cost`) — area, timing and power of the unit itself.
3. **Behaviour** (`link: behaviour`) — what changes when the unit sits in a harness on a
   real data path, reported against a baseline in the same harness.
4. **Projection** (`link: projection`) — what those measurements imply at the landing spot,
   through a stated model.

A fifth requirement spans all four: a person at "pipelined RISC-V" level can read and
explain the hardware source.

## Rules for changing a contract

- Contracts carry a version line at the top, starting from 1.0. Additive changes bump the
  minor number (1.1, 1.2, ...). A changed rule is rewritten in place, not appended as an
  amendment section; the history is in git.
- A rule marked "provisional" is in force as written until ratified or revised.
- A builder that needs a change writes it up (what, why, which components it touches) and
  reports it; it does not edit the contract or work around it.
- The project name must not appear in schemas, file formats or field names, so a later
  rename stays cheap. The CLI is `asp`; the study file is `study.toml`.
