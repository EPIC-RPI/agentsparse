# AgentSparse

AgentSparse is experimental tooling for taking a hardware co-design idea from an algorithm
to readable, tested RTL, with every number kept as a typed record beside a baseline. It is
driven by a coding agent and targets an AMD Alveo U280; the first steps need no vendor
licence.

The code in this repository was written by AI coding agents, directed and reviewed by
people (AI-generated, human-orchestrated). The release is experimental: interfaces will
change, and the known limits are listed in `agentsparse/docs/ROADMAP.md`.

| Directory | What it is |
|---|---|
| [`agentsparse/`](agentsparse/README.md) | The framework and its `asp` command. **Start here.** |
| [`agentsparse-hw-template/`](agentsparse-hw-template/README.md) | The study skeleton that `asp new` copies. |
| [`torch-model-injector/`](torch-model-injector/README.md) | Model surgery on PyTorch models for accuracy studies; optional, the only part that needs PyTorch. |
| [`examples/`](examples/README.md) | Two finished studies with their records, verdicts and dossiers, as worked examples. |

Each of the first three directories is its own Python package with its own install steps. Studies made with
`asp new` are separate repositories; create them outside this checkout.

Licence: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Vendored third-party code
keeps its own licence; see the notices inside each directory.
