# Licences

This snapshot is Apache-2.0 (`LICENSE`), `Copyright 2026 The AgentSparse Authors`; the
`NOTICE` file carries the notices below in short. Each third-party licence was read at the
source named in the table on 2026-12-10, at the version the snapshot used where the
project publishes one.

## What is included, and under which licence

| Material | In this snapshot | Licence | Read at |
|---|---|---|---|
| The snapshot's own code, documents and evidence | everything not listed below | Apache-2.0 | `LICENSE` |
| ExecuTorch `examples/models/llama` and the normalised Walsh-Hadamard transform of `extension/llm/custom_ops/spinquant`, tag `v0.5.0` | transcribed into PyTorch in `model/export/meta_ref.py`, the reference of Meta's own arithmetic used for one accuracy check | BSD 3-Clause; copyright lines of Meta Platforms, Arm, Qualcomm Innovation Center, Apple and MediaTek; kept in the file's header and in `NOTICE` | `https://github.com/pytorch/executorch/blob/v0.5.0/LICENSE` |
| torchao `v0.7.0` (`per_token_dynamic_quant`, `linear_forward_8da4w`) | the composition of PyTorch's quantisation ops in `model/export/meta_ref.py` follows them; no file copied | BSD 3-Clause, Copyright 2023 Meta | `https://github.com/pytorch/ao/blob/v0.7.0/LICENSE` |
| PyTorch `torch.ops.quantized_decomposed` | called at run time, not copied | BSD 3-Clause (PyTorch's) | not re-read; nothing is copied |
| Prompt templates of RULER's needle-in-a-haystack task and of LongBench's question-answering tasks | quoted as strings in `model/export/lc/items.py` (the needle, its question and answer stem; the QA instruction around the passages) to build the long-context task items | RULER: Apache-2.0; LongBench: MIT | the projects' repositories (`NVIDIA/RULER`, `THUDM/LongBench`); not re-read for this snapshot |

`model/export/meta_ref.py` transcribes `llama_transformer.py`, `rope.py` and
`source_transformation/spin_quant.py`. Those files' own headers say "Copyright (c) Meta
Platforms, Inc. and affiliates. All rights reserved." and point at the repository's BSD
licence; `llama_transformer.py` and `rope.py` add "Llama 2 is licensed under the LLAMA 2
Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved.", which names
the Llama 2 model. The code is used under the repository's BSD licence.

## What is used but not included

| Material | How it is used | Licence | Read at |
|---|---|---|---|
| Meta Llama 3.2 1B, `meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8` | read at run time by the export scripts from a checkpoint the user downloads; no weights, tokenizer or other Llama Materials are in this snapshot or in the bitstream (the weights are uploaded to the card's memory at run time) | Llama 3.2 Community License Agreement (release date 2024-09-25) and its Acceptable Use Policy | `https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE` |
| SpinQuant | cited for one fact: the order in which Meta's export stores the rotary rows of q and k (a check script compares the published rows with the float checkpoint's under that order) | CC BY-NC 4.0 | `https://github.com/facebookresearch/SpinQuant/blob/main/LICENSE` |
| TAPA 0.1.20250815 | compiles the task graph; the program includes TAPA's headers; the bitstream holds logic generated from TAPA's templates (13.9 % of the kernel's LUT, `provenance/link_1b_n2/README.md`, class D) | MIT, Copyright (c) 2024 RapidStream Design Automation, Inc. and contributors, Copyright (c) 2020 Blaok | `https://github.com/rapidstream-org/rapidstream-tapa/blob/9a572fc40c74b533aaf29a728a1697cc2248de28/LICENSE` (the commit "bump version to 0.1.20250815"; identical to the `main` branch's file) |
| AutoBridge 0.0.20220512.dev1 | the floorplanner behind `asp floorplan solve`; its output is the committed floorplan | MIT, Copyright (c) 2021 Licheng Guo | the installed package's `LICENSE`; GitHub reports MIT for `Licheng-Guo/AutoBridge` |
| CBC, through python-mip 1.15.0 | the solver AutoBridge calls | Eclipse Public License 2.0 | `https://github.com/coin-or/Cbc/blob/master/LICENSE`; python-mip's package metadata |
| PULP `common_cells` v1.40.0 (`stream_fork`, `spill_register`) | instantiated by the linear engine (`stream_fork`: `l4_lin`, `l4_tfork`) and the attention unit (`spill_register`: `op_spa`, `spa_cent`, `spa_dot`, `spa_planes`, `spa_route`) from the copy the AgentSparse framework ships with its licence; 0.7 % of the kernel's LUT in the bitstream (`provenance/link_1b_n2/README.md`, class E) | Solderpad Hardware License 0.51 | `https://github.com/pulp-platform/common_cells/blob/v1.40.0/LICENSE` |
| AMD Vitis and Vivado 2023.2, platform `xilinx_u280_gen3x16_xdma_1_202211_1` | build the bitstream; the released bitstream contains the platform's logic | AMD's terms | not read; nothing of the tools is in this snapshot |

## Meta's terms, as they apply here

The Llama 3.2 Community License asks, of anyone who distributes Llama Materials or a
derivative of them, or a product or service that contains them:

- a copy of the Agreement with the materials (section 1.b.i);
- "Built with Llama" displayed prominently on a related website, user interface, blog
  post, about page or product documentation (section 1.b.i);
- "Llama" at the beginning of the name of any AI model created or improved with Llama
  Materials or their outputs and then distributed (section 1.b.i; no such model is made
  here);
- the notice "Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright ©
  Meta Platforms, Inc. All Rights Reserved." in a "Notice" text file shipped with the
  copies (section 1.b.iii);
- use in line with the Acceptable Use Policy (section 1.b.iv).

This snapshot distributes no Llama Materials: no weights, no tokenizer, no packed card
images. What it ships that came from running the model is small: run records and
read-back comparisons of card calls (tokens, status words, cycle counts), per-layer
calibration exponents in the records' call parameters, and task scores from GPU runs.
Whether those count as derivative works is not settled here; `NOTICE` carries "Built with
Llama" and the notice line anyway. Whoever downloads the checkpoint to run the export
accepts Meta's licence on Hugging Face themselves.

## Datasets

The accuracy runs and the calibration used WikiText-2, LongBench (HotpotQA, 2WikiMQA) and
PG-19 text, read at run time from local copies of their Hugging Face releases. No dataset text is
included;
the snapshot carries only scores and the scripts that load the data.
