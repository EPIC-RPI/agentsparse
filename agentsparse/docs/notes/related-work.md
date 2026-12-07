# Related work

This page places the work described in these notes among published work. Each entry is
described neutrally from its own paper, repository or post; we report none of their
numbers against ours. The literature searches behind it ran in November 2026 and cover
English-language papers, preprints, repositories and posts that a web search found; later
work, talks and vendor-internal demonstrations are not covered.

## Dataflow HLS and multi-die floorplanning

- **TAPA.** L. Guo, Y. Chi, J. Lau, L. Song, X. Tian, M. Khatti, W. Qiao, J. Wang,
  E. Ustun, Z. Fang, Z. Zhang, J. Cong. *TAPA: A Scalable Task-Parallel Dataflow
  Programming Framework for Modern FPGAs with Co-Optimization of HLS and Physical Design.*
  ACM TRETS, 2023. A task-parallel HLS flow with HBM channel binding. The decode kernel is a
  TAPA task graph, and the framework's export, stall harness and floorplanner target it.
- **AutoBridge.** L. Guo, Y. Chi, J. Wang, J. Lau, W. Qiao, E. Ustun, Z. Zhang, J. Cong.
  *AutoBridge: Coupling Coarse-Grained Floorplanning and Pipelining for High-Frequency HLS
  Design on Multi-Die FPGAs.* FPGA 2021. Assigns dataflow tasks to dies with an ILP and
  pipelines the crossings. `asp floorplan` wraps it with the open CBC solver
  ([floorplanning](floorplanning.md)); the rewrite rules and the U280 calibration are ours.

## HBM on the U280

- **Shuhai.** Z. Wang, H. Huang, J. Zhang, G. Alonso. *Shuhai: Benchmarking High Bandwidth
  Memory on FPGAs.* FCCM 2020. Per-channel bandwidth, latency and the lateral switch's cost,
  measured with RTL masters.
- Y. Choi, Y. Chi, J. Wang, L. Guo, J. Cong. *When HLS Meets FPGA HBM: Benchmarking and
  Bandwidth Optimization.* arXiv:2010.06075, 2020. Rates of HLS masters by port width and
  clock across many channels; its 256-bit per-channel figure agrees with ours
  ([U280 memory](u280-hbm.md)).
- Y. Choi, Y. Chi, W. Qiao, N. Samardzic, J. Cong. *HBM Connect: High-Performance HLS
  Interconnect for FPGA HBM.* FPGA 2021. Many-to-many access through the built-in crossbar
  and its limits.
- AMD, *AXI High Bandwidth Memory Controller* product guide (PG276). The port structure,
  burst limits and lateral switch behaviour our designs avoid.

## LLM inference on HBM FPGA cards

Hand-designed accelerators that run LLM inference on the U280 or similar cards. All keep
weights and the K/V cache in HBM, one master per channel, as our kernel does.

- **DFX.** S. Hong et al. *DFX: A Low-latency Multi-FPGA Appliance for Accelerating
  Transformer-based Text Generation.* MICRO 2022.
- **FlightLLM.** S. Zeng et al. *FlightLLM: Efficient Large Language Model Inference with a
  Complete Mapping Flow on FPGAs.* FPGA 2024.
- H. Chen et al. *Understanding the Potential of FPGA-Based Spatial Acceleration for Large
  Language Model Inference.* ACM TRETS, 2024. An HLS dataflow design on the U280 with an
  analytical model of spatial LLM accelerators.
- **AccLLM.** Y. Liang, H. Shi, H. Shao, Z. Wang. *AccLLM: Accelerating Long-Context LLM
  Inference via Algorithm-Hardware Co-Design.* arXiv:2505.03745, 2025. Pruning, Λ-shaped
  attention and low-bit weight and K/V quantisation, co-designed with a U280 accelerator.
- **FlexLLM.** J. Zhang, Z. He, N. Fraser, M. Blott, Y. Sun, J. Cong. *FlexLLM: Composable
  HLS Library for Flexible Hybrid LLM Accelerator Design.* arXiv:2601.15710, 2026. An HLS
  library for LLM accelerators, built with TAPA, with a Llama-3.2-1B system on the U280 that
  uses different strategies for prefill and decode. It is the closest prior work to our
  decode kernel in model, card and toolchain.
- **Chimera.** Z. Chen, Y. Zhang, Y.-A. Chou, Y. Qiao, S. Huang. *Chimera: A Configurable LLM
  Decode Accelerator Architecture with Compute-Memory-Floorplan Co-Design for HBM-Equipped
  Multi-Die FPGAs.* arXiv:2611.21677, 2026. A decode accelerator on the U280 that co-designs
  compute, memory access and floorplan.

Our kernel follows this line of work in outline (streamed weights from HBM, a K/V cache in
HBM) and is not presented as faster than any of them. The designs differ in number formats,
in whether prefill is included, and in the context ranges they support.

## Quantisation and long-context attention

- **SpinQuant.** Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi,
  V. Chandra, Y. Tian, T. Blankevoort. *SpinQuant: LLM Quantization with Learned Rotations.*
  ICLR 2025. The kernel runs Meta's published SpinQuant export of Llama-3.2-1B; our
  fixed-point Hadamard replaces the floating-point rotation of that recipe in hardware.
- **KIVI.** Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, X. Hu.
  *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024. Keys
  quantised per channel and values per token; the attention unit's int8 K/V formats follow
  that split.
- **Quest.** J. Tang, Y. Zhao, K. Zhu, G. Xiao, B. Kasikci, S. Han. *Quest: Query-Aware
  Sparsity for Efficient Long-Context LLM Inference.* ICML 2024. Selects K/V pages per query
  from per-page summaries. The attention unit's page selection belongs to the same family;
  it scores page centroids rather than Quest's per-page bounds.
- **SparQ Attention.** L. Ribar, I. Chelombiev, L. Hudlass-Galley, C. Blake, C. Luschi,
  D. Orr. *SparQ Attention: Bandwidth-Efficient LLM Inference.* ICML 2024.
- **SpAtten.** H. Wang, Z. Zhang, S. Han. *SpAtten: Efficient Sparse Attention Architecture
  with Cascade Token and Head Pruning.* HPCA 2021. Sparse attention in dedicated hardware.
- **STARC.** Z. Fan, G. Gagnon, Z. Liu, L. Liu. *Sparse Attention Remapping with Clustering
  for Efficient LLM Decoding on PIM.* ASPLOS 2026 (arXiv:2505.05772). Groups K/V entries by
  similarity into memory-aligned clusters so that processing-in-memory hardware can run
  sparse attention.
- **BitWeaver.** G. Gagnon, S. Malla, Y. Kang, L. Liu. *BitWeaver: Read-Time Truncation in
  Memory.* ICS 2025. Lowers data precision at memory-read time, including for sparse K/V
  cache strategies.

An earlier attention study in this project drew on STARC (clustered pages) and BitWeaver
(precision chosen at read time). Sparse and quantised-key attention in hardware is not new;
the hand-designed accelerators above and others implement forms of it.

## Hardware written by LLM agents

- J. Blocklove, S. Garg, R. Karri, H. Pearce. *Chip-Chat: Challenges and Opportunities in
  Conversational Hardware Design.* MLCAD 2023. A small processor whose HDL was written by an
  LLM in conversation, taped out.
- The Verkor Team (R. Krishna, S. Krishna, D. Chin). *Design Conductor: An agent
  autonomously builds a 1.5 GHz Linux-capable RISC-V CPU.* arXiv:2603.08716, 2026. A CPU from
  a short requirements document to a layout, by an autonomous agent.
- The Verkor Team (R. Krishna, S. Krishna, D. Chin). *Design Conductor 2.0: An agent builds
  a TurboQuant inference accelerator in 80 hours.* arXiv:2605.05170, 2026. An agent-built
  decode-attention accelerator with a compressed K/V cache, evaluated in simulation.
- **openTPU** (GitHub repository `FeSens/openTPU`, 2026). An open LLM inference accelerator
  described as "developed by AI" (RTL, instruction set, simulator, compiler), run on
  Kintex-7 and Virtex UltraScale+ PCIe cards, where it reports the simulator's tokens bit
  for bit.
- A. Gupta. *Vibecoding an inference chip.* Blog post, November 2026. A coding agent built a
  decode accelerator for a ternary-weight model on an AWS F2 FPGA instance with HBM; outputs
  checked bit-exact against a pinned CPU reference.
- G. Wang, C. Li, M. Luo, J. Feng, M. Wang, Y. Zhang. *AIChipBench: Benchmarking LLM Agents
  for Automated AI Accelerator Design.* arXiv:2611.33093, 2026. Agents write hardware for
  quantised LLM decoders; when 69 accepted designs were regraded on new conditions, 45
  failed. A caution that applies to any agent-built design, ours included.
- N. Pinckney, C. Deng, C.-T. Ho, Y.-D. Tsai, M. Liu, W. Zhou, B. Khailany, H. Ren.
  *Comprehensive Verilog Design Problems: A Next-Generation Benchmark Dataset for Evaluating
  Large Language Models and Agents on RTL Design and Verification.* arXiv:2506.14074, 2025.
  Verification tasks scored lowest among its categories.

Agent-built LLM accelerators have therefore run on FPGA cards and matched a software
reference bit for bit before this work. As of our November 2026 search, we are not aware of
an agent-built design that runs a content-dependent sparse attention over a quantised key
cache on an FPGA card.

## Running agents on long engineering work

Two engineering posts describe practices close to the ones on the [methods](methods.md)
page: J. Young, *Effective harnesses for long-running agents* (Anthropic Engineering, 2025),
on progress files, feature lists that start failing and one feature per session; and
P. Rajasekaran, *Harness design for long-running application development* (Anthropic,
2026), on separating the evaluator from the builder, which is what our independent reviews
do.

## Limits

- Venues are as the papers state them; several 2026 entries are preprints without a venue.
- We did not reproduce any of the cited results.
- Self-reported projects (the repository and the blog post) are described as their authors
  report them; human contribution is not stated in either.
