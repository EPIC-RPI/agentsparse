# Landing-spot profile: near-data nodes and memory-side accelerators

Scope: units that sit on the memory side of a link rather than in the host: CXL memory
expanders with and without compute, computational storage, in-DRAM PIM (as a contrast), the
streaming slot of a DPU, and the chiplet links that would carry a memory-side chiplet. Written
2026-11-20 from public sources only. Every fact is tagged **[D]** documented (vendor spec,
paper text, source code), **[I]** inferred (arithmetic or reading of code/behaviour, stated
how), or **[U]** unknown. Source keys like `[S3]` refer to section 9.

Nothing here was measured on hardware for this profile. The U280's host (AMD Threadripper
PRO 5975WX, kernel 4.18) has no CXL device, no `/sys/bus/cxl` and no `cxl`/`daxctl`/`numactl`
tools (checked with `lspci -nn`, `ls /sys/bus/cxl/devices`, `which`), so no local check was
possible.

---

## 1. What it is and where it sits

Six families, from closest to the host to closest to the cells:

| Family | Where the unit sits | Fed by | Output consumed by |
|---|---|---|---|
| **A. Passive CXL type-3 expander** (baseline, no compute) | CXL controller ASIC/FPGA on a PCIe-form-factor card or E3.S module; host-managed device memory (HDM) behind a CXL port [D, S1, S2] | Host cache misses and write-backs, turned into CXL.mem requests by the host's HDM decoder [D, S2 Fig. 1] | Host cores (load-to-use), over the link |
| **B. CXL device with near-memory compute** (CXL-PNM, CMS, Structera A, M2NDP, TRACE/CXL-NDP) | Compute inside the CXL controller, between the link front-end and the DRAM scheduler; or on the DRAM packages behind it [D, S5 slide 25; S7; S8] | Device DRAM (DDR5/LPDDR5, several channels); offload commands from the host over CXL.io or memory-mapped CXL.mem [D, S7] | Either the host (results or transformed data returned over CXL.mem) or device DRAM (results written back) |
| **C. Computational storage** (SNIA CSx, NVMe Computational Programs, SmartSSD) | FPGA or cores inside or beside the SSD controller, with drive-local DRAM ("subsystem local memory") [D, S11, S12, S13] | NAND via the SSD controller, peer-to-peer into the local DRAM [D, S13] | Host over PCIe (read back from local memory) [D, S12] |
| **D. In-DRAM PIM** (contrast: UPMEM, HBM-PIM, LPDDR-PIM, GDDR6-AiM) | Logic on the DRAM die, next to the banks (one unit per bank or per two banks) [D, S14, S15, S16; secondary S17] | The bank's own row buffer/column reads | A register/latch on the die; read out by the host or the memory controller with (extended) DRAM commands [D, S15] |
| **E. DPU / SmartNIC streaming slot** | Programmable cores or pipelines on the NIC between the wire and host memory [D, S20] | Packets / NIC queues | Host memory via DMA, or the wire |
| **F. Chiplet link** (UCIe; CXL over UCIe) | A die-to-die PHY + adapter between a compute die and a memory-side chiplet in one package [D, S18, S19] | Flits from a protocol layer (PCIe, CXL, or raw "streaming" e.g. AXI/CHI) [D, S19 slides on protocol stack] | The peer die |

Key structural fact for every family A-C: **the requester is normally the host, not the unit.**
A transparent unit in a CXL expander sees host-chosen 64 B line requests arriving over the
link; it decides what to fetch from device DRAM to serve them (and may transform the data)
but cannot choose which lines the host asks for. Only an offloaded kernel (B with NDP, C)
issues its own requests. This matters for which harness stands in (section 6).

## 2. Programming model / function, family by family

### A. Passive CXL type-3
- CXL.io for discovery/configuration, CXL.mem for load/store; the memory appears to the OS as
  a CPU-less NUMA node [D, S2 §2; S1 §3]. CXL 1.1 = direct attach, 2.0 adds switch-based pooling,
  3.0 adds switch-less pooling and higher bandwidth [D, S2 §2].
- Coherence modes named in the literature: HDM-H (host-only coherent) and HDM-DB (device
  coherence agent with a snoop filter that back-invalidates host caches over BI channels)
  [D, S7 §II-B]. Which mode a given product implements: [U] per product.
- Nothing is programmable for software beyond OS placement (NUMA policy, tiering).

### B. CXL devices with compute
- **Samsung CXL-PNM** (Hot Chips 35, 2023; HPCA 2024 paper "An LPDDR-based CXL-PNM Platform
  for TCO-efficient Inference of Transformer-based LLMs", pp. 970-982 [D, S5; S6 title/pages via
  IEEE listing]): two variants, PNM engines in the CXL controller or on the device memory
  [D, S5 slide 25]. Engine = PE array (GEMM, summarisation stage) + adder tree (GEMV, generation
  stage) [D, S5 slide 26]. Module concept: 512 GB, 1.1 TB/s [D, S5 slide 27]. Software: user
  library + runtime + device driver; "native" path (transparent offload) and "direct" path
  (explicit PNM calls); PNM registers reached over CXL.io/CXL.mem, data via a DAX driver
  [D, S5 slide 28]. Claimed vs an "A-GPU": 2.9x energy efficiency, 10.8 % lower throughput, one
  device, OPT-13B, 64 in / 1024 out tokens [D, S5 slide 29; vendor claim]. HPCA paper internals
  (clock, PE count, link width): [U] - paper not openly retrieved.
- **SK hynix CMS** (2022 prototype with SK Telecom): 512 GB module, PCIe 4.0 x4 CXL, "NDP cores",
  data filtering claimed faster than many-core CPUs, no quantified figure [D-secondary, S22
  (press); pointer only]. Later CMM-Ax with Marvell [pointer, S22].
- **Marvell Structera A 2504** (announced 2024-07-30): CXL 2.0 near-memory accelerator with 16
  Arm Neoverse V2 cores, 4 DDR5 channels up to 6400 MT/s, up to 200 GB/s memory bandwidth and
  4 TB, 8 DIMMs per controller [D, S21 press release + product page]. Host link width for the
  A-series: [U] (not stated in what was retrieved). Last-level cache 56 vs 64 MB: sources disagree [U].
- **M2NDP** (MICRO 2024, arXiv 2404.19381; POSTECH/SNU/SK hynix authors) [D, S7]: "memory-mapped
  functions" repurpose CXL.mem writes/reads to pre-determined addresses as offload commands; a
  packet filter at the device's input port recognises them, so offload needs no CXL.io and no
  change to CXL.mem [D, S7 §I, §III-A]. Kernels run as lightweight "µthreads" on GPU-SM-like NDP
  units with fine-grained multithreading; SPMD programming (ISPC-like) [D, S7 §III]. Motivation
  numbers: CXL.io/PCIe offload "~1 µs or higher" vs CXL.mem load-to-use "as low as ~150 ns"
  [D, S7 §II-A, citing others]. Evaluation is simulation only [D, S7 §IV-A].
- **TRACE / "CXL-NDP"** (arXiv 2509.03377, v1 Sept 2025 titled "Amplifying Effective CXL Memory
  Bandwidth for LLM Inference via Transparent Near-Data Processing", v3 2026-01-30 titled "TRACE:
  Unlocking Effective CXL Bandwidth via Lossless Compression and Precision Scaling") [D, S8]: a
  transparent controller extension; host-visible CXL.mem unchanged; inline 32-lane LZ4 codec,
  bit-plane data layout so a reduced-precision view fetches only some planes, plane-aware DDR
  scheduler [D, S8 §IV-E]. Four-stage pipeline: request front-end (alias translation), metadata
  (plane-index SRAM cache), codec complex (transpose + decompress at line rate), plane-aware
  scheduler [D, S8]. **This is the closest published precedent for "a transform or a selection on
  data in motion" placed in a CXL device**, and it states its costs in ASAP7 (section 4).
- **XCENA MX1** (RISC-V computational memory on CXL 3.0) [pointer only, ServeTheHome; not read].

### C. Computational storage
- **SNIA Computational Storage Architecture and Programming Model 1.0** (published 2022-08-30;
  draft 1.0.4 dated 2024-07-10): device classes CSP (processor), CSD (drive), CSA (array),
  collectively CSx; a CSF (function) is executed by a CSE (engine) in a CSEE (execution
  environment) using CSR (resources) [D, S11 via SNIA deck definitions; exact v1.0 wording not
  re-read].
- **NVMe Computational Programs command set 1.0 and Subsystem Local Memory (SLM) command set 1.0**,
  released January 2024 [D, S12a (NVMe announcement)]. Model from the NVMe task-group slides
  [D, S12, marked "work in progress" at the time]:
  - *Compute namespace* executes programs; *memory namespace* exposes SLM to host commands.
  - Programs are "called with parameters and run to completion", addressed by a program index,
    either **device-defined** (fixed at manufacture, e.g. compression, encryption) or
    **downloadable** (loaded by the host); may run on an ASIC or a CPU core.
  - **Programs operate only on data in SLM.** Data flow is: copy NVM -> SLM (Memory Copy
    command), Execute Program with a Memory Range Set (offset/length ranges that bound what the
    program may touch), read results SLM -> host (Memory Read). Reachability log pages say which
    namespaces may be combined.
  - So the NVMe standard defines a **store-then-compute** slot, not an inline streaming slot.
- **Samsung/Xilinx SmartSSD** (GA November 2020): U.2, Kintex UltraScale+ KU15P (1.14 M logic
  cells, 1,968 DSP, 34.6 Mb on-chip SRAM), 4 GB DRAM attached to the FPGA, 3.84 TB NAND, PCIe
  Gen3 x4 to the host (4 GB/s theoretical) [D, S13 §2.2]. A PCIe switch in the FPGA gives three
  paths: CPU-FPGA, CPU-SSD, FPGA-SSD; SSD-to-FPGA peer-to-peer goes into a reserved region of the
  FPGA DRAM ("common memory area") set up through Xilinx OpenCL/XRT (`clCreateBuffer` with the P2P
  flag) [D, S13 §2.2]. **Same Vitis/XRT toolchain as an Alveo card** [D, S13; S23 (press)].
  P2P vs host-staged: 2-6x faster between two SmartSSDs [D-abstract only, S24]. Absolute P2P GB/s:
  [U] (not found in an open source; bounded by the x4 Gen3 links, [I]).

### D. In-DRAM PIM (contrast)
- **UPMEM** (PrIM, Gómez-Luna et al., arXiv 2105.03814 v7) [D, S14]: one DPU per 64 MB DRAM bank
  (MRAM), 64 KB WRAM scratchpad, 24 KB IRAM (4,096 48-bit instructions), 14-stage pipeline, 24
  hardware threads (tasklets), >= 11 tasklets needed to fill the pipeline; 350 MHz in the
  2,556-DPU system, 267 MHz in the 640-DPU system [D, S14 §2]. MRAM-WRAM DMA latency
  = alpha + beta*size with alpha ~77 cycles (read) / ~61 (write), beta = 0.5 cycle/B (2 B/cycle
  peak); sustained 628.23 MB/s read, 633.22 MB/s write per DPU at 2,048 B transfers [D, S14 §3.2].
  Host transfers: no direct DPU-to-DPU communication; host-DPU copies; broadcast CPU-DPU reaches
  16.88 GB/s; all rank-level transfers below DDR4-2400's 19.2 GB/s; a single DPU 0.33 GB/s
  (CPU-DPU) and 0.12 GB/s (DPU-CPU) at 32 MB [D, S14 §3.4].
- **Samsung HBM-PIM (Aquabolt-XL / FIMDRAM, ISSCC 2021; Hot Chips 33)**: programmable compute
  units between even/odd bank pairs, 32 per PIM die, bottom four of eight dies replaced by PIM
  dies, drop-in for JEDEC HBM2 controllers, 300 MHz, FP16, 16-wide SIMD, "1.2 TFLOPS" headline,
  driven by ordinary memory commands [D-secondary, S17 (press and MPR/TechInsights coverage);
  primary ISSCC/ISCA paper not retrieved: treat as unverified]. System demo with a **Xilinx Alveo
  (Virtex UltraScale+)** accelerator: ~2.5x system performance, >60 % energy cut [vendor claim via
  S17]. HBM-PIM cluster: 96 MI100-PIM GPUs; one MI100-PIM: 24 GB (4 cubes), 4.9 TFLOPS PIM vs
  184.6 TFLOPS FP16 GPU [D, S5 slide 13]. GPT-J 6B on one MI100-PIM: 2.16-2.33x speed-up,
  1.79-2.24x energy efficiency [D, S5 slide 12; vendor claim].
- **Samsung LPDDR-PIM** (concept): PIM unit per bank or per two banks; 102.4 GB/s internal
  bandwidth (8x the base LPDDR part by bank parallelism); 102.4 GFLOPS FP16, 204.8 GOPS INT8
  [D, S5 slides 22-23].
- **SK hynix GDDR6-AiM** (ISSCC 2022, S. Lee et al.; Hot Chips 34 poster) [D, S15]: 8 Gb (4 Gb
  DDP), 2 channels/chip, x16, 16 Gb/s/pin at 1.25 V, 64 GB/s per chip, 16 PUs per die / 32 per
  chip, 1 GHz, BF16, 1 TFLOPS/chip; activation functions by LUT + linear interpolation. MAC
  operates on 16 BF16 weights = one 32 B column access per bank, vector from a 2 KB global buffer,
  result in MAC_REG latches. New DRAM commands: ACT4/ACT16, MACSB/MAC4B/MACAB (1/4/16 banks),
  AF, RDCP/WRCP (bank<->global buffer), WRGB, RDMAC, WRMAC, WRBK. Per die: 512 GFLOPS, 32 GB/s
  external, 512 GB/s internal [D, S16 slide on AiM]. **Research platform = Xilinx VCU118 + AiM FMC
  cards**, run at 2 Gb/s/pin (4 GB/s per channel, 256 GFLOPS/chip) [D, S15]; AiMX prototype card:
  2x VU9P + 16 AiM packages, PCIe Gen3 x8x8, 16 GB, 170 GB/s at 2.67 Gb/s (1/6 of 16 Gb/s) [D, S16].

### E. DPU streaming slot (brief)
- NVIDIA BlueField-3 DPA: an embedded subsystem "to accelerate workloads that require
  high-performance access to the NIC engines"; programmed with DOCA FlexIO (low level,
  event-driven: host loads a DPA program, creates windows/outboxes, event handlers on hardware
  rings) and DOCA DPA (higher level); DPACC compiler; per-unit private L1, **external memory not
  coherent, explicit fences required** [D, S20]. Core/thread counts and ISA: [U] here (not
  confirmed from the documents retrieved).
- P4 / match-action pipelines: not researched [U]; noted only as the other streaming slot type.

### F. Chiplet links
- UCIe defines a PHY, a die-to-die adapter (CRC/retry, link state, parameter negotiation) and a
  protocol layer carrying PCIe, CXL, or "streaming" protocols (e.g. AXI, CHI) [D, S19 (UCIe 1.1
  deck)]. Flit formats: 68 B (CXL 2.0 / PCIe non-flit / streaming) and two 256 B flavours
  (one "latency-optimised", for CXL 3.0 / streaming) [D, S19]. UCIe 1.1 lets streaming protocols
  use the full stack and multiplex with other protocols [D, S19].

## 3. Interfaces and data formats

| Item | Value | Tag / source |
|---|---|---|
| CXL.mem request granularity | 64 B cache line (host cache misses/write-backs) | [D, S2 Fig. 1; S7] |
| CXL 1.1/2.0 link | PCIe 5.0 electricals, 32 GT/s per lane, ~64 GB/s per direction at x16 | [D, S1 §2.2] |
| CXL 3.x link | PCIe 6.0, 256 B flit; x8 = 64 GB/s per direction (as modelled) | [D, S7 Table IV] |
| CXL.mem message classes | M2S Req / RwD, S2M NDR / DRS (Pond's request-flow figure) | [D, S2 Fig. 1] |
| CXL port round trip (Intel SPR measurement) | 25 ns; breakdown in figure: 4 ns transaction/link, 2 ns arb/mux, 19 ns PHY | [D, S2 §2, Fig. 1] |
| CXL.mem stack round trip (M2NDP's figure) | 52-70 ns total (TL 10-20, LL 21-25, arb/mux 2, PHY 15-19, plus wires) | [D, S7 Fig. 2] |
| Device-local controller service time (ASAP7, 2 GHz model) | 71 cycles = 35.5 ns for a plain type-3 controller: 3 front-end decode, 2 metadata, 8 scheduling, 58 DRAM window | [D, S8 §IV-E] |
| DRAM access granularity behind the controller | 64 B for DDR5, 32 B for LPDDR5 | [D, S7 §III-E] |
| NVMe CP: data scope | Programs read/write SLM only, ranges bounded by a Memory Range Set (namespace, offset, length) | [D, S12] |
| SmartSSD host link / P2P buffer | PCIe Gen3 x4; P2P target = reserved region of 4 GB FPGA DRAM | [D, S13] |
| UPMEM DMA | MRAM<->WRAM transfers by `mram_read`/`mram_write`, 8 B to 2,048 B | [D, S14 §3.2] |
| AiM compute granule | 16 BF16 (32 B column) per MAC per bank | [D, S15] |
| UCIe widths | 16 lanes per cluster (UCIe-S, 2D), 64 (UCIe-A, 2.5D), 80 (UCIe-3D) | [D, S18 KPI table] |
| UCIe data rates | 4, 8, 12, 16, 24, 32 GT/s; 48 and 64 GT/s added in UCIe 3.0; UCIe-3D up to 4 GT/s | [D, S18] |
| UCIe BER | 1e-15 at 48 GT/s, 1e-12 at 64 GT/s (CRC + replay) | [D, S18a (3.0 white paper)] |
| Ordering of CXL.mem responses across requests | not established from the sources read | [U]; must be read from the CXL spec (not public without membership) |

## 4. Performance facts

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| Local DDR5 idle latency | 114 ns (SPR 2S), 111 ns (EMR 2S) | Intel MLC, 2.1 GHz, 16 cores/socket | [D, S3 Table 1] |
| CXL expander idle latency | 214 ns (CXL-A, ASIC, 2x DDR4, x8), 271 ns (CXL-B, ASIC, 2x DDR5, x8), 394 ns (CXL-C, FPGA, 2x DDR4, x8), 239 ns (CXL-D, ASIC, 4x DDR5, x16) | MLC; all CXL 1.1 type-3; local attach (a reading of the table; the page's column headings are ambiguous) | [D, S3 Table 1] |
| CXL expander bandwidth | 24 / 22 / 18 / 52 GB/s for A / B / C / D | MLC | [D, S3 Table 1] |
| Added latency through one more NUMA hop | +161 / +202 / +227 / +94 ns (A/B/C/D) | | [D, S3] |
| CXL tail | p99.9 - p50: 75 ns (CXL-D), ~160 ns (B, C); p99.99 > 700 ns (A, D), > 1 µs (B, C) | | [D, S3] |
| CXL vs NUMA-local overhead (ASIC expectation) | ~70 ns end-to-end for reads | Intel port measurement 25 ns + expected controller latency | [D, S2 §2] |
| Load-to-use "as low as" | ~150-175 ns; with a switch approaching 300 ns; CXL.io/PCIe offload ~1 µs or more | cited by M2NDP from others | [D-secondary, S7 §II] |
| Bandwidth efficiency, all-read | 46 % (CXL-A DDR5-4800), 47 % (CXL-B 2x DDR4-2400), 20 % (CXL-C DDR4-3200, soft IP) of DRAM theoretical; remote DDR5 70 % | SPR Xeon 6430, Linux 6.2, MLC | [D, S1 §4.2] |
| Latency ratio true CXL vs remote DDR5 | CXL-A 35 % longer ld; CXL-B ~2x; CXL-C ~3x | MLC pointer chase | [D, S1 §4.1] |
| Emulated vs true CXL | true CXL up to 26 % lower latency, 3-66 % higher bandwidth efficiency than NUMA emulation | | [D, S1 §1] |
| Link energy (context) | PCIe 4.0 6 pJ/bit vs DDR4 22 pJ/bit; PCIe 4.0 link latency ~40 ns vs DDR4 < 1 ns | cited | [D-secondary, S1 §2.1] |
| TRACE controller | 7.14 mm² and 22.4 W (vs 6.66 mm² / 21.4 W for a controller with plain inline LZ4); codec datapath 1.92 mm², staging SRAM 0.62 mm²; load-to-use 89 cycles = 44.5 ns vs 84 (42.0 ns) with plain codec vs 71 (35.5 ns) plain controller; sustains 256 GB/s device-side | ASAP7 7 nm, 2 GHz, 0.7 V, SystemVerilog, metadata-cache hit; excludes link/fabric/queuing | [D, S8 §IV-E, Table V, Fig. 22] |
| M2NDP model | 32 NDP units @ 2 GHz, 4 sub-cores each; 32-channel LPDDR5 409.6 GB/s, 256 GB; CXL 3.0 x8 64 GB/s per direction; load-to-use 150/300/600 ns swept | simulation | [D, S7 Table IV] |
| M2NDP sensitivity | NDP clock 2 -> 1 GHz: -10.0 % performance; -> 3 GHz small gain | simulation | [D, S7 §IV] |
| Structera A | up to 200 GB/s memory bandwidth, 4 TB | vendor | [D, S21] |
| CXL-PNM module concept | 512 GB, 1.1 TB/s | vendor concept | [D, S5] |
| SmartSSD | Gen3 x4 4 GB/s host link; 2-6x P2P vs host-staged | | [D, S13; S24 abstract] |
| UPMEM | 700 MB/s max MRAM-WRAM per DPU at 350 MHz; 1.7 TB/s aggregate for 2,556 DPUs (theoretical); 628 MB/s sustained per DPU | | [D, S14] |
| GDDR6-AiM | 1 TFLOPS/chip BF16, 512 GB/s internal / 32 GB/s external per die | 16 Gb/s/pin | [D, S15, S16] |
| UCIe shoreline bandwidth | UCIe-S 28-224 GB/s/mm (4-32 GT/s), 278 / 370 at 48 / 64 GT/s; UCIe-A 165-1317, 1975 / 2634 | 110 µm (S) and 45 µm (A) bump pitch | [D, S18 KPI table] |
| UCIe areal density | UCIe-S 22-192, UCIe-A 188-1646 GB/s/mm²; UCIe-3D 4,000 (9 µm) to 300,000 (1 µm) | | [D, S18] |
| UCIe energy target | UCIe-S 0.5 pJ/b (<= 16 G), 0.75 (>= 32 G); UCIe-A 0.25 (<= 12 G), 0.3 (16-32 G), 0.5 (>= 48 G); UCIe-3D < 0.05 at 9 µm -> 0.01 at 1 µm | targets, not measurements | [D, S18] |
| UCIe latency | < 2 ns Tx+Rx, including D2D adapter and PHY (FDI to bump and back) | target | [D, S19 KPI table] |
| UCIe module bandwidth | 64 GB/s per module per direction (standard), 256 GB/s (advanced) | UCIe 1.1, 32 GT/s | [D, S19] |
| UCIe-S x16 vs PCIe 6.0 x16 | 512 Gb/s/dir vs 1024 Gb/s/dir | | [D, S18] |

What these numbers say for a memory-side unit [I, from the table]: the link, not the device
DRAM, is the bottleneck of a CXL expander (x8 ~32 GB/s per direction vs 200-400 GB/s possible
behind it, S7, S21); a unit that reduces bytes on the link (selection, compression, precision
views) is what the published CXL-NDP work targets; and the latency budget a device-side unit
can spend is small relative to the 214-394 ns end-to-end (TRACE spends 2.5-9 ns over a plain
controller).

## 5. Fixed vs configurable; where a research unit could go and what it must respect

| Placement | What it could do | What it must respect | Evidence it is feasible |
|---|---|---|---|
| **P1. Transparent transform in a CXL type-3 controller**, between link front-end and DRAM scheduler (TRACE's position) | Decompress, re-layout, precision/plane selection, filter on a host-visible alias address | (a) Unchanged CXL.mem: answer 64 B line requests [D, S8]; (b) throughput = link rate per direction (64 GB/s at x16 Gen5, i.e. one 64 B line per ns; [I] from S1) or device rate (256 GB/s = 128 B/cycle at 2 GHz in TRACE [I]); (c) latency adder: a few ns against 35-45 ns device-local service and 214-394 ns end-to-end [D, S3, S8]; (d) metadata miss costs an extra DRAM access window [D, S8]; (e) coherence: aliases/derived views must not be written by host concurrently, or need HDM-DB back-invalidation [I, S7 §II-B; S8 does not discuss coherence beyond aliases: U] | TRACE RTL in ASAP7 [D, S8] |
| **P2. Offloaded kernel on NDP units in the controller** (M2NDP, CXL-PNM, Structera A) | Gather, reduce, GEMV, filter whole regions, return only results | Offload cost: µs-scale over CXL.io vs memory-mapped CXL.mem commands [D, S7]; device DRAM bandwidth (200-409.6 GB/s class) and concurrency (64 µthread slots per NDP unit in M2NDP) [D, S7]; host-device coherence on shared data [D, S7]; program model (SPMD, Arm cores, or fixed PE array) | Products (Structera A, CXL-PNM concept) and simulation (M2NDP) |
| **P3. Inside a CXL switch** (M2NDP §III-J) | Process data from passive expanders behind the switch | Switch adds latency (to ~300 ns or ~600 ns class, cited) [D-secondary, S3, S7]; P2P bandwidth of switch ports | Simulation only [D, S7] |
| **P4. Computational storage program** | Filter/compress/scan data copied from NAND into SLM | Store-then-compute: NVM -> SLM copy, program runs to completion on SLM ranges, host reads results [D, S12]; host link x4 Gen3 on SmartSSD [D, S13] | Standard (NVMe CP/SLM 1.0), product (SmartSSD) |
| **P5. Memory-side chiplet behind UCIe** | Any of P1/P2 on a die next to HBM/DRAM PHYs | Per-mm shoreline bandwidth (165-1317 GB/s/mm UCIe-A at 4-32 GT/s), energy 0.25-0.5 pJ/b, < 2 ns die-to-die, 64-lane clusters, 68/256 B flits, raw streaming mode available [D, S18, S19] | Specification; no public memory-side compute chiplet product found [U] |
| **P6. On the DRAM die (PIM)** | Element-wise / MAC near banks | DRAM process logic (300 MHz HBM-PIM, 1 GHz AiM), JEDEC timing preserved, command-driven by the host controller [D, S15, S17] | Silicon (HBM-PIM, AiM), product (UPMEM) - out of reach for us; contrast only |
| **P7. DPU streaming slot** | Transform packets/streams between wire and host | Event-driven, non-coherent memory, fences [D, S20] | Product |

Fixed in every family: the host-side protocol (CXL.mem 64 B lines, NVMe commands, DRAM
commands), the link rate, and the DRAM devices. Configurable: what the controller does between
link and DRAM (only for those who build the controller), OS placement, and (in B/C) the
programs loaded.

## 6. Mapping to our harnesses

Harness definitions: `docs/contracts/harness.md` ("Memory-path harness"). Memory-path calibration
constants: `agentsparse/hwtools/sim.py` at an earlier version of this repository (32 B beat, 86-cycle round trip,
8-cycle jitter, 17 outstanding bursts, 16-beat max burst; U280 HBM at 300 MHz).

| Placement | Nearest harness | Why | Differences a projection must state |
|---|---|---|---|
| P2 (NDP kernel), P4 (CS program after the copy) | **memory-path** | The unit itself issues reads to a local memory and transforms returned beats for a consumer, exactly the contract | (1) memory: U280 HBM2 pseudo-channel (32 B beat, 9.6 GB/s per port at 300 MHz [I]: 32 B x 300 MHz) vs DDR5/LPDDR5 channels at 25.6-51.2 GB/s each and 64/32 B access granules [D, S7, S8]; (2) round trip 86 cycles = 287 ns at 300 MHz [I] vs ~29 ns DRAM window + queueing in a 2 GHz controller [D, S8] - our harness has *more* latency to hide per request, so a unit that works there is conservative on latency hiding but not on bandwidth; (3) outstanding requests: 17 per port vs device-specific [U]; (4) clock 300 MHz vs 1-2 GHz [D, S7, S8]; (5) consumer: host over a 32-64 GB/s per direction link, model with `throttled` consumer mode at link-rate/device-rate ratio; (6) multi-channel: device has 4-32 channels, harness one port per unit instance |
| P1 (transparent transform on host-initiated reads) | **memory-path, used as a request translator + response transformer** | The unit receives a line address (host request), translates it to device reads (`req_*`), transforms `rsp_*` and emits a 64 B result | (1) the request *stream* is host-chosen: the harness's `start/cfg_*` job model must be fed a captured or synthetic host line-address trace through the side table, not let the unit pick addresses; (2) output granule fixed at 64 B per host request (set `OUT_W` accordingly) and per-request latency matters, not only port efficiency - add a per-request latency counter (not in the `memory-path` harness contract: [I] gap); (3) host requests of different lines may be outstanding concurrently and may complete out of order [U for the spec rule] - use the multi-tag mode to model independent requests; (4) coherence is not modelled at all |
| P5 (chiplet link), P7 (DPU), the link stage of P1 | **stream** | A valid/ready stage between producer and consumer at flit or beat granularity | Flit size (68 / 256 B) and rate (GT/s x lanes) vs the stream harness's `IN_W`/`OUT_W` per FPGA cycle; UCIe adds < 2 ns per crossing [D, S19] - negligible next to FPGA cycles; CRC/retry and credit return are not modelled |
| P6 (PIM arithmetic) and the arithmetic inside P2 (PE arrays, adder trees) | **replay** | A fixed datapath with a swappable arithmetic cell | Cell clock and process (DRAM logic, 300 MHz-1 GHz) are not the ASAP7 logic process; BF16/FP16 MACs vs the replay library's integer cells |

General differences for any projection from the U280 to these spots: FPGA fabric vs ASIC/
DRAM-process logic (area and clock are re-derived through the ASAP7 flow, not scaled from LUTs);
HBM2 vs DDR5/LPDDR5 timing; no CXL link in the loop (the U280 has PCIe Gen4 x8 / Gen3 x16 with
CCIX, no CXL [D, S25 (DS963) for Gen4 x8 + CCIX; Gen3 x16 from recollection of the same
data sheet, not re-read]); no coherence agent; host access over XRT/PCIe DMA, not loads.

## 7. Projection inputs

| Coefficient | Known value (source) | Measurable by us, how | Unknown |
|---|---|---|---|
| Host-side idle load-to-use, CXL device | 214-394 ns by device (S3); ~70 ns over local for ASIC (S2) | MLC on a CXL-capable Xeon (section 8, E2) | Per-product for the target generation |
| Link bandwidth per direction | ~32 GB/s x8 / ~64 GB/s x16 Gen5 (S1); 64 GB/s x8 Gen6 (S7) | Measure achieved, not nominal (E2) | Efficiency of a given controller (20-47 % of DRAM theoretical measured, S1) |
| Device DRAM bandwidth and channels | 200 GB/s / 4 ch DDR5-6400 (S21); 409.6 GB/s / 32 ch LPDDR5 (S7, modelled) | - | Real products' internal scheduler efficiency |
| Device-local controller service time | 71 cycles at 2 GHz plain; +13 for inline codec; +5 for plane-aware (S8) | Our ASAP7 flow on the unit gives our adder in cycles at 2 GHz (E3) | Whether a vendor controller is similar |
| Unit throughput per cycle at controller clock | TRACE: 256 GB/s at 2 GHz (S8) | ASAP7 synthesis: does the unit close 2 GHz at 128 B/cycle? (E3) | - |
| Unit latency sensitivity (port efficiency vs round trip and outstanding) | U280 point: 86 cycles, 17 outstanding (sim.py) | Harness sweep with added latency and capped credits (E1) | - |
| Bytes on link per useful byte (the selection/compression ratio) | Workload-dependent; TRACE reports 25.2 % weight footprint reduction, 46.9 % smaller KV cache (S8 v1 abstract) | From the study's own data through `bridge` captures | - |
| Offload cost per command | ~1 µs CXL.io/PCIe vs CXL.mem-mapped (S7, cited) | Not measurable without a CXL device; on U280, XRT kernel-start cost is a (pessimistic) PCIe analogue | True CXL.mem doorbell cost on hardware |
| Coherence cost (HDM-DB back-invalidate) | - | - | Unknown everywhere in the sources read |
| CS program setup + SLM copy | - | - | No published timing for NVMe CP devices found |
| Chiplet link | 0.25-0.5 pJ/b, < 2 ns, 165-1317 GB/s/mm (S18, S19 targets) | - | Real silicon numbers for a memory-side die |

A projection of a memory-side unit must state: placement (P1-P7); which side issues requests;
link width/generation and the bandwidth ratio link : device DRAM; device DRAM type and channels;
controller clock; the unit's cycles of added latency at that clock and its bytes/cycle; the
bytes-on-link reduction; whether coherence is assumed away; and that the FPGA run measured the
unit against HBM2 at 300 MHz with an 86-cycle round trip, so latency hiding was tested under
*longer* memory latency than a device-local controller sees, while the bandwidth per port was
*lower* than one DDR5 channel.

## 8. Open questions and how to close them

Questions:
1. CXL.mem ordering and tag rules between concurrent requests (spec text) - CXL spec requires
   consortium membership; ask a member institution or read the spec through a university
   membership. [U]
2. Absolute latency/area of vendor CXL controllers (Intel Agilex R-Tile CXL IP user guide is
   gated behind registration/licence [D-secondary, S26]; Rambus/Altera soft IP is commercial).
3. **No open, mature CXL type-3 controller RTL was found.** GitHub search (2026-11-20, queries
   "cxl type 3 verilog", "cxl systemverilog", "cxl.mem fpga", "CXL type3 rtl") returns only small
   repositories (0-18 stars, e.g. `TomHuangsrc/cxl_type3_mc_playground`, `taitashaw/cxl-type3-formal-signoff`,
   `anonymous-micro26/CXL-AnySSD` "RTL source code for CXL-AnySSD"), none evaluated. FPGA CXL
   devices in the literature use vendor hard IP (Agilex R-Tile, used by S1's CXL-C and the DSA
   study's CXL device) or licensed soft IP. Open simulators exist (CXL-DMSim/SimCXL, gem5-based;
   pointer). [D for the search result, U for repo quality]
4. CXL-PNM HPCA 2024 internals; HBM-PIM ISSCC/ISCA primary numbers; SmartSSD absolute P2P GB/s;
   BlueField-3 DPA core counts - read the IEEE papers / vendor datasheets through a library.
5. AMD path to CXL for the group's FPGA work: Versal Premium Gen 2 has CXL 3.1 hard IP (CPM6,
   2x Gen6 x8, endpoint and host modes) [D, S27]; the U280 has none.

Three experiments that most reduce uncertainty (U280 card, Xeon servers, H100 GPUs):

- **E1. Latency/credit sensitivity sweep on the U280 memory-path harness (simulation, then one
  card run).** Run the unit and the pass-through baseline in `hbm_u280` with the round trip swept
  (e.g. 86 -> 150 -> 300 cycles) and outstanding requests capped (17 -> 8 -> 4), plus `throttled`
  consumer at the link:device ratios 1:4 and 1:8. Output: port efficiency and bytes-delivered vs
  latency and credits, i.e. how the unit's benefit moves between the HBM point we measure and a
  device-local DDR5 controller (shorter latency, more channels) or a host behind a link (longer
  latency, narrower). Cheap, no new hardware; closes coefficient "latency sensitivity".
- **E2. Host-side CXL numbers on a Xeon.** Check for CXL: `lscpu` model (S1 and S3 ran CXL 1.1 type-3
  devices on Sapphire and Emerald Rapids; older Xeons have no CXL [I]), `lspci -vvv | grep -i -A3 'CXL'` (CXL DVSEC) and
  `lspci -nn -d ::0502` (class code 0502 = CXL memory device), `ls /sys/bus/cxl/devices`,
  `cxl list -M` (ndctl package), `dmesg | grep -i cxl`, `numactl -H` (a CPU-less node with large
  capacity). If present, run Intel MLC idle latency and bandwidth (read-only and 2:1) to that
  node: gives the link and device terms for the projection. If absent, measure remote-socket
  NUMA as the S1/S2 emulation and record the documented gap (true CXL up to 26 % lower latency
  and 3-66 % better bandwidth efficiency than emulation, S1). On the H100 host, record PCIe
  generation/width (`nvidia-smi -q | grep -i -A2 'Link'`) as the GPU-side analogue of a
  far-memory link; the H100 has no CXL.
- **E3. ASAP7 synthesis of the unit at a controller clock.** Synthesise the unit (and the
  pass-through) in the group's ASAP7 flow at 2 GHz with a 64 B or 128 B/cycle datapath and report
  registers on the request-to-response path (cycles added), area and power, then place them next
  to TRACE's published 71/84/89-cycle and 6.66/7.14 mm² points (S8, same PDK and clock). This turns
  "a few ns in the controller" from an assumption into a stated, comparable number.

## 9. Sources

| Key | Source | Contributed | Trust |
|---|---|---|---|
| S1 | Sun et al., "Demystifying CXL Memory with Genuine CXL-Ready Systems and Devices", MICRO 2023, arXiv 2303.15375 v4 (`near-data/sun_demystifying_cxl/`) | Bandwidth efficiency, latency ratios, emulation gap, PCIe 5.0 rate | High (measured on real devices; vendors anonymised) |
| S2 | Li et al., "Pond: CXL-Based Memory Pooling Systems for Cloud Platforms", ASPLOS 2023, arXiv 2203.00241 (`near-data/pond/`) | 25 ns port round trip (Intel), 70 ns overhead, request flow | High for what Intel measured; the 70 ns is an expectation |
| S3 | "Dissecting CXL Memory Performance at Scale: Analysis, Modeling, and Optimization" (Melody/SupMario), arXiv 2409.14317 v1 (read via HTML; Microsoft Research page lists it as "Systematic CXL Memory Characterization...") | Absolute MLC latency/bandwidth for 4 CXL devices, tails | Medium-high (table columns ambiguous in the HTML; text and table disagree for B/D, table used) |
| S5 | Samsung, "PIM/PNM for Transformer based AI", Hot Chips 35 (2023) slides (`near-data/hc35_samsung/`) | CXL-PNM architecture, software stack, LPDDR-PIM, HBM-PIM cluster | Medium (vendor slides, claims) |
| S6 | HPCA 2024 CXL-PNM paper (IEEE 10477465), title/pages only | Existence, claims via secondary listing | Low (not read) |
| S7 | Ham et al., "Low-overhead General-purpose Near-Data Processing in CXL Memory Expanders" (M2NDP), MICRO 2024, arXiv 2404.19381 (`near-data/m2ndp/`) | CXL.mem stack latency breakdown, offload mechanism, simulated configuration | Medium-high (simulation; latency figures partly cited from others) |
| S8 | Xie et al., arXiv 2509.03377 v3 (2026-01-30), "TRACE..." (v1/v2 "Amplifying Effective CXL Memory Bandwidth for LLM Inference via Transparent Near-Data Processing") (`near-data/cxl_ndp_2509.03377/`) | Transparent controller transform, ASAP7 PPA and cycle breakdown | Medium-high (preprint; RTL synthesis numbers, not silicon) |
| S11 | SNIA Computational Storage Architecture and Programming Model 1.0 (2022-08-30) and SNIA decks (definitions) | CSx/CSF/CSE/CSEE terms | Medium (definitions taken via decks, spec not re-read) |
| S12 | Malone, Martin, "NVMe Computational Storage", SNIA CMSS 2023 slides (`near-data/snia_nvme_cs/`); S12a NVM Express release announcement, 2024-01-16 (BusinessWire) | Compute/memory namespaces, programs on SLM only, memory range sets, reachability | Medium (slides marked work in progress; final spec not read) |
| S13 | "Accelerating Large-Scale Graph-based Nearest Neighbor Search on a Computational Storage Platform", IEEE TC, arXiv 2207.05241 (`near-data/smartssd_2207.05241/`) | SmartSSD hardware and P2P mechanism | High for the description (authors include Samsung) |
| S14 | Gómez-Luna et al., "Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture", arXiv 2105.03814 v7 (`near-data/prim_upmem/`) | UPMEM hardware and measured bandwidths | High (measured) |
| S15 | SK hynix, Y. Kwon, GDDR6-AiM poster, Hot Chips 34 (2022) (`near-data/hc_skhynix/hc34_aim_poster.pdf`) | AiM spec table, commands, FPGA platform | Medium-high (vendor, cites ISSCC 2022) |
| S16 | SK hynix, Y. Kwon, "Domain-specific memory" Hot Chips 35 (2023) (`near-data/hc_skhynix/hc35_skhynix_dsm.pdf`) | AiM per-die numbers, AiMX prototype card | Medium (vendor) |
| S17 | HBM-PIM secondary coverage: Tom's Hardware (2021), HPCwire (2021-02-17), TechInsights/MPR, ServeTheHome HC33 write-up, Samsung newsroom (2021-08-24) | HBM-PIM placement, clock, width, Alveo demo | Low-medium (press; primary paper not retrieved) |
| S18 | UCIe Consortium, "Introducing the UCIe 3.0 Specification" (2025 deck) (`near-data/ucie/u2.txt`); S18a UCIe 3.0 white paper (Das Sharma) (`u1.txt`) | KPI table: rates, widths, bump pitch, shoreline and areal density, pJ/b, BER | High for targets (consortium), not measured silicon |
| S19 | UCIe Consortium, "The UCIe 1.1 Specification: Future Applications of Chiplets" (`u3.txt`) and SNIA SDC23 "SoC Construction Using UCIe" (`u4.txt`) | Protocol stack, flit formats, < 2 ns latency, module bandwidth | High for targets |
| S20 | NVIDIA DOCA documentation, DPA development / FlexIO SDK programming guide (docs.nvidia.com, via search summaries) | DPA programming model, non-coherent memory | Medium (not read in full) |
| S21 | Marvell Structera press release (2024-07-30) and CXL product page | Structera A specs | Medium (vendor) |
| S22 | SK hynix CMS press coverage (Tom's Hardware, Blocks & Files, 2022) | CMS prototype | Low (pointer) |
| S23 | SmartSSD launch coverage (Blocks & Files, AnandTech, 2020) | Launch date, toolchain | Low (pointer) |
| S24 | Daoud, Sun, Huen, "Peer-to-Peer Data Transfer Evaluation in SmartSSD-based Multi-devices System", EPiC/CAINE 2023 (abstract via search) | 2-6x P2P gain | Low (abstract only) |
| S25 | AMD DS963 Alveo U280 data sheet (via search summary) | U280 PCIe Gen4 x8 + CCIX, no CXL | Medium (not re-read here) |
| S26 | Intel Agilex 7 R-Tile CXL IP documentation pages and community posts | Gated documentation, licence needed | Low (pointer) |
| S27 | AMD Versal Premium Series Gen 2 product page / CXL solution brief | CXL 3.1 hard IP | Medium (vendor) |
| - | `docs/contracts/harness.md` and `agentsparse/hwtools/sim.py`, at an earlier version of this repository | Harness definitions and U280 constants | High (our code) |

---

## Phone summary

- **Where:** memory-side units sit either *in the controller of a CXL memory device* (between the
  link and device DRAM), *on an SSD's local DRAM* (NVMe computational programs: copy, run to
  completion, read back), or *on the DRAM die* (PIM, out of our reach). The chiplet variant is the
  same controller on a die behind UCIe.
- **The bottleneck is the link.** A CXL expander adds ~100-280 ns over local DRAM (214-394 ns idle
  vs 111-114 ns, MLC, four real devices) and delivers 18-52 GB/s, while device DRAM behind it can
  do 200-400 GB/s. A unit that cuts bytes on the link (selection, compression, precision views)
  is what published CXL near-data work targets.
- **Closest precedent:** TRACE / CXL-NDP (arXiv 2509.03377): inline transform in a type-3
  controller, unchanged CXL.mem, ASAP7 at 2 GHz: 7.14 mm², 256 GB/s, +2.5 ns over an inline-codec
  controller (89 vs 84 cycles; 71 for a plain controller).
- **Harness:** memory-path for offloaded kernels and for transparent transforms (fed a host
  address trace); stream for link/flit stages; replay for PIM-style arithmetic. Our U280 point has
  *longer* round trip (86 cycles @ 300 MHz ≈ 287 ns) and *narrower* ports (9.6 GB/s) than a
  device-local controller; say so in every projection.
- **Unknowns:** CXL.mem ordering rules (spec gated), vendor controller latency, coherence cost,
  CXL-PNM internals, SmartSSD absolute P2P bandwidth. No mature open CXL type-3 RTL exists.
- **Next three:** (E1) sweep latency/credits/consumer rate on the U280 harness; (E2) check a Xeon
  for CXL (`lspci -d ::0502`, `cxl list`, `numactl -H`) and run MLC, else measure NUMA emulation
  and state its documented error; (E3) synthesise the unit in ASAP7 at 2 GHz and report cycles
  added next to TRACE's numbers.
