# Landing-spot profile: NVIDIA Tensor Memory Accelerator (TMA), Hopper H100 and successors

Date: 2026-11-20. Scope: the asynchronous bulk copy engine between global memory (GMEM, via L2)
and shared memory (SMEM) introduced with Hopper (compute capability 9.0), with what changed in
Blackwell-family targets where NVIDIA documents it.

Evidence tags used throughout:
- **[D]** documented by the vendor (ISA reference, API reference, guide, whitepaper) or stated in a patent's text;
- **[I]** inferred from code, from measurements by others, or from arithmetic on documented numbers (the derivation is given);
- **[U]** unknown: not found in any public source consulted.

Patents describe "embodiments"; a patent statement is tagged [D] for "the patent says", which is
not the same as "H100 does". Where that distinction matters it is spelled out.

Source keys (full list in section 9): **PTX** = PTX ISA 9.5; **DRV** = CUDA Driver API 13.5
§6.42; **PG** = CUDA Programming Guide §4.13 (13.5); **HTG** = Hopper Tuning Guide 13.5;
**WP** = H100 whitepaper V1.02; **PAT1** = US 12,141,082 B2 (the TMAU patent); **PAT2** =
US 2023/0289190 A1 (multicast); **PAT3** = US 2023/0289242 A1 (transaction barrier);
**CUT** = CUTLASS @ `af951046`; **LUO** = arXiv 2501.12084v2; **SIMFA** = arXiv 2605.00555v4;
**CONC** = arXiv 2608.15764v1; **FA3** = arXiv 2407.08608; **NCU** = Nsight Compute guides;
**CBU** = CUDA Binary Utilities, Hopper instruction-set table.

---

## 1. What it is and where it sits

**Block level.**
- [D] The TMA is "a dedicated SM engine that performs single-threaded DMA copies from global
  memory through L2 directly into shared memory, asynchronously" (NCU, Compute Triage Guide
  §3.6.3). HTG §1.4.1.2 calls it "a more sophisticated asynchronous copy engine" that builds on
  Ampere's asynchronous copies.
- [D] The patent places one Tensor Memory Access Unit (TMAU) next to each SM: "Each SM 102 is
  closely coupled to a respective TMAU 112 ... In some embodiments, the close coupling ... is
  one-to-one, and each SM has its own dedicated TMAU" (PAT1, description of FIG. 1).
- [I] One TMA per SM on H100. The patent says so for some embodiments, a secondary paper says
  "each of 132 SMs contains a TMA unit" (AsyncSparse, arXiv 2604.17834 §II), and the NCU unit
  list names `tma` as an SM-level unit (NCU Profiling Guide, unit table). NVIDIA's text never
  states the count.
- [D] Directions supported (PG Table 22; PTX §9.7.10.28.4.1): global → shared::cta,
  global → shared::cluster (any CTA of the cluster, optionally multicast), shared::cta →
  shared::cluster (another CTA's SMEM, i.e. distributed shared memory), shared::cta → global.
  Global → global and shared::cta → shared::cta are not supported (empty cells in PG Tables 22,
  23 and 25).
- [D] It also prefetches into L2 (`cp.async.bulk.prefetch[.tensor]`, PTX §9.7.10.28.4.3 and
  §9.7.10.28.5.5), and on the store direction it can reduce into the destination
  (`cp.reduce.async.bulk[.tensor]`, §9.7.10.28.4.2 and §9.7.10.28.5.4).

**What feeds it.**
- [D] An SM thread issues one instruction per copy. The PTX forms are `cp.async.bulk`
  (contiguous, no descriptor) and `cp.async.bulk.tensor` (1D to 5D, with a 128-byte tensor-map
  descriptor). The SASS opcodes on Hopper are `UBLKCP`, `UBLKPF`, `UBLKRED`, `UTMALDG`,
  `UTMASTG`, `UTMAREDG`, `UTMAPF`, `UTMACCTL` (TMA cache control) and `UTMACMDFLUSH`, with the
  `SYNCS` "Sync Unit" for barriers (CBU, Table 8 "Hopper Instruction Set").
- [D] The `U` prefix is the uniform datapath. The patent: "The scalar nature of the TMAU
  instructions makes Uniform Data Path (UDP) and Uniform Register File (URF) an efficient
  execution venue" (PAT1, "Programming Model for the TMAU").
- [D] Requests enter the TMAU through the SM's memory I/O controller (MIOC) into an internal
  request queue, "processed in first in first out (FIFO) order" in some embodiments (PAT1,
  FIG. 6 text).

**Internal pipeline (patent embodiment, [D] as patent text; [U] whether H100 matches exactly).**
PAT1 FIG. 6 describes the following chain:
1. Request queue 606, holding two request classes: tensor (with a descriptor pointer) and
   non-tensor.
2. Descriptor cache 608, "tagged by the global addresses of the tensor descriptors". It
   prefetches the descriptor of the *next* queued request while the current one is processed.
3. Setup block 610: fetches the descriptor fields, computes per-request parameters, checks
   them, and discards invalid requests with an error. It runs in parallel with the request
   generator.
4. Request generator 616, "the main TMAU engine". It "traverses tensor space by iterating
   multidimensional coordinates, mapping coordinates to addresses, checking out-of-bound
   conditions, computing shared memory addresses, computing global memory addresses, and
   generating requests". Each request is at most "one L2 cache line" in size.
5. A GNIC interface 614 to the memory subsystem, a request-tracking/response-completion circuit
   618, and a GNIC response processor 620.

Non-tensor requests bypass the descriptor cache and the setup block.

**What consumes its output.**
- [D] Load direction: data lands in SMEM. It becomes readable when the mbarrier phase tracking
  it completes (PTX §9.7.10.28.1.2).
- [D] On Hopper the main consumer is `wgmma.mma_async`, which "can source its inputs directly
  from shared memory" (FA3 §2) through matrix descriptors that must match the swizzle layout
  the TMA wrote (PTX §9.7.17.5.1).
- [D] The patent: "the GMMA is a consumer of data that is fed ... by the TMAU ... The GMMA must
  be aware of the bank swizzling and strides" (PAT1, swizzling section).
- [D] Store direction: the destination is global memory via L2, or a peer CTA's SMEM.

**Where the data travels (important for section 5).**
- [D] In the patent, the TMAU attaches the SMEM destination, the swizzle pattern and the
  barrier address to the memory requests: "either sending all the information through the
  memory system with the request and response, or store the information in a tracking table in
  the SM and send the corresponding index". "When data arrives to the destination SM the
  barrier structure is updated accordingly. The TMAU itself is not involved in the barrier
  update" (PAT1, swizzling section and "Synchronization and Transaction Completion").
- [D] Multicast (PAT2): an L2 slice returns one response packet. The L2 request coalescer
  (LRC) builds a multicast response packet, the crossbar multi-drops it to GPCs, a GPC
  arbiter switch fans it out to SMs, and each destination SM looks up the CTA's SMEM base and
  updates its barrier. "an Ack is generated by the destination SM and sent to the source SM"
  (PAT2, FIG. 7-9 text).
- [I] On the load direction, the bytes may never pass through the TMAU's own datapath: the
  TMAU generates requests, and responses are written into SMEM on the SM side using
  information that travelled with the request. This is a patent embodiment. Whether H100's
  response data physically passes through TMAU logic is **[U]**.

## 2. Programming model: what software asks of it

**One-dimensional (contiguous) bulk copy, `cp.async.bulk`** (PTX §9.7.10.28.4.1).
- [D] Operands: `[dstMem], [srcMem], size, [mbar]`, plus an optional `ctaMask` for multicast
  and an optional 64-bit `cache_policy`.
- [D] `size` is a 32-bit byte count, "must be a multiple of 16". Both addresses must be 16-byte
  aligned. Violations are undefined behaviour.
- [D] Completion: global → SMEM signals an mbarrier "complete-tx" with "completeCount argument
  equal to amount of data copied in bytes". SMEM → global uses the per-thread "bulk
  async-group" (`cp.async.bulk.commit_group` / `cp.async.bulk.wait_group[.read] N`).
- [D] Variants added after Hopper (Target ISA notes in the same section):
  - `.ignore_oob`: up to 15 bytes at either end may be out of bounds (PTX 9.2).
  - `.cp_mask`: a 16-bit byte mask applied per 16-byte chunk on stores, sm_100+.
  - `.relaxed.scope.b128` strong-element semantics: sm_90a, sm_100f+.
  - `.multicast::cluster::32b`: sm_107f+.
  - `.report_mechanism`: sm_107f+, see below.

**Tensor copy, `cp.async.bulk.tensor.{1d..5d}`** (PTX §9.7.10.28.5.3).
- [D] Operands: `[dstMem], [tensorMap, tensorCoords], [mbar]`, with optional `im2colInfo`,
  `ctaMask` and `cache_policy`. Coordinates are `.s32`, one per dimension.
- [D] Load modes on sm_90: `.tile` and `.im2col` (3D to 5D). The sm_100-family adds
  `.tile::gather4` (four row indices plus one column on a 2D tensor), `.tile::scatter4`
  (store direction), `.im2col::w`, `.im2col::w::128` and `.cta_group::{1,2}` for CTA pairs.
  sm_107f adds `.override::global_address`, `.override::global_dim[_stride]` and
  `.im2col_no_offs::w`.
- [D] The store direction (`.global.shared::cta`) uses bulk async-group completion. Its
  bounding box must stay inside the tensor (§9.7.10.28.5.1).

**Reductions into the destination, `cp.reduce.async.bulk[.tensor]`** (PTX §9.7.10.28.4.2 and
§9.7.10.28.5.4). This is the only arithmetic NVIDIA has put on the TMA path; the details are in
section 3.

**Prefetch.**
- [D] `cp.async.bulk.prefetch.L2.global [srcMem], size` and the tensor form "may initiate" a
  prefetch into L2 and are "treated as a weak memory operation" (PTX §9.7.10.28.4.3 and
  §9.7.10.28.5.5).
- [D] `prefetch{.const,.param}.tensormap [a]` prefetches the descriptor (PTX `prefetch`
  section). CUTLASS wraps it as `prefetch_tma_descriptor` (CUT
  `include/cute/arch/copy_sm90_desc.hpp:333-339`).

**Barriers, `mbarrier.*`** (PTX §9.7.15.16).
- [D] The mbarrier is an opaque 8-byte-aligned `.b64` object in SMEM. Its state: current
  phase, pending arrival count, expected arrival count, and a **tx-count** of outstanding
  asynchronous transactions. "Starting with the Hopper architecture (sm_9x), mbarrier object
  supports a new count, called tx-count" (§9.7.15.16.6).
- [D] Ranges (Table 43): for `.layout::v0`, expected and pending arrival counts run 1 to
  2^20−1 and tx-count runs −(2^20−1) to 2^20−1. The newer `.layout::v1` keeps tx-count at
  ±(2^20−1), reduces arrival counts to 2^9−1, and adds a per-phase payload report.
- [D] A phase completes when the pending arrivals reach zero **and** the tx-count reaches zero
  (§9.7.15.16.8).
- [D] Typical TMA sequence:
  1. `mbarrier.init [bar], N`.
  2. The issuing thread runs `mbarrier.arrive.expect_tx [bar], bytes` (or `expect_tx` plus a
     separate `arrive`).
  3. The copy is issued with `.mbarrier::complete_tx::bytes`.
  4. Consumers spin or suspend on `mbarrier.try_wait[.parity]`. It "is a potentially blocking
     instruction ... the executing thread may be suspended ... resumes ... when the specified
     phase completes OR before ... following a system-dependent time limit", with an optional
     `timeHint` in ns (§9.7.15.16.19).
- [D] The complete-tx has `.release` semantics at cluster scope (PTX §9.7.10.28.4.1). An
  acquire `try_wait` that returns true makes "All cp.async.bulk asynchronous operations using
  the same mbarrier object ... performed and made visible" (§9.7.15.16.19).
- [D] Remote barriers: `arrive`, `expect_tx` and `complete_tx` work on a `.shared::cluster`
  barrier, but waits only on a local `.shared::cta` one (§9.7.15.16.11). Multicast signals the
  barrier at the same CTA-relative offset in each destination CTA (PTX §9.7.10.28.4.1).
- [D] WP p. 34: "Hopper includes a new command for writing Shared Memory that passes both the
  data to be written and a transaction count. The transaction count is essentially a byte
  count." "New for Hopper is the ability for 'Waiting' threads to sleep until all other threads
  arrive."
- [D] PAT3 abstract: "A hardware synchronization circuit may provide for the synchronization
  primitive to be stored in a cache memory so that barrier operations may be accelerated".

**Proxies and fences.**
- [D] Bulk copies run "in the asynchronous proxy". When generic-proxy SMEM writes (ordinary
  `st.shared`) must be seen by a later TMA store, the program needs `fence.proxy.async`.
  Completion of a bulk op "is followed by an implicit generic-async proxy fence"
  (PTX §9.7.10.28.2). The `wgmma` operations also run in the async proxy (§9.7.17.4).
- [D] After a descriptor is modified in memory: `tensormap.replace` (sm_90a; tiled maps only),
  `tensormap.cp_fenceproxy` (a warp-collective 128-byte SMEM → GMEM copy with release to the
  tensormap proxy), and `fence.proxy.tensormap::generic.acquire` before use (PTX §9.7.10.29,
  §9.7.15.17, `membar/fence` examples; PG §4.13.2.2.2).

**Host side.**
- [D] `cuTensorMapEncodeTiled`, `cuTensorMapEncodeIm2col`, `cuTensorMapEncodeIm2colWide`,
  `cuTensorMapReplaceAddress` and `cuTensorMapSetAllocationClass` (DRV §6.42).
- [D] The map is passed as a `const __grid_constant__` kernel parameter (PG §4.13.2), or lives
  in global or const memory (PTX §5.5.8).

**C++ wrappers.**
- [D] `cuda::memcpy_async` uses TMA only "if the source and destination addresses are 16-byte
  aligned and the size is a multiple of 16 bytes, otherwise it falls back to synchronous
  copies". `cuda::device::memcpy_async_tx` and `cuda::ptx::cp_async_bulk` "always use TMA and
  will result in undefined behavior if the requirements are not met" (PG §4.13.2.1).
- [D] With `memcpy_async_tx` / `cp_async_bulk` the program must call `mbarrier_expect_tx` (or
  `cuda::device::barrier_arrive_tx`) itself (PG §4.13.2.1, example text).
- [D] The `cuda::ptx` namespace exposes each PTX instruction one-to-one: `cp_async_bulk`,
  `cp_async_bulk_tensor`, `cp_reduce_async_bulk`, `mbarrier_try_wait_parity`,
  `fence_proxy_async`, `tensormap_replace_*`, `elect_sync` (PG examples; libcu++ docs).

**Issue discipline.**
- [D] The PG recommends issuing from one *elected* thread (`cuda::ptx::elect_sync`), because
  with `if (threadIdx.x == 0)` "the compiler ... may insert a peeling loop over all active
  threads, which results in warp serialization" (PG §4.13.2.1 note).
- [D] "In general, issuing as few bulk copies with as big a size as possible results in the best
  performance" (PG §4.13.2.1).
- [D] Caveat, verbatim: "Whether the data transfer occurs asynchronously in practice is up to the
  hardware implementation and may change in the future" (PG §4.13.2).

**How users drive it.**
- [D] CUTLASS/CuTe atoms (CUT `include/cute/arch/copy_sm90_tma.hpp`):
  - loads: `SM90_TMA_LOAD_{1..5}D`, `SM90_TMA_LOAD_IM2COL_*`, `SM90_TMA_LOAD_MULTICAST_*`;
  - stores and reductions: `SM90_TMA_STORE_*`, `SM90_TMA_REDUCE_ADD_*` (lines 1278-1431);
  - descriptor-free: `SM90_BULK_COPY_{G2S,S2G}` (1439, 1474);
  - store fences: `tma_store_fence` = `fence.proxy.async.shared::cta` (1214-1217) and
    `tma_store_wait` = `cp.async.bulk.wait_group.read` (1248-1251).
- [D] FlashAttention-3 uses a warp-specialized producer/consumer split. TMA loads Q, K and V;
  the producer warps give registers to the consumers via `setmaxnreg`, "those just issuing TMA
  (for which only a single thread is needed)" (FA3 §2 and §3.1).

## 3. Interfaces and data formats

**Tensor-map descriptor (the programmable part).**
- [D] It is a 128-byte opaque object (PTX §5.5.8; `tensormap.replace ... .b1024`, §9.7.10.29),
  must be 64-byte aligned (DRV), and is 16 quadwords (`CU_TENSOR_MAP_NUM_QWORDS 16`, DRV data
  types).
- [D] The fields that `tensormap.replace` can write are: rank, box_dim[i], global_dim[i],
  global_stride[i], element_stride[i], elemtype, interleave_layout, swizzle_mode,
  swizzle_atomicity, fill_mode and global_address (PTX §9.7.10.29). This is the complete
  device-visible list of what a descriptor expresses for tiled maps.
- [D] Device-side modification works on tiled maps only (PG §4.13.2.2.2 note).

Field limits from `cuTensorMapEncodeTiled` (DRV §6.42), all [D]:

| Field | Constraint |
|---|---|
| rank | 1 to 5; ≥ 3 if interleaved |
| data type (Hopper) | u8, u16, u32, s32, u64, s64, f16, f32, f64, bf16, f32-ftz, tf32, tf32-ftz |
| data type (added, sm_100-family) | `16U4_ALIGN8B`, `16U4_ALIGN16B`, `16U6_ALIGN16B` (FP4/FP6 packed; see below) |
| globalAddress | 16 B aligned (32 B with 32B interleave or the 16U4/16U6_ALIGN16B types) |
| globalDim[i] | 1 to 2^31 elements |
| globalStrides[i] (dims 1..rank−1, bytes) | multiple of 16 (32 with 32B interleave), < 2^40; dim 0 is implicitly contiguous |
| boxDim[i] | 1 to 256 elements; boxDim[0]·elemsize a multiple of 16 B when not interleaved |
| elementStrides[i] | 1 to 8; ignored for dim 0 when not interleaved ("TMA doesn't support the stride for dimension zero") |
| interleave | none, 16B (NC/8HWC8), 32B (NC/16HWC16) |
| swizzle | none, 32B, 64B, 128B; plus `128B_ATOM_32B`, `128B_ATOM_32B_FLIP_8B`, `128B_ATOM_64B` (sm_100+) and 96B (sm_103a/sm_107a) |
| swizzle vs box | box inner dimension in bytes ≤ swizzle span (32/64/128) |
| l2Promotion | none, 64B, 128B, 256B ("the byte granurality at which L2 requests is filled from DRAM") |
| oobFill | zero, or NaN ("NAN_REQUEST_ZERO_FMA"), floating types only |

- [D] im2col maps (DRV): `channelsPerPixel` ≤ 256 and `pixelsPerColumn` ≤ 1024. The box
  corners have signed ranges of ±32768 (3D), [−128, 127] (4D) and [−16, 15] (5D). The im2col
  offsets in the instruction range over [0, 2^16−1] (3D), [0, 2^8−1] (4D) and [0, 2^5−1] (5D)
  (PTX §5.5.4.1).
- [D] Allocation class (newer drivers): `SMALL` = "the safe 4 KiB window", `LARGE` = "the
  128 KiB window", which "enables a wider (128 KiB) OOB address-generation window that improves
  performance" (DRV `cuTensorMapSetAllocationClass`; DRV types for `CUtensorMapAllocClass`).
  The hardware is therefore allowed to generate addresses up to that window past the box when
  it handles out-of-bounds boxes.
- [I] Allocation-class selection probably does nothing on Hopper. The API says "On
  architectures where allocation-class selection has no effect, all three requests succeed",
  and the architectures concerned are not named.

**What the descriptor plus instruction can express (the transformation repertoire).** All [D]
from PTX §5.5 unless noted.
1. *Address generation*: an N-D box walk with per-dimension strides, up to 5 nested loops (PAT1
   FIG. 7B pseudocode), traversal strides 1 to 8 on dims ≥ 1, interleaved channel slices, and
   im2col traversal with filter offsets, halos (`wHalo`) and `wOffset` (the wide modes are
   sm_100+).
2. *Out-of-bounds handling*: elements outside the tensor are filled with zero or a special NaN
   ("OOB-NaN", §5.5.3.3). This is a value substitution on the load path.
3. *SMEM placement (swizzle)*: a permutation of 16-byte chunks within 32/64/128-byte spans.
   The pattern repeats every 256 B, 512 B or 1024 B (base offset formulas in §5.5.7). CuTe
   models these as `Swizzle<B,4,3>`-style XORs of address bits (CUT
   `include/cute/atom/copy_traits_sm90_tma_swizzle.hpp:45-63`).
   - [I] This is a pure address map at 16-byte granularity: no data value changes. On sm_100+
     the "atomicity" sub-modes keep 32 or 64 bytes intact, and the `FLIP_8B` mode swaps 8-byte
     halves on alternate rows.
4. *Sub-byte unpack/pack* (sm_100-family only; §5.5.1.1.1, §9.7.10.28.5.1):
   - `.b4x16_p64` copies 16 packed 4-bit values (8 B) and appends 64 bits of uninitialised
     padding in SMEM.
   - `.b6x16_p32` copies 16 six-bit values (12 B) and appends 32 bits.
   - `.b6p2x16` (store direction) discards 2 pad bits per element and packs the 6-bit values.
   - Constraints: box dim 0 fixed (64 B or 96/128 B by target), first coordinate a multiple of
     128, 32-byte-aligned addresses and strides, limited swizzles, no OOB-NaN.
   - [I] This is the only documented *format* change on the load path. It is layout expansion
     (inserting gaps), not arithmetic.
5. *Data inspection* (sm_107f only; §9.7.10.28.1.3, Table 33):
   - `.mbarrier::report::validity::per_16bytes::{80000000,8000,80,8}` samples one element per
     aligned 16-byte chunk and matches it against a sentinel (−0 in FP32/FP16/FP8/FP4).
   - `per_element::ff` matches each byte (NaN / 0xF).
   - A match issues a "report-on" to a `.layout::v1` mbarrier, so the waiter can tell the
     primary phase from the conditional phase.
   - PG §4.13.2: "On devices of compute capability 10.7, a bulk-asynchronous copy from global to
     shared memory can check the copied data for a sentinel value and report the outcome
     through the shared memory barrier."
6. *Reductions on the store/remote path* (`cp.reduce.async.bulk`, §9.7.10.28.4.2):
   - Directions: shared::cta → shared::cluster (mbarrier completion) and shared::cta → global
     (bulk-group completion). **There is no global → shared reduction.**
   - Operations: `.and .or .xor .add .inc .dec .min .max`.
   - Valid types, shared::cluster destination: add on u32/s32/u64; min/max on u32/s32; inc/dec
     on u32; and/or/xor on b32.
   - Valid types, global destination: add on u32/s32/u64/f32/f64/f16/bf16; min/max on
     u32/s32/u64/s64/f16/bf16; inc/dec on u32; and/or/xor on b32/b64.
   - FP add "rounds to the nearest even". f16/bf16 add requires `.noftz` (subnormals
     preserved).
   - Each element-wise reduction "has individually .relaxed.gpu memory ordering semantics and
     are element-wise atomic" (tensor form, §9.7.10.28.5.4). The bulk form defaults to
     `.relaxed.sys`, and "Source location accesses are .weak".
   - The tensor form takes the element type from the tensor map. The sub-byte types are not
     supported (§9.7.10.28.5.1).
   - The same op set exists for multi-GPU `multimem.cp.reduce.async.bulk` (PTX 9.1, sm_90+).
   - HTG §1.4.1.2: "for writes from shared memory to global memory, it allows specifying
     element wise reduction operations such as add/min/max as well as bitwise and/or".
   - [I] The reduction is applied at the *destination* memory: atomically per element in L2 for
     global destinations, at the remote SMEM for cluster destinations. It is not an ALU inside
     the copy stream that reshapes data for a consumer. The patent describes it only as "store
     with reduction for data copying from shared to global or shared to shared memories"
     (PAT1, "Store and Reduction Requests").
7. What the descriptor **cannot** express:
   - Per-element arithmetic on the load path (no scale, no type conversion, no shift).
   - Data-dependent addressing driven by memory contents. Gather4 uses four row indices
     supplied by the issuing thread.
   - A change of the contiguous dimension (element-granular transpose). FA3 §3.3: "Since the
     TMA load itself cannot change the contiguous dimension, we then need to either (1)
     transpose V in GMEM as a pre-processing step, or (2) do an in-kernel transpose".
   - [D] This conflicts with NCU Triage §3.6.3, which says "TMA can also perform swizzling and
     transposition during the copy". The ISA constraint decides: dim 0 is the contiguous
     dimension and its traversal stride must be 1, so only tile-level reordering through strides
     and 16-byte swizzles is possible.

**Granularity, alignment and size limits.**
- [D] Bulk granularity is 16 B: sizes are multiples of 16, and addresses and strides are
  16-byte aligned (PTX §9.7.10.28; PG Tables 24 and 26).
- [D] The SMEM destination for tensor copies "Must be 128 byte aligned" (PG Table 26). With
  swizzling, the zero-base-offset boundaries are 1024 B (128B swizzle), 512 B (64B) and 256 B
  (32B and 96B) (PTX §5.5.7). The PG example uses `alignas(1024)` for 128B swizzle.
- [D] The box is at most 256 elements per dimension. "even with int64 as the data type, the
  maximum load is 2KB" for a 1D tensor copy (LUO §5.2; DRV boxDim ≤ 256; CuTe asserts
  `smem_box_shape[i] <= 2^8`, CUT `copy_traits_sm90_tma.hpp:1005-1014`).
- [I] A 5D box could exceed SMEM. The whitepaper states "Large blocks of data (up to the shared
  memory capacity)" (WP p. 32).
- [I] Per-phase tx-count bound: one mbarrier phase can track at most 2^20−1 = 1,048,575 bytes
  (PTX Table 43). This is above H100's 227 KB per block, so the bound is never reached on
  Hopper.
- [D] SMEM capacity on H100: 228 KB per SM, at most 227 KB per thread block (1 KB reserved per
  block), selectable carveouts {0, 8, 16, 32, 64, 100, 132, 164, 196, 228} KB, 256 KB combined
  with L1 (HTG §1.4.1.1 and §1.4.2.4).
- [D] Clusters: portable size 8, non-portable 16 on H100 with opt-in (HTG §1.4.1.3).
- [D] The multicast mask is 16 bits; 32 bits only on sm_107f+ (PTX §9.7.10.28.4.1).

**Ordering and completion semantics.**
- [D] "There is no ordering between asynchronous operations within an async-group"
  (§9.7.10.28.1.1). Bulk async-groups complete in commit order.
- [D] For mbarrier completion, consumers see data only once the phase completes. "modifying the
  source memory location or tensor descriptor or reading from the destination memory location
  before the asynchronous operation completes, exhibits undefined behavior" (§9.7.10.28.1).
- [D] The implicit complete-tx "is ordered only with respect to the memory operations performed
  by the same asynchronous instruction, and in particular it does not transitively establish
  ordering with respect to prior instructions from the issuing thread" (PTX §8.9.1.1).
- [D] `cp.async.bulk.wait_group.read N` waits only until sources have been read, so SMEM can be
  reused before the global write is visible (§9.7.10.28.6.2).
- [D] Inside the TMAU the patent says: "the TMAU keeps track of the return data ... dedicated
  counter ... incremented ... decremented ... Once the counter reaches zero ... the TMAU can
  report transaction completion. For efficiency purposes the TMAU may use single counter to
  track a group of multiple back-to-back transactions" (PAT1, after FIG. 7B).
- [I] The patent also says it tracks received packets "in order to support preemption" (PAT1,
  multicast section). The TMAU must therefore be able to account for every in-flight request
  at a context switch.

**Memory-path details relevant to request granularity.**
- [D] Requests to the memory subsystem are at most one L2 cache line (PAT1, FIG. 2 and FIG. 6
  text).
- [D] "L2 cache lines are organized in four 32B sectors. Shared memory is organized in groups of
  8 banks, 4 groups total ... any sector could be mapped to any group, one sector per group. In
  addition, 16B sector halves could be swapped within the sector" (PAT1, swizzling section).
  This is the hardware basis of the 16-byte swizzle atom.
- [D] The CUDA SMEM model has 32 banks, each 32 bits per clock (PG §4.13.2.2.5).
- [I] TMA loads are not cached in L1. LUO §5.1: "TMA access has one fewer inflection point
  compared to regular memory access, suggesting that TMA operations are influenced by L2 cache
  rather than L1 cache".
- [D] The patent says a TMAU has access to SMEM and L1 "by issuing requests to the memory
  subsystem" (PAT1, FIG. 1 text).
- [D] Prefetches "may not handle shared memory/global alignment and process requests at sector
  or cache line granularity" (PAT1, "Prefetch Support").

## 4. Performance facts

Clock context: H100 SXM5 has 132 SMs, HBM3 at 3.35 TB/s (NVIDIA H100 product page) and a
50 MB L2 (WP p. 37). The H800 PCIe used by LUO has 114 SMs, a 1755 MHz maximum clock, HBM2e at
2039 GB/s and a 50 MB L2 (LUO Table 2). Cycle counts below are SM clocks of the stated device.

| Quantity | Value | Conditions | Source | Tag |
|---|---|---|---|---|
| Peak HBM bandwidth, H100 SXM | 3.35 TB/s | datasheet | H100 product page | D |
| Achieved streaming read, H100 SXM (plain loads) | 91–94 % of 3,350 GB/s (die C median 91.2 %) | 4 B width, ILP 1; 1,830 MHz locked | CONC §4.1 | D (measured) |
| TMA achieved GMEM → SMEM throughput | "over 1800GB/s" (of 2039 theoretical) | H800 PCIe; non-tensor, 2D and 3D tensor; ≥ 8–16 KB per copy; 114–456 CTAs; 4 GB moved | LUO §5.2, Fig. 3 | D (measured) |
| TMA 1D-tensor throughput | well below the others; capped by the 2 KB maximum box | same | LUO §5.2 | D (measured) |
| Box-shape effect | at 16 KB per copy, wider x (dim 0) gives higher throughput; larger y/z "significantly reduces throughput", worse with more CTAs | H800 PCIe; shapes 16×16×16, 32×128×1, 64×64×1, 256×16×1, 16×256×1, 4×4×256 | LUO §5.2, Fig. 4 | D (measured) |
| 3D-tensor anomaly | above 8 KB per copy, more CTAs → lower throughput | H800 PCIe | LUO §5.2 | D (measured) |
| TMA latency overhead | ~170 cycles above a plain load at the same level | p-chase incl. issue, expect-tx, arrive and wait; H800 PCIe | LUO §5.1 | D (measured) |
| Same overhead, split by a simulator | 40 cycles common launch + 130 cycles tensor-map setup | calibrated to LUO, not measured | SIMFA §IV.C | I (surrogate) |
| Plain-load latency ladder, H800 PCIe (cycles) | L1 32; SMEM 29; L2 264.5–502; global 656 | p-chase | LUO Table 3 | D |
| Fine-grained L2 latency, H800 PCIe (cycles) | near hit 258.0; far hit 414.1; near miss 555.5; far miss 743.7 | 32 B stride p-chase | LUO Table 4 | D |
| Plain-load latency ladder, H100 SXM5 (ns) | L1 ~17; L2-resident ~145; intermediate ~269 (29–44 MB); HBM ~353 | unloaded, single SM | CONC §4.1 | D (measured) |
| SMEM bandwidth per SM | 127.4–127.9 B/clk/SM (≈ 128 B/clk theoretical) | H800 PCIe | LUO Table 5 | D (measured) |
| L2 throughput (aggregate) | 4472.3 B/clk (FP32), 3942.4 (FP32.v4) | H800 PCIe | LUO Table 5 | D (measured) |
| GMEM throughput (plain v4 loads) | 1861.5 GB/s (91 % of theoretical) | H800 PCIe | LUO Table 5 | D (measured) |
| DSMEM latency | 181 cycles at cluster 2; 184–213 at cluster 16 (local SMEM via DSMEM interface 33) | ld/st, not TMA | LUO §7.1 | D (measured) |
| DSMEM throughput | peak ~3.28 TB/s (cluster 2), 2.78 TB/s (cluster 4); ring pattern | ld/st, not TMA | LUO §7.2 | D (measured) |
| DSMEM vs global | "about 7x" faster block-to-block exchange | NVIDIA claim | WP p. 30 | D |
| GEMM with vs without TMA | ~600 vs ~450 TFLOPS FP16 (n > 7000) | H800 PCIe, CUTLASS-tutorial-based | LUO §5.3 | D (measured) |
| GMEM throughput in an FP8 GEMM | 910 GB/s without TMA → 1.45 TB/s with TMA | H100, Triton, M=128, N=K=4096 | PyTorch blog (pointer) | D (blog) |
| TMA engine request rate | **unknown**; simulator surrogate "cache-lines-per-cycle=2" per SM | | SIMFA Table II | U / I |
| Max in-flight lines per TMA | **unknown**; surrogate "max-inflight-lines=64" per SM (= 8 KiB of 128 B lines) | | SIMFA Table II | U / I |
| Bytes in flight needed per SM to saturate HBM | "on the order of ten kilobytes per SM" | H100 SXM5 | CONC §1 | I (their arithmetic) |
| Same, derived here | 3.35 TB/s ÷ 132 = 25.4 GB/s per SM; × 353 ns ≈ 9.0 KB (unloaded latency; more under load) | | derived from product page + CONC | I |
| Per-SM HBM share in bytes/clock | 25.4 GB/s ÷ 1.83 GHz ≈ 13.9 B/clk/SM (H100 SXM); H800 PCIe: 2039/114/1.755 ≈ 10.2 B/clk/SM | | derived | I |
| Outstanding TMA ops per SM, queue depth, descriptor-cache size | **unknown** | | none found | U |
| TMA fill bandwidth into SMEM per SM | **unknown** (bounded above by the SMEM port, 128 B/clk) | | | U |
| Multicast cost / benefit | ideal L2 traffic 1/cluster_size per SMEM byte (B200 blog); "may have substantially reduced performance" outside sm_90a/sm_100f/... targets | | SemiAnalysis (pointer); PTX §9.7.10.28.5.3 notes | D (blog) / D |
| Async-copy vs TMA, B200 | LDGSTS saturates ~6.6 TB/s at 32 KiB in flight per SM; TMA reaches its peak later and keeps scaling to 128 KiB; TMA latency "greatly increases" beyond ~12 KiB in flight | B200, 1 CTA/SM, 2D boxes 32×8 to 128×128 | SemiAnalysis "Dissecting Nvidia Blackwell" (pointer) | D (blog, not H100) |
| Descriptor transfer overhead (software) | Triton passing descriptors by pointer with 3 extra H2D copies: ~4 ms vs CUTLASS by value ~10 µs, M=1–128 | H100 | PyTorch blog (pointer) | D (blog) |
| Waiting-thread sleep | waiting threads can sleep instead of spinning; the SM "adds hardware to accelerate these asynchronous barrier wait operations" | | WP p. 33–34 | D (no number) |

What the table means for modelling. The TMA is not faster than well-tuned plain loads at the
DRAM level: both reach about 90 % of peak. Its value is that one thread can keep many bytes in
flight without registers or address math. This is [D] in HTG §1.4.1.2 ("Avoids using registers
... Avoids using SM instructions") and in WP p. 33, and NCU Triage §3.6 says the same
("cp.async is element-wise and not as fully asynchronous as TMA"). The latency cost is about
170 cycles per operation [D, LUO], so small copies are expensive relative to their bytes.

## 5. What is fixed, what is configurable, and where a research unit could go

**Fixed in hardware on Hopper** [D unless noted]:
- 16-byte transfer granularity and alignment.
- At most one L2 line per memory request [D patent].
- Box ≤ 256 elements per dimension, rank ≤ 5.
- The element-type list. On sm_90 it has no sub-byte types.
- Four swizzle patterns (none, 32B, 64B, 128B with 16-byte atoms; the atomicity sub-modes need
  sm_100+).
- OOB fill of zero or NaN.
- Interleave of 16B or 32B.
- L2 promotion of none, 64, 128 or 256 B.
- The reduction op/type set on the store path.
- Completion through byte-counting mbarriers or bulk-groups.
- No arithmetic on the load path, no user code inside the engine, no data-dependent addressing.

**Configurable**:
- Per descriptor: the fields listed in section 3.
- Per instruction: coordinates, SMEM destination, barrier, multicast mask, L2 cache policy
  (`createpolicy`), and reduction op.
- Per kernel: cluster shape, pipeline depth (number of SMEM stages and barriers), and which
  warps issue.
- Descriptors can be rewritten on device (`tensormap.replace`, sm_90a), at the cost of a fence
  sequence.

**NVIDIA's own trajectory is the strongest evidence of where additions are plausible** [D,
sections 2-3]. From Hopper to the sm_100/103/107 targets NVIDIA added:
- A sub-byte *unpack/pack* on the fill/drain path (FP4/FP6 to padded containers).
- Byte masks on stores (`.cp_mask`).
- Row gather/scatter (`gather4/scatter4`).
- CTA-pair barrier signalling (`cta_group::2`).
- Base-address and shape overrides per instruction (`override::*`, sm_107f).
- A *data-inspecting* sentinel check reported through the barrier (`report_mechanism`,
  sm_107f).

None of these is arithmetic on values in the load direction. The only arithmetic is
`cp.reduce.async.bulk`, and it acts at the destination of the store/remote-copy direction.

**Three insertion points for a research unit** (for example a per-element precision transform,
such as merging sub-byte bit-slices into 8-bit elements by shift/OR with a constant for missing
low bits, or a per-channel weight scale), and what each must respect:

*A. Request side, inside the TMAU (setup → request generator).* This position decides *what is
fetched*: the number of slices or regions per element group, and their addresses.
- Input: today a request carries only a descriptor pointer, ≤ 5 coordinates (s32), an SMEM
  address, a barrier address and a mask [D]. A unit whose fetch depends on per-channel
  metadata needs that metadata somewhere. It could sit in the descriptor (128 B, cached in the
  descriptor cache [D patent]) or in an extra side table the TMAU reads; the latter has no
  precedent [U]. Per-instruction overrides exist only on sm_107f [D].
- Output: memory requests ≤ 128 B (one L2 line, four 32 B sectors) [D patent], each tagged with
  its SMEM destination and swizzle, or with an index into a tracking table [D patent].
- Rate: to avoid becoming the bottleneck, request generation must keep up with the per-SM
  memory share (≈ 13.9 B/clk/SM from HBM at H100 SXM, more on L2 hits) [I, derived].
  The engine's own request rate is unknown [U]; the simulator surrogate is 2 lines/clk.
- Accounting: the issuing *software* currently declares the byte count with `expect_tx` before
  the data arrives [D]. If the number of fetched or written bytes depends on metadata the issuer
  does not hold, either the unit performs the expect itself or the program must be able to
  compute the count. The tx-count is signed (±(2^20−1)), so a unit could also post corrections
  [I from Table 43; behaviour of negative transients is not documented].
- Ordering: none required between requests of one operation [D].

*B. Fill side, between the L2/crossbar response and the SMEM write.* This is where the existing
stateless transforms live: swizzle by address bits, OOB fill by coordinate, and sub-byte padding
per 16 values [D sections 3-4; patent: the response carries destination address and pattern].
- Data unit: responses arrive in sector/line units (32 B/128 B) in **no guaranteed order**
  within or across operations [D ordering rules; I for arrival order]. A stateless
  per-16-byte-chunk transform fits this model directly.
- A merge of several slices of the same element is a different matter when the slices come from
  different memory regions (different L2 lines, arriving at different times). It needs a
  reassembly buffer keyed by destination, sized by the bytes in flight (≈ 9–10 KB per SM to
  cover HBM latency [I]), plus a rule for when a destination chunk is complete. The TMA has
  no documented reassembly buffer [U]. The alternative is a layout where all slices of a
  16-byte destination chunk are fetched by one request, which makes the transform stateless
  again.
- Back-pressure: the response network is shared, and in the patent design the barrier is updated
  at the destination without the TMAU [D patent]. A fill-side unit therefore must not refuse
  responses for lack of buffer: it reserves before requesting. This matches the memory-path
  harness's credit rule.
- Bandwidth and timing: the SMEM port is 128 B/clk/SM [D measured, LUO], shared with the
  consumer warps and with `wgmma` operand fetch [I]. An expanding transform writes more SMEM
  bytes than it reads (×4 for 2-bit → 8-bit). At the HBM-bound fill rate of ≈ 14 B/clk/SM this
  is 56 B/clk, under half the port [I, derived]. With L2-resident data the port can become the
  limiter.
  - Latency added by a pipelined stage is cheap against the ~650-cycle round trip [I], but the
    stage must sustain one 16-byte chunk per cycle per lane at SM clock (~1.6–1.98 GHz).
- Byte accounting for expanding formats has a precedent. For FP4 copied with
  `16U4_ALIGN16B` (SMEM holds one byte per element), CUTLASS's SM120 collective allocates SMEM as
  `uint8_t` per element but computes `TmaTransactionBytes` with `sizeof_bits<ElementA>` = 4 bits.
  The expected transaction bytes count *source* (packed) bytes, not SMEM bytes
  [I from CUT `include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp:252-264` and
  `include/cutlass/float_subbyte.h:144-147`; not stated by NVIDIA]. A precision-expanding unit
  could follow the same convention.
- Output layout: the consumer dictates it. For 8-bit operands `wgmma` supports only K-major
  SMEM layouts ("The transpose operation is only supported for the wgmma.mma_async variants
  with .f16/.bf16 types", PTX §9.7.17.5.2) [D]. Delivered tiles must use one of the swizzle
  layouts `wgmma` descriptors accept (PTX §9.7.17.5.1) [D].
- This is also where a unit could remove FA3's in-kernel transpose (FA3 §3.3) [I].

*C. Store/remote side (SMEM → GMEM or → peer SMEM).* NVIDIA's arithmetic precedent
(`cp.reduce.async.bulk`) is here, and it is a read-modify-write at the destination with
element-wise relaxed atomics [D]. A unit placed here (for example a requantize-on-store) would
respect the bulk-group completion model. It would not help a *load*-side precision transform.

**What any of the three must respect, summarised:**
- 16-byte granularity.
- ≤ 128 B memory requests.
- No ordering assumption within an operation.
- Completion only when the summed byte count reaches the declared total.
- The async-proxy visibility rules: the consumer may not touch the destination before the phase
  completes, and generic-proxy writes need `fence.proxy.async` before TMA reads them.
- The SMEM bank/swizzle layout the consumer expects.
- The per-SM bandwidth share.
- Correct accounting across preemption [D patent].

The published constraint that is most likely to bind is the last one in the fixed list: no
arithmetic on the load path, so there is no interface to extend. Any such unit is a proposal for
new hardware, and should be stated as such in a study.

## 6. Mapping to our harnesses

The nearest stand-in is the **memory-path** harness (`agentsparse/docs/contracts/harness.md`
§memory-path, v0.4). A unit there "decides what to fetch and transforms what comes back", which
is insertion point A plus B. A purely stateless fill-side transform (B only) could be measured
in the **stream** harness as a valid/ready stage. The per-element arithmetic cell's cost (ASAP7
area/timing) belongs in **replay**.

Differences a projection from the memory-path harness to the TMA must state:

| Aspect | memory-path harness (U280) | TMA on H100 | Consequence for projection |
|---|---|---|---|
| Clock | 300 MHz kernel clock [MP] | SM clock ~1.6–1.98 GHz (CONC §3: 1,830 MHz locked; 1.98 GHz native) | Re-time the unit's critical path in ASAP7 against a ~0.5 ns budget, not 3.3 ns |
| Request unit | AXI bursts of `req_beats` × 32/64 B, up to `MAX_BURST` 16 or 64 beats (harness.md) | ≤ one 128 B L2 line per request, 32 B sectors [D patent] | A harness "request" maps to many TMA memory requests; compare per byte, not per request |
| Memory behind it | one HBM2 pseudo-channel; about 17 outstanding bursts, 86-cycle round trip at 300 MHz ≈ 287 ns [MP] | partitioned 50 MB L2 then HBM3; L2 near/far 258–744 clk [LUO, H800]; HBM ~353 ns unloaded [CONC]; per-SM share 25.4 GB/s [I] | The harness has no cache. State whether the projected workload hits L2 |
| Ordering | responses of one tag in request order; tags may interleave (harness.md) | no ordering within an operation or between operations [D] | A unit that relies on in-order return in the harness needs an added reorder buffer on the TMA, sized by bytes in flight |
| Back-pressure | the unit must not refuse responses; credits (harness.md) | responses written at the destination SM; barrier updated without the TMAU [D patent] | Same rule: good fit |
| Consumer | stream out (`sink`/`drain`/`throttled`), `OUT_W` lanes | SMEM writes (128 B/clk/SM port, shared), consumed after the mbarrier phase by `wgmma`/warps in a swizzled layout [D] | Model the consumer as a 128 B/clk port plus a phase barrier. Completion is per operation, not per beat |
| Control/side data | `cfg_*` plus a host-written side table, 1-cycle read (harness.md) | 128 B descriptor (descriptor cache) plus ≤ 5 coordinates per instruction [D] | Side-table reads per element have no TMA precedent; count them as a new interface |
| Concurrency | one unit on one port | one engine per SM [I], 132 in parallel sharing L2/HBM | Multiply per-unit area and power by 132. Per-unit bandwidth target ≈ 1/132 of device |
| Issue cost | host-started job | ~170 cycles of overhead per operation [D LUO] | Fold the fixed op cost into small transfers |
| Process | FPGA LUTs | TSMC 4N (not in the sources consulted [U]); our proxy is ASAP7 | Area and timing come from the replay/ASAP7 step, not from FPGA resources |

## 7. Projection inputs

| Coefficient | Value | Status / how to obtain |
|---|---|---|
| Bytes per memory request | ≤ 128 B (one L2 line), 32 B sectors | D (patent); confirm with E4 |
| Granularity / alignment | 16 B; SMEM 128 B (1024 B for 128B swizzle) | D |
| Fixed cost per TMA operation | ~170 cycles above plain-load latency (H800) | D measured (LUO); remeasure on H100 SXM (E1) |
| Descriptor setup vs bulk | unknown split (surrogate 40 + 130 cycles) | measure E1 (tensor vs non-tensor at equal bytes) |
| Round-trip latency | L2 145 ns, HBM 353 ns unloaded (H100 SXM, plain loads) | D measured (CONC); TMA version via E1 |
| Per-SM bandwidth share | 25.4 GB/s ≈ 13.9 B/clk at 1.83 GHz (HBM) | I (derived); E3 measures the real per-SM ceiling |
| Bytes in flight to saturate | ≈ 9–10 KB per SM | I; E3 gives the knee |
| Outstanding operations / lines per SM | unknown (surrogate 64 lines) | E2/E3 |
| Request generation rate | unknown (surrogate 2 lines/clk/SM) | E2 with L2-resident data |
| SMEM port rate | 128 B/clk/SM | D measured (LUO) |
| Barrier costs (init, arrive.expect_tx, try_wait wake-up) | unknown | E6 |
| Completion granularity | one mbarrier phase (≤ 2^20−1 bytes) | D |
| Box-shape penalty | dim-0 bytes matter; tall/deep boxes lose throughput | D measured qualitatively (LUO); E4 quantifies |
| Multicast factor | up to 16 CTAs (cluster ≤ 16); L2 traffic ideally 1/cluster | D / blog; E8 |
| Store/reduce throughput | unknown | E9 |
| Software alternative (transform after the copy, on CUDA cores) | unknown for our transforms | E10, the baseline any in-path unit must beat |
| Per-SM area/power of the TMAU | unknown; no public figure | not measurable from software; state as unknown |

## 8. Open questions and how to close them: H100 profiling plan

No experiment below has been run. All are microbenchmarks for an H100 SXM server, written with
`cuda::ptx` wrappers or inline PTX, built and run in a dedicated environment.

Common method for every experiment:
- Lock clocks if permitted, and record `clocks.sm`.
- Use `clock64` within an SM and a calibrated `%globaltimer` across SMs, never differencing
  `clock64` across SMs (as CONC §3 does).
- Flush L2 between HBM-resident runs by streaming a buffer at least 2× the L2 size, and make
  L2-resident runs explicit (footprint < 20 MB, after CONC's ladder).
- Report medians with spread over at least 10 launches.
- Express results in cycles and in ns.
- Pair every TMA point with the plain-load point at the same bytes.
- List TMA-related counters on the actual device with `ncu --query-metrics`; counter names were
  not verified here.

1. **E1. Latency vs bytes per copy.** One CTA, one elected thread, one barrier. Issue a single
   `cp.async.bulk` (1D, no descriptor) of S ∈ {16, 32, 64, 128, 256, 512 B, 1, 2, 4, 8, 16, 32,
   64, 128, 192 KB}, then wait.
   - Repeat with `cp.async.bulk.tensor.2d` of the same bytes (box 256×k), with the descriptor
     (a) warm and prefetched (`prefetch.tensormap`), (b) cold after a fence, and (c) just
     rewritten by `tensormap.replace` + `cp_fenceproxy`.
   - Run once with L2-resident data and once with HBM-resident data.
   - Measures: intercept (fixed op cost, split into bulk vs tensor-map setup and descriptor miss)
     and slope (single-operation fill rate, B/clk). This tests LUO's 170 cycles and SIMFA's
     40/130 split on H100 SXM.
2. **E2. Issue rate and engine request rate.** One SM, data L2-resident. One thread issues N
   back-to-back small copies (16 B, 128 B, 1 KB) to distinct destinations under one barrier
   (summed `expect_tx`). Repeat with 2 and 4 issuing warps.
   - Measures: cycles per issued operation (front-end rate) and, for 128 B copies, L2 lines per
     cycle generated per SM. This is the request-rate coefficient (unknown; surrogate
     2 lines/clk).
3. **E3. Concurrency response (bytes in flight).** All 132 SMs, one CTA each, HBM-resident.
   Sweep outstanding copies Q ∈ {1, 2, 4, …, 64} × size S ∈ {1, 4, 16, 64 KB} under a
   multi-stage barrier ring, plotting aggregate GB/s against bytes in flight per SM. Repeat on
   a single SM with L2-resident data.
   - Measures: the knee (bytes in flight needed), the device plateau, the per-SM ceiling
     independent of HBM, and the outstanding-operation limit if a plateau appears earlier than
     Little's law predicts.
   - Comparison arms at matched bytes in flight: plain `ld.global.v4` + `st.shared` and
     `cp.async` 16 B (CONC's method).
4. **E4. Tile shape and swizzle.** Fixed bytes per operation (4 KB, 16 KB). 2D/3D boxes with
   dim-0 bytes ∈ {16, 32, 64, 128, 256}; swizzle none/32B/64B/128B; element types u8/bf16/f32.
   - Measures: throughput and latency against the number of distinct rows (≈ L2 requests per
     operation), giving the cost per generated request and whether swizzle costs anything.
     Reproduces LUO Fig. 4 on H100 SXM.
5. **E5. Selective fetch.** Same useful bytes fetched as (a) one dense box, (b) a box with
   element strides 2–8, (c) many small 1D bulk copies at scattered 16 B–128 B addresses, and
   (d) a plain-load gather.
   - Measures: cost per *useful* byte when the engine fetches a subset. This bounds a
     request-side "selection" unit (insertion point A).
6. **E6. Barrier overhead.**
   - (a) Cost of `mbarrier.init` + `fence.mbarrier_init`.
   - (b) `arrive.expect_tx` vs a separate `expect_tx` + `arrive`.
   - (c) One barrier tracking k copies vs k barriers.
   - (d) Wake-up latency from completion to waiters for 1, 32, 128 and 256 waiting threads, with
     `try_wait` with/without `timeHint`, parity spin vs suspend. Use `mbarrier.complete_tx` by
     another warp as a controllable completion event.
   - (e) Pipeline-depth sweep, 1–8 stages, against a synthetic consumer delay.
   - Measures: the barrier terms of the projection.
7. **E7. SMEM port contention.** Run a TMA fill stream while consumer warps read SMEM at full
   rate (`ld.shared.v4`, then `wgmma` SS operands), swizzled and unswizzled.
   - Measures: slowdown of fill and consumer. This tells whether a fill-side expanding unit
     competes with the consumer for the 128 B/clk port (insertion point B).
8. **E8. Multicast and clusters.** Cluster sizes 1, 2, 4, 8 and 16 (opt-in). Each CTA loads its
   own copy vs a multicast of one slice per CTA (CuTe's split, CUT
   `copy_traits_sm90_tma.hpp:996-1002`). Also `cp.async.bulk` shared::cta → shared::cluster.
   - Measures: per-CTA latency, aggregate throughput, L2 bytes from NCU, and the cost of
     per-receiver barrier signalling.
9. **E9. Store and reduce path.** `cp.async.bulk[.tensor]` S2G and `cp.reduce.async.bulk` with
   add.f32, add.bf16, min.s32 and or.b32 to global and to shared::cluster, against plain
   `st.global` and `red.global`. Sweep sizes; compare `wait_group.read` with full completion.
   - Measures: throughput of NVIDIA's existing in-path arithmetic. This is the reference rate
     for any arithmetic a research unit adds.
10. **E10. Software alternative to an in-path transform.** The workload is the study's
    transform: a per-element bit-slice merge or a per-channel scale.
    - Fetch slices with TMA into SMEM.
    - Have consumer warps transform them into an 8-bit, K-major, 128B-swizzled tile.
    - Feed `wgmma`.
    - Measures: added cycles per tile, registers, SMEM traffic, and whether the transform hides
      under `wgmma` (as FA3's in-kernel transpose does). This is the baseline a projected
      hardware unit must beat: the "delivered information, not bytes" baseline of the harness
      contract.
11. **E11. Descriptor management at scale.** Many tensor maps, for example one per memory
    region: `cuTensorMapEncodeTiled` host time, device-side encode + fence cost, and the miss
    cost when cycling through more distinct descriptors than the descriptor cache holds.
    - Measures: whether "one descriptor per region" is affordable, and an indirect estimate of
      descriptor-cache capacity (unknown).
12. **E12. L2 promotion and cache policy.** For strided boxes, l2Promotion none/64/128/256 and
    evict-first/evict-last policies; DRAM bytes vs useful bytes from NCU.
    - Measures: the DRAM over-fetch coefficient for sparse or strided request patterns.

Other open questions and where to look:
- Number of TMAUs per SM, queue depth, descriptor-cache size, internal parallelism and area:
  not public. Possible sources are NVIDIA architects (several of PAT1's inventors), later
  NVIDIA patents in the same family (PAT1 continuation US 12,499,052; tensor-map cache patent
  US 2024/0176663), and the Accel-Sim 2.0 TMA model once its source is public (arXiv 2608.22602
  table of features). The Accel-Sim source was not inspected here.
- Whether response data passes through the TMAU on H100: not public. E7 with a fill-side
  bottleneck cannot settle it either. Patents are the only lead.
- Behaviour of negative tx-count transients (posting completion before expectation): allowed
  by the count range but not described. Test only with documented sequences, since misuse is
  undefined behaviour.
- The GTC talks on Hopper TMA were not retrieved. A talk with NVIDIA's own bytes-in-flight
  guidance for TMA would replace the derived 9–10 KB figure.

## 9. Sources

| Key | Source | Contribution | Trust |
|---|---|---|---|
| PTX | NVIDIA, *PTX ISA 9.5*, https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (updated Nov 02 2026): §5.5 Tensors, §8.9.1.1, §9.7.10.28 (async copy, bulk, tensor, reduce, prefetch, completion), §9.7.10.29–30 (tensormap), §9.7.15.4 (fence), §9.7.15.16 (mbarrier), §9.7.15.17, §9.7.17.4–5 (wgmma) | instruction semantics, limits, target ISA notes, what changed after sm_90 | Primary, high |
| DRV | NVIDIA, *CUDA Driver API 13.5*, §6.42 Tensor Map Object Management, https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html; data types page (`CU_TENSOR_MAP_NUM_QWORDS`, alloc class) | descriptor fields and limits, alloc-class window | Primary, high |
| PG | NVIDIA, *CUDA Programming Guide* §4.13 "Asynchronous Data Copies" (numbered 4.11–4.13 across 13.x), https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html | direction/completion tables, alignment tables, wrappers, swizzle explanation, caveats | Primary, high |
| HTG | NVIDIA, *Hopper Tuning Guide 13.5*, https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html | TMA purpose, SMEM capacities, cluster sizes | Primary, high |
| BTG | NVIDIA, *Blackwell Tuning Guide*, https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html | SMEM/cluster on CC 10.0/12.0 | Primary, high |
| WP | NVIDIA, *H100 Tensor Core GPU Architecture* whitepaper V1.02 (copy retrieved from a university mirror, https://www.ece.lsu.edu/koppel/gp/refs/gtc22-whitepaper-hopper.pdf; NVIDIA original at resources.nvidia.com) | TMA/barrier description, DSMEM 7×, L2/HBM | Primary (marketing register), medium-high |
| H100P | NVIDIA H100 product page, https://www.nvidia.com/en-us/data-center/h100/ | 3.35 TB/s, 700 W | Primary, high |
| CBU | NVIDIA, *CUDA Binary Utilities*, §4.3 Table 8 "Hopper Instruction Set", https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html | SASS opcodes UTMA*/UBLK*/SYNCS | Primary, high |
| NCU | NVIDIA, Nsight Compute *Profiling Guide* (unit table) and *Compute Triage Guide* §3.6.3, https://docs.nvidia.com/nsight-compute/ | "dedicated SM engine", alignment summary, transposition claim (conflicts with PTX) | Primary, medium (summary text) |
| PAT1 | US 12,141,082 B2, "Method and apparatus for efficient access to multidimensional data structures and/or other large data blocks", NVIDIA, filed 2022-03-10, https://patents.google.com/patent/US12141082B2/en | TMAU block diagram, descriptor cache, request ≤ 1 L2 line, sector/bank mapping, completion counter, response carries destination, multicast accounting | Primary for design intent; embodiment ≠ product, medium |
| PAT2 | US 2023/0289190 A1, "Programmatically controlled data multicasting across multiple compute engines", https://patents.google.com/patent/US20230289190A1/en | multicast path L2 → LRC → crossbar multidrop → GPC → SMs, acks | Same, medium |
| PAT3 | US 2023/0289242 A1, "Hardware accelerated synchronization with asynchronous transaction support", https://patents.google.com/patent/US20230289242A1/en | transaction barrier in a hardware sync circuit | Same, medium (abstract only read) |
| PAT4 | US 2024/0176663 A1, "Tensor map cache storage", https://patents.google.com/patent/US20240176663A1/en | existence of a tensor-map cache patent | Abstract only, low detail |
| CUT | NVIDIA CUTLASS, commit `af951046cd9cac9301d8e3e90863fd8d7edc9fa9` (2026-11-20): `include/cute/arch/copy_sm90_tma.hpp`, `include/cute/arch/copy_sm90_desc.hpp`, `include/cute/atom/copy_traits_sm90_tma.hpp`, `include/cute/atom/copy_traits_sm90_tma_swizzle.hpp`, `include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`, `include/cutlass/float_subbyte.h` | how production code drives TMA; box asserts; multicast slicing; tx-byte convention for unpacked FP4 | Primary code, high for behaviour of the library |
| LUO | Luo et al., "Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis", arXiv 2501.12084v2 (Sep 2025), H800 PCIe | only peer-reviewed-style TMA latency/throughput numbers; SMEM/L2/DSMEM numbers | Secondary measurement, medium-high; H800 PCIe ≠ H100 SXM |
| CONC | Manjunath & Ramachandra M, "Concurrency Response of Plain Global Loads on the NVIDIA H100", arXiv 2608.15764v1 | H100 SXM5 latency ladder in ns, streaming ceiling, Little's-law framing | Secondary, medium-high (careful method, plain loads only) |
| SIMFA | Zhou et al., "Sim-FA", arXiv 2605.00555v4 | calibrated TMA model parameters (surrogates, not measurements) | Secondary model, low-medium for hardware facts |
| ASYNC-GPU | Pan et al., "Architecting the Next Generation of Asynchronous, Distributed GPUs for the AI Era", arXiv 2608.22602v1 | Accel-Sim 2.0 adds TMA/multicast/DSMEM; barrier polling overhead study | Secondary, medium (pointer for a simulator model) |
| ASPARSE | Liu, Pu, Zhang, "AsyncSparse", arXiv 2604.17834 | "each of 132 SMs contains a TMA unit"; indirect loads TMA cannot do | Secondary, medium |
| FA3 | Shah et al., "FlashAttention-3", arXiv 2407.08608 | warp-specialized TMA usage; "TMA load itself cannot change the contiguous dimension" | Secondary, high for usage |
| PTB | PyTorch blog, "Deep Dive on the Hopper TMA Unit for FP8 GEMMs", https://pytorch.org/blog/hopper-tma-unit/ | Triton/CUTLASS usage, GMEM throughput profile, descriptor-passing overhead | Blog, pointer only |
| SEMI | SemiAnalysis, "Dissecting Nvidia Blackwell", https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor (partly paywalled) | B200 TMA vs LDGSTS vs bytes in flight; multicast traffic | Blog, pointer only; B200 not H100 |
| HARN | `docs/contracts/harness.md` ("Memory-path harness") | memory-path interface and rules used in section 6 | Repository contract |
| MP | `agentsparse/harness/memory_path/CALIBRATION.md` | U280 HBM port: ~17 outstanding bursts, 86-cycle round trip | Measured on the Alveo U280 |

Not found or not read: an NVIDIA GTC talk with TMA performance guidance; the Accel-Sim 2.0 TMA
source; a public figure for TMAU area or power; the full text of PAT3/PAT4. The Blackwell
microbenchmark paper arXiv 2512.02189 was identified but not read for TMA numbers.

---

## Summary (phone-length)

The TMA is a per-SM DMA engine (one per SM: inferred, not stated by NVIDIA). One thread hands
it a copy: a contiguous chunk, or a 1D-5D box described by a 128-byte tensor-map descriptor.
The engine generates memory requests of at most one 128 B L2 line each, and the data lands in
shared memory in an optional 16-byte-granular swizzle. Completion is a byte count on an mbarrier
in shared memory; consumers wait on the barrier phase. Nothing is ordered inside a copy.
Everything is 16-byte granular, with boxes of at most 256 elements per dimension.

On the load path the TMA does address generation, out-of-bounds zero/NaN fill and swizzle, and
on Blackwell-family parts also sub-byte unpacking and a sentinel check. It does no arithmetic.
The only arithmetic NVIDIA put on this engine is `cp.reduce.async.bulk`: add/min/max/inc/dec/
and/or/xor on 32/64-bit integers and f16/bf16/f32/f64, applied at the destination of
shared → global or shared → peer-shared copies as element-wise relaxed atomics.

Measured (H800 PCIe): above 1.8 TB/s of 2.04 for large copies; wide boxes beat tall ones; each
operation costs about 170 cycles more than a plain load. On H100 SXM, plain loads reach about
91 % of 3.35 TB/s, and HBM latency is about 353 ns. Each SM's share is about 25 GB/s
(≈ 14 B/clk), so about 9–10 KB must be in flight per SM. The SMEM port is 128 B/clk/SM. Queue
depth, request rate, descriptor-cache size and area are unknown.

A research transform fits most naturally on the fill side if it is stateless per 16-byte chunk.
A cross-region slice merge needs a reorder buffer the TMA does not have. Byte accounting can
count source bytes, as CUTLASS does for unpacked FP4. The output must be a K-major, swizzled
8-bit tile for `wgmma`.

The memory-path harness is the right stand-in. A projection must restate for the TMA: clock
(~1.8 GHz vs 300 MHz), request size, no ordering, L2 in front of HBM, 132 engines in parallel,
and per-operation fixed cost. Twelve H100 microbenchmarks (section 8) would turn the unknowns
into coefficients.
