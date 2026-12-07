# Landing spot: Intel Data Streaming Accelerator (DSA)

Profile compiled 2026-11-20 from public sources only.
Sibling engines (IAA, QAT, I/OAT) are in the Appendix. A half-page summary closes the file.

**Labels.** **[D]** documented in a primary source; **[D-ex]** documented, but only as an
example value in vendor documentation (device not identified); **[M]** measured and published
by a third party (conditions given); **[F]** read off a published figure (about ±20 %);
**[I]** inferred from code, from behaviour, or by arithmetic shown in the text; **[U]** unknown.
Source keys `[S#]` are listed in section 9. Spec citations are to revision 3.0 [S1] unless
another revision is named, as section (§) and page (p.).

---

## 1. What it is and where it sits

- **Block-level position.** DSA is an on-die memory-to-memory engine. Each instance appears to
  software as a PCIe Root Complex Integrated Endpoint behind an IOMMU (DMA remapping unit).
  Requests from cores arrive on the I/O fabric interface; reads, writes and address
  translations go upstream on that same interface [D, S1 §3 p.23]. It has no data port to a
  consumer. It reads from memory or MMIO and writes to memory or MMIO [D, S1 §2.2.2
  Table 2-1 p.21]. Its data stays coherent with the cores: reads
  go through the host fabric, and writes can be steered into the LLC or to memory (§3).
- **Internal blocks.** These are the work queues (WQs), the group arbiters, the engines
  ("processing engines", PEs), a batch processing unit and a work-descriptor processing unit.
  The work-descriptor unit has stages that read memory, perform the operation, generate output
  data and write output, completion records and interrupts. There is also an address
  translation cache (ATC) and a memory read/write interface [D, S1 §3 Fig. 3-1 p.24]. Read
  latency is hidden by a pool of **read buffers** that are allocated to engines [D, S1 §4.3
  p.48].
- **What feeds it.** Software writes 64-byte descriptors to MMIO portals:
  - `MOVDIR64B` to a dedicated WQ: a posted, non-torn 64-byte write.
  - `ENQCMD` or `ENQCMDS` to a shared WQ: a PCIe Deferrable Memory Write, which returns
    Success or Retry in `EFLAGS.ZF`.

  Each portal sits on its own 4 KB page [D, S1 §3.3, §9.3 p.225]. Data arrives as reads from
  host memory, CXL memory, MMIO or peer devices [D, S1 §2.1 p.19-20, §4.5 p.49].
- **What consumes its output.** Destination buffers in memory or MMIO, plus a 32-byte
  completion record that is always written into the cache hierarchy. An MSI-X or IMS
  interrupt is optional [D, S1 §3.6-3.7, §3.10 p.28-34].
- **Instances and products.**
  - Between one and four DSA devices exist per socket, depending on the processor SKU [D, S7
    §3.1.1 p.14].
  - DSA "version 1.0" is on 4th and 5th Gen Xeon (Sapphire Rapids and Emerald Rapids) [D, S8
    §3.2.3; S12 §2]. "DSA 2.0" is on Xeon 6 [D-secondary, S12 §2 citing an Intel product brief
    not consulted here].
  - Linux matches PCI IDs `8086:0b25` ("DSA ver 1.0 platforms"), `8086:11fb` (GNR-D) and
    `8086:1212` (DMR) [D, S9 `drivers/dma/idxd/init.c:69-76`, `include/linux/pci_ids.h:2729,2743-2744`].
  - The driver knows device versions 0x100, 0x200 and 0x300 [D, S9 `registers.h:16-18`]. DSA 3.0
    (spec rev 3.0, June 2025) is probably the Diamond Rapids part **[I]**: no primary source
    consulted states that mapping.
  - The 3.0 spec's cover says it "covers products still in the design phase" [D, S1 cover].
- **Lineage.** I/OAT (QuickData) became the on-die CBDMA engine, which was succeeded by DSA in
  Sapphire Rapids [D, S11 §2-3.1]. See the Appendix.

## 2. Programming model and operations

Software builds a descriptor in memory, submits it to a WQ portal, and detects completion. It
can do that in one of these ways [D, S1 §3.6 p.29]:
- poll the status byte of the completion record;
- use `UMONITOR`/`UMWAIT` on the completion record;
- take an interrupt;
- set a Fence in a batch;
- wait for the completion of the Batch descriptor;
- issue Drain.

The device is **stateless per client**: everything needed is in the descriptor, or in memory
the descriptor points to [D, S1 §2.2.1 p.20, §3.2 p.24].

Operation table. The opcode is byte 7 of the descriptor [D, S1 §8.1.2 Table 8-2 p.94]. The
"Rev" column gives the first spec revision that lists the operation [D, S6/S3/S1 opcode tables].

| Op | Name | What it does | Notable constraints | Rev |
|---|---|---|---|---|
| 0x00 | No-op | Signals completion only | can Fence in a batch | 1.0 |
| 0x01 | Batch | Points to an array of 64 B work descriptors (64 B-aligned list) | count ≥2, or ≥1 if GENCAP.Batch1; ≤ WQ max batch; no nesting; PASID/Priv of the batch apply to all | 1.0 |
| 0x02 | Drain | Waits for earlier descriptors (same PASID on an SWQ, all on a DWQ); up to 2 explicit readback addresses | not in a batch | 1.0 |
| 0x03 | Memory Move | Copies src to dst | no alignment requirement; overlap allowed only if GENCAP.Overlapping Copy (copy direction reported in Result) | 1.0 |
| 0x04 | Fill | Writes an 8 B (or 16 B if Fill16) pattern | no alignment requirement | 1.0 (16 B: 2.0) |
| 0x05 | Compare | Compares two buffers; Result 0/1, offset of the first difference in Bytes Completed | completion record required | 1.0 |
| 0x06 | Compare Pattern | Compares a buffer with an 8 B pattern | reported offset is "no greater than" the first difference | 1.0 |
| 0x07 | Create Delta Record | Writes 10 B deltas (2 B offset + 8 B data) between src1 and src2 | src1, src2 and size 8 B-aligned; **max 512 KB** (16-bit offset in 8 B units); bounded record size, Result=2 on overflow | 1.0 |
| 0x08 | Apply Delta Record | Applies a delta record to dst | offsets must ascend, else error 0x07/0x08 | 1.0 |
| 0x09 | Memory Copy with Dualcast | Copies src to two destinations | bits 11:0 of the two destinations must be equal | 1.0 |
| 0x0A | Translation Fetch | Prefetches IOMMU translations (ATS) over a region, optional stride ≥4 KB | no data movement | 2.0 |
| 0x10 | CRC Generation | CRC32 (or CRC64 if GENCAP.CRC64), seed inline or from memory | result in the completion record; resumable with the partial CRC | 1.0 (CRC64: 2.0) |
| 0x11 | Copy with CRC Generation | Copy plus CRC | no overlap | 1.0 |
| 0x12-0x15 | DIF Check / Insert / Strip / Update | T10 DIF on 512, 520, 4096 or 4104 B blocks, 8 B DIF per block | sizes in multiples of the block (+8) | 1.0 |
| 0x17 | DIX Generate | Writes only the 8 B DIF per block to dst | dst 8 B-aligned | 2.0 |
| **0x18** | **Type Conversion** | Element-wise conversion IData to OData: all integer pairs, or FP pairs from DSACAP1 (FP8 E5M2/E4M3, FP16, BF16, FP32, FP64), rounding RNE/RD/RU/RTZ, saturate, DAZ/FTZ, negate | natural alignment; int to int or fp to fp only; size = Element Count × elem size ≤ WQ max transfer | **3.0** |
| **0x19** | **Reduce** | Element-wise op on src1 and src2 (Add, And, Or, Xor, Min, Max) with optional type conversion | as above | **3.0** |
| **0x1A** | **Reduce with Dualcast** | Reduce, written to two destinations | dst bits 11:0 equal | **3.0** |
| **0x1B** | **Gather Reduce** | Reduces N vectors listed by an SGL into one output vector | block ≤ DSACAP0 max Gather Reduce block; restarts from the beginning on a fault | **3.0** |
| **0x1C** | **Gather Copy** | Copies the SGL-listed source blocks into contiguous dst | Transfer Size = SGL Size × Element Count × elem size; no alignment requirement | **3.0** |
| **0x1D** | **Scatter Copy** | Copies contiguous src to SGL-listed destinations | as above | **3.0** |
| **0x1E** | **Scatter Fill** | Writes an 8 B pattern to SGL-listed destinations | as above | **3.0** |
| 0x20 | Cache Flush | Evicts lines in a range from all CPU cache levels | write-back form removed in 2.0 | 1.0 |
| 0x21 | Update Window | Atomically changes an inter-domain memory window | not in a batch; implicit drain | 2.0 |
| 0x23-0x26 | Inter-Domain Copy / Fill / Compare / Compare Pattern | Same operations across PASIDs, through the Inter-Domain Permissions Table (IDPT) | needs PASID; inter-domain cache flush (0x27) was removed in 2.1 | 2.0 |

Sources: S1 §8.3.1-8.3.31 p.111-158, §8.1.10-8.1.14 p.101-106, DSACAP0-2 §9.2.30-9.2.32
p.222-224; revision history S1 p.12-13.

Points that matter for this framework:

- **Scatter-gather list (SGL) formats** [D, S1 §8.1.14 Table 8-9 p.105]:
  - 1: 64-bit byte offset, so `addr = Base + entry`.
  - 2: 32-bit index, so `addr = Base + entry × Element Count × elem size`.
  - 3: 64-bit index, same formula.

  An SGL of format 2 or 3 is exactly "a host-supplied list of block indices, each block a
  fixed size". The SGL entry count is bounded per WQ (`WQ Maximum SGL Size`) and by
  `2^DSACAP0[3:0]` [D, S1 §9.2.30 p.222; S9 `registers.h:366-391` `max_sgl_shift`].
- **Typed compute.** Status can be set to "Success with false predicate" when a numeric
  exception occurs (Check Result flag). The Result byte reports U, O, D and I flags [D, S1
  §8.2.2 Tables 8-11 and 8-12 p.107-108]. There is no per-block scale factor: a conversion is
  element-wise only. FP8 data cannot be dequantised with a scale in one DSA op [I, from the
  field list in S1 §8.1.10-8.1.12].
- **Gather Copy does not convert.** It has a single Data Type field and no OData Type field
  [D, S1 §8.3.23 descriptor diagram p.146]. A gather plus a type conversion therefore takes
  two descriptors, fenced in a batch, with an intermediate buffer [I].
- **Upstream Linux support is partial.**
  - The uapi header enumerates opcodes only up to 0x20 and has none of the 3.0 compute or SGL
    opcodes [D, S9 `include/uapi/linux/idxd.h:63-81`].
  - The kernel does read the DSACAP0-2 capability registers and exposes them as `dsacaps`
    for version-3 devices [D, S9 `registers.h:589-610`, `sysfs.c:1716-1770`].
  - The in-kernel dmaengine uses only Memory Move and No-op [D, S9 `drivers/dma/idxd/dma.c:100,126,228-235`].
  - So user space must hand-encode 3.0 descriptors [I].
- **Software stack.**
  - `accel-config` / `libaccel-config` configures the device [D, S10].
  - Intel DML was archived on 2025-03-27 [D, S14 GitHub repository metadata].
  - DTO (`LD_PRELOAD` transparent offload of memcpy, memmove, memset and memcmp) is maintained.
    Its default minimum size for offload is **65,536 B** (`DTO_MIN_BYTES`) and it can split a
    call between CPU and DSA [D, S13 README:15-21,57-59].
- **Unprivileged user-space submission is restricted on current Linux.**
  - Mapping a portal (`mmap`) needs `CAP_SYS_RAWIO`, and the `write()` path refuses Batch
    descriptors on version-1 devices. Both are because of advisory INTEL-SA-01084 [D, S9
    `init.c:51`, `cdev.c:407,448-451`, `sysfs.c:1210-1216`; S7 §4.1.2 p.24].
  - **Any user-level experiment must therefore run with that capability or use the `write()`
    path** [I].

## 3. Interfaces, data formats and limits

- **Descriptor.** 64 B. Common fields, by byte offset [D, S1 §8.1 p.93]:
  - 0-3: PASID (20 bits) and Priv. These are trusted fields, filled by `ENQCMD`, or by the
    WQ configuration for a DWQ.
  - 4-6: flags (24 bits).
  - 7: opcode.
  - 8: completion record address.
  - 16: source address.
  - 24: destination address.
  - 32: transfer size (32 bits; nonzero).
  - 36: completion interrupt handle.
  - 40-63: operation-specific fields.
- **Flags that set semantics** [D, S1 §8.1.3 Table 8-3 p.95-99]:
  - Fence (in a batch only).
  - Block On Fault.
  - Completion Record Address Valid and Request Completion Record.
  - Request Completion Interrupt.
  - Check Result.
  - Strict Ordering.
  - Cache Control 1/2/3.
  - TC selectors per address.
- **Cache placement hints** [D, S1 §8.1.3.1 Table 8-4 p.99-100]:
  - `000`: write to memory, evicting cached copies.
  - `001`: write to cache (allocate).
  - `010` / `011`: durable write with destination readback / write to cache with readback.
  - `100`: durable write.
  - `110`: write to memory with readback.

  These are hints: they may be ignored, and their effect is "not guaranteed" [D, S1 §3.10 p.34].
  Completion records always go to cache [D, S1 §2.2.1 p.20].
- **Granularity and alignment.**
  - Most operations have no alignment requirement [D, S1 §8.1.5-8.1.7 p.100].
  - If the source address and size are not both 64 B-aligned, the device may read extra data,
    "for example … in aligned 32-byte chunks", and discard it [D, S1 §8.1.5 p.100].
  - Typed operations need natural alignment.
  - Delta operations need 8 B alignment.
  - A DSA completion record is 32 B and 32 B-aligned [D, S1 §8.2 p.107]. An IAA completion
    record is 64 B-aligned [D, S9 `init.c` driver data `.align = 64`].
- **Limits** (capability registers; the values are implementation-specific):

  | Limit | Encoding | Example value in vendor docs |
  |---|---|---|
  | Max transfer size | `2^GENCAP[20:16]`, per WQ ≤ device | **2,147,483,648 B** [D-ex, S10 `accel-config-list.txt:44`] |
  | Max batch size | `2^GENCAP[24:21]` | **512** [D-ex, S10 :43]; Intel's `net_profile.conf` configures 1024 per WQ [D, S10 `contrib/configs/net_profile.conf:16`], so ≥1024 on the device it targets [I] |
  | WQs / engines / groups | WQCAP, ENGCAP, GRPCAP | 8 / 4 / 4 [D-ex, S10 :33-35]; SPR "8 WQs, 4 engines" [M, S11 Table 2] |
  | Total WQ entries | WQCAP[15:0] | 64 [D-ex, S10 :36] |
  | Read buffers | GRPCAP[15:8] | 64 [D-ex, S10 :42]; 74 is only a worked example in the spec [S1 §4.3 p.48] |
  | Work and batch descriptors in progress per engine | ENGCAP[15:8], [23:16] | **[U]** for any shipping part |
  | Max SGL entries, max Gather Reduce block | DSACAP0[3:0], [7:4] | **[U]** (3.0 parts) |

  Sources: S1 §9.2.2-9.2.5, §9.2.30 p.168-174, 222.
- **Work queues** [D, S1 §3.3 p.24-26; §9.3 Table 9-11 p.225]:
  - **Dedicated WQ.** Software must track occupancy; a descriptor that overflows is dropped
    and the drop is logged in SWERROR.
  - **Shared WQ.** Uses DMWr. Limited portals accept work below a threshold, unlimited portals
    accept until the queue is full; there are four portals per WQ.
  - The PASID is required for a shared WQ.
  - `ENQCMD` round trip is about **200-250 ns on 4th Gen Xeon**, and this limits the
    submission rate to a shared WQ [D, S7 Table 3-1 p.18].
- **Groups and QoS** [D, S1 §3.4 p.26-28, §4 p.47-50]:
  - A group holds WQs and engines; any engine in a group serves any WQ in it.
  - WQ priority is 1-15, with weighted round-robin dispatch: priority 6 versus 2 gives 3:1.
  - Each group has two traffic classes, TC-A and TC-B, chosen per address by flags.
  - Read Buffers Reserved / Allowed set the read bandwidth per group. Allowed must be ≥4 ×
    the group's engine count.
  - A Global Read Buffer Limit and dedicated TCs are used for "low bandwidth memory such as
    CXL-attached memory" [D, S1 §4.5 p.49].
  - Rev 3.0 adds per-group read and write bandwidth limits [D, S1 §4.6 p.50].
  - On 1st-gen DSA (4th and 5th Gen Xeon), DMA traffic can use only one virtual channel other
    than VC0, so TC0 must be avoided [D, S8 §3.2.3 p.18].
- **Ordering** [D, S1 §3.9 p.32-33; Table 8-3]:
  - Descriptors may run in any order.
  - Write order is guaranteed only for one engine in the group, the same WQ and portal, all
    batch or all non-batch descriptors, and the same destination TC. Even then, reads of a
    later descriptor may pass writes of an earlier one.
  - Inside a batch, order holds only with Fence.
  - Within one descriptor, writes may become visible out of order unless Strict Ordering is
    set.
  - The completion record is ordered after the data writes when the descriptor completes fully
    or uses the same TC.
- **Address translation and page faults** [D, S1 §3.13 p.35-37; §8.2 p.107-110]:
  - Translation uses PCIe ATS/PRS and the on-device ATC; the PASID is per descriptor (shared
    WQ) or per WQ (dedicated WQ).
  - **Block On Fault = 0:** a fault ends the descriptor with a partial completion. Status 0x03
    is written together with Bytes Completed, the fault address (bits 11:0 may read as 0) and
    an operand id. Software touches the page and resubmits the remainder; each operation
    defines how to resume (S1 §8.3.x, S7 Ch. 9).
  - **Block On Fault = 1:** the device issues a PRS request and waits; descriptors behind it
    may also block.
  - Device page faults are "relatively expensive, higher than the cost of servicing CPU page
    faults" [D, S1 §3.13.2 p.36]. **No number is published [U].**
  - Intel recommends write-touching destination and completion buffers before submission [D,
    ibid.].
  - With ATS disabled, write faults are not reported [D, S1 §3.13.1 p.36].
- **Completion record** [D, S1 §8.2 p.107-110]:
  - 32 B, with status at byte 0 (never written as 0), Result, Fault Info, Bytes Completed (32
    bits), Fault Address, Invalid Flags and operation-specific fields such as the CRC value,
    the delta record size and SGL Completed.
  - Completion status codes are in S1 §5.8.1 and mirrored in S9 `idxd.h:106-136`.

## 4. Performance facts

All of these are on Sapphire Rapids-class DSA 1.0 unless stated otherwise. No published
measurement of DSA 2.0 or 3.0 operations was found **[U]**.

| Quantity | Value | Conditions | Source | Label |
|---|---|---|---|---|
| Single-device copy ceiling | **~30 GB/s** | memmove; sync 256 KB at batch 64, or async 4 KB at batch 4; "inherent I/O fabric limit" | S11 §4.2 | M |
| Single-device copy, large | **29 GiB/s** steady, any src/dst (DRAM or HBM) | Xeon Max 9468, SNC4, 1 GiB transfer within a socket, DML async | S12 §4.2.1 | M |
| One DSA vs one core (glibc memcpy) | 1.73-2.96× | same | S12 §4.2.1 | M |
| Several devices, DRAM | 2 DSAs ≈48 GiB/s; flat beyond (DRAM ≈65 GiB/s theoretical per SNC pair) | same | S12 §4.2.1, §4.2.2 | M |
| Several devices, HBM to HBM | up to **101 GiB/s** with 4 DSAs | same | S12 §4.2.1 | M |
| Several devices, SPR DRAM | linear with count; beyond 64 KB, 70 GB/s (3 DSAs) and 90 GB/s (4 DSAs), attributed to "leaky DMA" overflowing the LLC's DDIO ways | async, Fig. 10 | S11 §4.3 | M |
| DSA vs CBDMA (ICX) | ≈2.1× average throughput | one PE vs one channel | S11 §4.2 | M |
| Sync round trip per descriptor, ≤4 KB | **≈1.1-1.3 µs** (≈0.2 GB/s at 256 B, ≈0.8 GB/s at 1 KB, ≈3.5 GB/s at 4 KB) | memmove, batch 1, sync, local DRAM | S11 Fig. 3, Fig. 6a | F |
| Sync latency at 1 MB | ≈50 µs (≈21 GB/s) | same | S11 Fig. 6a | F |
| Rate of small descriptors per PE | ≈5 GB/s at 256 B, i.e. **≈20 M descriptors/s per PE**; ≈16 GB/s (≈60 M/s) with 4 PEs | async, batch 64, one WQ | S11 Fig. 7 | F/I |
| 1 KB descriptors and PEs | ≈16 GB/s (1 PE) up to ≈25 GB/s (4 PEs) | async, batch 16-64 | S11 Fig. 7 | F |
| Throughput break-even against the CPU | sync **~4 KB**; async (batch 1) **~256 B** | memmove | S11 §4.2, Fig. 2 | M |
| Latency break-even | between ~4 KB and ~10 KB | sync, batch 1 | S11 Fig. 6a | M |
| Guidance thresholds | offload ≥4 KB sync, ≥128 B async; below 4 KB use the core "if cache pollution is acceptable" | Guidelines G2, G4 | S11 §6.1-6.2 | M |
| Vendor default for transparent offload | **64 KiB** | DTO `DTO_MIN_BYTES` (auto-tunes at runtime) | S13 | D |
| Shared WQ submission cost | **~200-250 ns** per `ENQCMD` round trip | 4th Gen Xeon | S7 Table 3-1 | D |
| Shared WQ vs dedicated WQ | shared WQ with batch n ≈ n cores submitting; a dedicated WQ reaches peak without batching; a single shared WQ is weaker from 1 to 8 KB | async | S11 §4.2, Fig. 9 | M |
| WQ depth | ~32 entries per WQ gives near-maximum throughput | async | S11 G6 | M |
| Sync batch | 4-8 descriptors per batch is best | sync | S11 G1 | M |
| Read buffers for peak | a group reaches peak bandwidth "with 48 or more read buffers" at idle | 1st gen | S8 §3.2.2 p.18 | D |
| Page size | huge pages make "nearly no" difference | memmove | S11 Fig. 8 | M |
| Remote socket | "nearly full performance" | memmove | S11 Fig. 6a | M |
| CXL memory (FPGA type-3 prototype) | lower than DRAM; CXL as source and DRAM as destination beats the reverse (CXL writes slower) | Agilex-I dev kit, 16 GB DDR4 | S11 Fig. 6b | M |
| Interference with cores | 1 DSA keeps 29 GiB/s against 6 AVX-512 streaming threads and takes that bandwidth from them; 2 DSAs fall from 48 to 39 GiB/s | Xeon Max, DRAM | S12 §4.2.2 | M |
| Core time while waiting | at ≥4 KB most core cycles are spent in `UMWAIT`; with batching, at all sizes | | S11 Fig. 11 | M |
| Cache pollution | 4 software memcpy processes (4 KB) raised X-Mem latency 43 % at a 4 MB working set; DSA background shows "almost no" LLC occupancy (reads do not allocate; writes confined to the DDIO ways) | 4 DSA groups, batch 128, 4 KB | S11 §4.4, Fig. 12-13 | M |
| Engine clock, datapath width, pipeline depth, area, power | none published | | | **U** |

Two cautions on these figures:
- **Figure 5 of S11** reports "latency per 4 KB offload" of ≈18-22 µs at batch 1 [F].
  This appears inconsistent with the same paper's Figure 3, which implies ≈1.2 µs
  per 4 KB at batch 1. Do not take a coefficient from Figure 5 without the authors' harness
  (`intel/dsa-perf-micros`) [I].
- **Read-buffer arithmetic** [I]: 48 buffers covering ~30 GB/s means ~1.6 ns of bandwidth per
  buffer. If one buffer held 64 B, the latency hidden would be ≈100 ns, close to an idle
  DRAM read. The buffer size is **[U]**, so this is a plausibility check only.

## 5. What is fixed, what is configurable, and where a research unit could go

**Fixed** (silicon):
- the operation set (OPCAP);
- the datapath of each operation;
- the descriptor and completion formats;
- the size limits from the capability registers;
- the number of engines, WQ entries and read buffers;
- the I/O fabric ceiling (~30 GB/s per device on SPR).

**Configurable** (by administrator or software):
- grouping of WQs and engines; WQ mode, size, priority, threshold, maximum transfer, batch and
  SGL sizes, and allowed operations (OPCFG, rev ≥2.0);
- read buffers reserved and allowed; global read buffer limit; traffic classes; bandwidth
  limits (rev 3.0); descriptors-in-progress limits;
- per descriptor: cache placement, strict ordering, block-on-fault, fences, completion mode.

[D, S1 §3-4, §9.2.24.]

Three plausible placements for a unit that **transforms or selects data in motion**. All are
**[I]**: Intel publishes no extension interface, so these are architectural readings.

1. **A new operation inside the work-descriptor unit.** The unit sits between the
   "read source" and "write destination" stages, like Type Conversion. Opcodes 0x27-0xFF are
   reserved [D, S1 Table 8-2]. Examples that DSA 3.0 lacks:
   - a gather with conversion (Gather Copy has no OData Type);
   - dequantisation with block scales;
   - a data-dependent selection, where the device decides from the data which blocks to keep
     (for example top-k or a threshold); today the selection must arrive as a precomputed SGL;
   - decompress-then-select, which is IAA territory (Appendix A).

   What such an operation must respect:
   - **(a) Statelessness.** All parameters fit in bytes 40-63 of the descriptor, or in
     memory-resident tables addressed from it, as the SGL is. Per-job state between
     descriptors is not kept (IAA's AECS is the counterexample, in memory).
   - **(b) Restartability.** On a page fault without block-on-fault, the operation must stop
     at a reportable boundary (Bytes Completed, SGL Completed) from which software can resume.
     Gather Reduce is the only operation allowed to "restart from the beginning" [D, S1
     §8.3.22]. A transform whose output is not aligned to its input (compression, variable
     selection) needs a resumable record.
   - **(c) Ordering.** Destination writes may be unordered. The completion record must follow
     all data writes. A selection whose output length is data-dependent must report it in the
     completion record (as Create Delta Record does with Delta Record Size).
   - **(d) Rate.** To be invisible it must sustain the device ceiling, ≈30 GB/s, which is
     ≈469 M 64-byte lines per second, one line per ≈2.1 ns [I, arithmetic]. At an assumed
     engine clock *f* that is 30 GB/s ÷ *f* bytes per cycle; for example 30 B/cycle at
     1 GHz. *f* is **[U]**.
   - **(e) Errors.** The unit must report within the status and Result byte conventions
     (numeric flags as in Table 8-11).
2. **A selection of what is fetched (Gather Copy as the host's own form).** Software computes
   the index list (the SGL, format 2 or 3) and DSA fetches fixed-size blocks into a contiguous
   buffer. A study that projects "select then fetch" onto DSA has to price:
   - one descriptor;
   - an SGL read of 4 or 8 B per block;
   - a block read of Element Count × elem size per entry;
   - the per-SGL-entry request cost **[U]**.

   On DSA 1.0/2.0 the only way is one Memory Move per block in a batch. That is priced by the
   rate of small descriptors (≈20 M/s per PE at 256 B [F]) and capped by the maximum batch
   size [I].
3. **A pre- or post-stage outside DSA.** For example a core or a near-memory unit that builds
   the SGL, with DSA moving the data. This is a placement in the software pipeline, not in
   silicon. It is useful as the baseline a hardware unit must beat.

## 6. Mapping to our harnesses

| Harness | What it stands for at DSA | Differences a projection must state |
|---|---|---|
| **memory-path** (request/response, tags, AXI to U280 HBM) | **closest.** DSA is a unit that issues reads, transforms the returned lines and writes them out. The example unit `mp_index_gather` (host list of block indices, fixed-size blocks) is functionally **Gather Copy with SGL format 2** [I, harness.md vs S1 Table 8-9] | 1) **Addresses:** DSA uses virtual addresses translated by IOMMU and ATC with possible faults; the harness uses physical byte addresses. 2) **Memory:** DSA reads coherent host DRAM, CXL or HBM through the fabric (lines may come from LLC); the harness reads one HBM pseudo-channel through AXI. 3) **Outstanding reads:** DSA read buffers, 48-64 per group [D/D-ex]; the harness has about 17 outstanding bursts, an 86-cycle round trip (≈287 ns at 300 MHz) and 32 B beats with bursts of up to 16 beats at the HBM port [`agentsparse/hwtools/sim.py`, an earlier version]. 4) **Request size:** DSA works in 64 B lines (32 B chunks on unaligned edges) [D]; the harness works in `req_beats` × `BEAT_W` bursts. 5) **Output:** DSA writes memory (completion record, write placement hint); the harness streams to a consumer, so DSA's write half and its cache placement have no harness stand-in. 6) **Per-job overhead:** about 1.1-1.3 µs sync round trip or about 50 ns per descriptor async [F/I] at DSA; zero in the harness. 7) **Ceiling:** ~30 GB/s per device and fabric-bound, shared with cores. |
| **stream** (valid/ready) | the operation datapath of a new operation (stage between read and write), for example a converter or selector | DSA operations are job-granular: a descriptor carries length, types and SGL. The stream harness has no job, fault, restart or completion record. Back-pressure at DSA comes from read buffers and the write path, not a ready signal. State the required bytes per cycle at an *assumed* engine clock. |
| **replay** (arithmetic cell) | the arithmetic of Type Conversion and Reduce (FP8 rounding, saturation, DAZ/FTZ) | The replay twin must reproduce DSA's rounding modes and exception rules (Table 8-11) to claim equivalence; replay says nothing about throughput or memory behaviour at DSA. |

## 7. Projection inputs

The projection model this profile supports, for one job of *S* bytes or *n* blocks of *b*
bytes [I]. The terms:
- t_submit: DWQ about tens of ns, inferred; SWQ about 200-250 ns [D].
- t_queue: depends on WQ occupancy and priority.
- t_xlate: an ATC hit or an IOMMU walk; a fault is **[U]**.
- t_dev0: fixed device latency. Sync batch-1 round trip at ≤4 KB is ≈1.1-1.3 µs in total [F].
- t_complete: the completion record write plus the poll, `UMWAIT` or interrupt.
- BW_eff: min of the device ceiling (~30 GB/s), the source memory, the destination write path
  (DDIO ways or memory) and contention with cores.
- R_desc: the rate of small descriptors per PE (≈20 M/s at 256 B [F]), times PEs, up to the
  device ceiling.

The formulas:
- **Contiguous copy or transform:** `t ≈ t_submit + t_queue + t_xlate + t_dev0 + S / BW_eff + t_complete`.
- **Gather on DSA 1.0/2.0:** `t ≈ batch overhead + n / R_desc_eff + n·b / BW_eff`.
- **Gather on 3.0:** `t ≈ one descriptor + (n·4 or 8 B SGL read) + n·b / BW_eff + n · c_entry`,
  where c_entry is **[U]**.

| Coefficient | Value | Status | How to measure |
|---|---|---|---|
| Descriptor size; completion record size | 64 B; 32 B (DSA), 64 B-aligned (IAA) | D | n/a |
| Line granularity of reads | 64 B, with 32 B chunks possible on unaligned edges | D (S1 §8.1.5) | n/a |
| SWQ submission | 200-250 ns | D | `rdtsc` around `ENQCMD` |
| DWQ submission (MOVDIR64B posted) | **U** (expected tens of ns) | U | `rdtsc` loop, `dsa-perf-micros` |
| Sync round trip at ≤4 KB, local DRAM | ≈1.1-1.3 µs | F | `dsa-perf-micros` sync, batch 1, size sweep |
| Ceiling per device | ≈30 GB/s (SPR); 29 GiB/s (Xeon Max) | M | async, large size, 1 PE |
| Rate of small descriptors per PE | ≈20 M/s at 256 B | F/I | async, batch 64, 1 to 4 PEs |
| Read buffers for peak | ≥48 | D | sweep read buffers allowed |
| Outstanding descriptors per engine | **U** (ENGCAP readable) | U | read `ENGCAP` via sysfs or `accel-config` |
| Max SGL size, gather block | **U** (DSACAP0) | U | DSA 3.0 hardware only |
| Per-SGL-entry cost | **U** | U | DSA 3.0 hardware only; on 1.0, emulate with a batch of memmoves |
| Page-fault service time | **U** ("higher than CPU faults") | U | fault-injection microbenchmark (unmapped destination, BOF 0/1) |
| LLC effect of destination placement | qualitative (CC=1 allocates into DDIO ways; CC=0 to memory) | M | consumer-read latency after DSA write, `resctrl`/`pqos` occupancy |
| Engine clock, datapath width, power, area | **U** | U | not observable; would need Intel disclosure |
| Cost per byte of type conversion and reduce | **U** | U | DSA 3.0 hardware only |

## 8. Open questions and how to close them

1. **Which available Xeon servers have DSA, which version, and what are the real capability
   values?** This step is cheap and comes first. Checks:
   - `lspci -nn | grep -Ei '8086:(0b25|11fb|1212)'` for DSA; IAA is `8086:0cfe` / `8086:1216`.
   - `ls /sys/bus/dsa/devices/`, and `cat /sys/bus/dsa/devices/dsa0/{version,max_engines,max_work_queues_size,max_batch_size,max_transfer_size,op_cap,gen_cap}`.
   - `accel-config list -i`, where installed.
   - `grep -o 'movdir64b\|enqcmd' /proc/cpuinfo | sort -u`.
   - `dmesg | grep -i idxd`.
   - `cat /proc/cmdline`: it needs `intel_iommu=on,sm_on` for shared WQs or user-space SVM
     [D, S7 §2].
   - Distro support starts at RHEL 8.7 / 9.1, SLES 15 SP4 and Ubuntu 22.10 [D, S7 Table 2-1].

   The U280's host (an AMD Threadripper PRO 5975WX) has no DSA: no Intel accelerator PCI
   functions [observed 2026-11-20 with `lspci`].
2. **Per-entry gather cost (DSA 3.0) and engine internals.** These are unknown publicly. Ways
   to close them:
   - the Intel DSA architects (the spec's authors) and Intel Labs co-authors of S11;
   - later revisions of S7;
   - the open performance counters (S1 §6, S7 perfmon chapter), which count descriptors and
     translation events but give no clock.
3. **Fault cost.** Measure with a fault-injection microbenchmark.
4. **Behaviour against CXL memory and on Xeon 6 (DSA 2.0).** No public measurement of DSA 2.0
   was found.
5. **Documents not obtained.**
   - The Intel "Xeon 6 DSA" brief cited by S12 as [In24b].
   - Intel's official copy of the spec on intel.com (content-details 671116), which blocks
     automated fetch. The mirror copies were used instead and their checksums recorded.
   - Hot Chips 33 Sapphire Rapids slides (pointer only, not read).

**Three experiments that most reduce uncertainty** for a group with a U280, Xeons that may or
may not have DSA, and H100s:

1. **Inventory and calibration on a DSA-equipped Xeon**, using `intel/dsa-perf-micros` and
   `accel-config` (runnable as a user with `CAP_SYS_RAWIO`, or through the `write()` path).
   Measure:
   - sync and async memmove from 64 B to 1 MB;
   - batch 1 to 64;
   - 1 to 4 PEs;
   - DWQ vs SWQ;
   - read buffers allowed of 8 to 64.

   Read OPCAP, GENCAP, ENGCAP and DSACAP. This replaces every **[F]** row of section 7 with a
   site measurement, and gives the coefficients t_dev0, R_desc per PE, and BW per device and
   per read-buffer count. If no server has DSA, this experiment cannot run. Say so in
   projections and keep the [F] values with their source.
2. **Gather pricing, the same pattern on both sides.** On the U280, run the memory-path
   harness with `mp_index_gather` at block sizes 64 B to 4 KB and random index lists. On a
   DSA 1.0 host, run the same index list as a batch of Memory Move descriptors (and as Gather
   Copy if a 3.0 part becomes available). Comparing bytes per request, request cost and
   efficiency against a pass-through baseline on both sides gives the "harness to DSA" ratio
   that section 6 says must be stated. It also measures how much a hardware SGL would save
   over a batch of descriptors.
3. **The consumer side: cache placement and the H100 hand-off.** On a DSA host:
   - gather blocks from host DRAM into a pinned staging buffer with DSA, at Cache Control 0
     and at 1;
   - then `cudaMemcpyAsync` the buffer to an H100;
   - compare against a CPU gather and against a direct GPU gather over PCIe (zero-copy or
     many small copies);
   - record core time, LLC occupancy (`resctrl`) and end-to-end latency.

   This measures the one place DSA actually sits in an accelerator pipeline today (host-side
   selection and staging) and the cache-pollution claim, under our workload shape.

## 9. Source list

| Key | Source | Contributed | Trust |
|---|---|---|---|
| S1 | Intel DSA Architecture Specification rev 3.0, order 341204-006US, June 2025 (official page intel.com content-details/671116, sha256 `e5c9c109…de1bac`) | Everything architectural: operations, formats, flags, ordering, faults, QoS, capability encodings | High (Intel primary specification) |
| S2-S6 | Same spec: rev 2.1 (-005, Oct 2024), 2.0 (-004, Sep 2022), 1.2 (-003, Sep 2021), 1.1 (-002, Oct 2020), 1.0 (-001, Nov 2019) | Revision deltas (when each operation appeared; write-back cache flush in 1.0) | High |
| S7 | Intel DSA User Guide 353216-004US, Dec 2025 (mirror) | Devices per socket, PCI IDs, ENQCMD 200-250 ns, accel-config usage, CAP_SYS_RAWIO note, distro table | High |
| S8 | Intel DSA User Guide 353216-002US / -002a (Jan 2023 / Jun 2024) | Read buffers ≥48 for peak at idle; 1st-gen VC/TC restriction | High |
| S9 | Linux kernel, torvalds/linux master @65e4fd942f72: `include/uapi/linux/idxd.h`, `drivers/dma/idxd/{init.c,cdev.c,sysfs.c,dma.c,registers.h}`, `include/linux/pci_ids.h` | PCI IDs, versions, user-submission restriction (INTEL-SA-01084), WQCFG and DSACAP layouts, uapi opcode coverage | High (code) |
| S10 | intel/idxd-config @f8dcd7e: `Documentation/accfg/accel-config-list.txt`, `contrib/configs/*.conf` | Example capability values (device unidentified), Intel's recommended WQ profiles | Medium (example output) |
| S11 | R. Kuper et al., "A Quantitative Analysis and Guidelines of Data Streaming Accelerator in Modern Intel Xeon Scalable Processors", ASPLOS 2024; arXiv 2305.02480v5 | Measured throughput, break-evens, batch/WQ/PE effects, multi-device, CXL, cache pollution, guidelines | High (peer-reviewed, Intel co-authors); figure read-offs ±20 % |
| S12 | A. Berthold, L. Schmidt, W. Lehner, H. Schirmeier, "Unleashing the Intel Data Streaming Accelerator", BTW 2025 tutorial, doi:10.18420/BTW2025-139 | Xeon Max HBM/DDR measurements, multi-DSA, interference with cores, DSA 2.0 on Xeon 6 (secondary) | Medium-high (short tutorial paper) |
| S13 | intel/DTO README @6ef831d | Vendor offload threshold default (64 KiB), CPU/DSA split | Medium (vendor library default, not a measurement) |
| S14 | GitHub metadata of intel/DML (archived 2025-03-27), intel/qpl, intel/dsa-perf-micros | Software stack status; benchmark tool for the experiments | High for status |
| S15 | Intel IAA Architecture Specification 350295-007 (Feb 2026; also -001 Feb 2022, -003 Apr 2022, 60941 r2.0-r3.0) and IAA User Guide 354834 (Jun 2023) | Appendix A | High |
| S16 | Linux `drivers/dma/ioat/{hw.h,registers.h}`, `include/linux/pci_ids.h` (QAT 4xxx IDs) | Appendix A (I/OAT, QAT identification) | High (code), shallow |
| P1 | Search-result pointers: AnandTech/ServeTheHome on SPR accelerator demos; Phoronix on zswap IAA batching | Pointers only, not used for numbers | Low |

---

## Appendix A. Siblings with a transform on the data path

### A.1 Intel In-Memory Analytics Accelerator (IAA)

- **What and where.**
  - Same device family and driver as DSA (idxd): the same WQ, group, engine and portal
    model. PCI IDs: `8086:0cfe` (SPR), `8086:1216` (DMR), and client parts `b02d` (PTL) and
    `fd2d` (WCL) [D, S9 `init.c:78-84`, `registers.h:13-14`].
  - Four IAA devices per socket in Intel's dual-socket example [D, S7 §3.1.2].
  - Two functional pipes [D, S15 §2.1, Fig. 2-1]:
    - **Compression** (Deflate);
    - **Analytics**, which is Decompress → Filter (SQL filter functions), with CRC64 also
      available.
- **Operations** [D, S15 Table 3-1, §3.10; S9 `idxd.h:85-101`]:
  - Decompress (0x42) and Compress (0x43).
  - CRC64 (0x44).
  - Zero-compress and zero-decompress 16/32 (0x48-0x4D).
  - **Scan** (0x50): a range predicate per element, giving a bit vector or a list of indices.
  - Set Membership (0x51).
  - **Extract** (0x52): elements in an index range.
  - **Select** (0x53): elements whose bit is set in a secondary bit vector read from memory.
  - RLE Burst (0x54).
  - Find Unique (0x55).
  - **Expand** (0x56): scatter the primary input into the 1-positions of a bit vector, zeros
    elsewhere.
  - Translation Fetch.
- **Data formats.**
  - Primary input is a packed array of unsigned elements, **1-32 bits wide** (5-bit field plus
    1), little- or big-endian bit order, or Parquet RLE (≤32 bits) [D, S15 §3.7.1, filter
    flags p.47-48].
  - Output modification: bit vector to an index list; unpack to 8/16/32-bit output [D, S15
    §3.7.2].
  - Aggregates are returned in the completion record: popcount, first and last for bit
    vectors; sum, min and max for arrays [D, S15 §3.7.3].
  - Deflate history is ≤4 KB [D, S15 §2.1, §3.3].
  - Configuration that does not fit in the descriptor, and state carried between descriptors,
    live in the in-memory AECS [D, S15 §3.2].
- **Relevance as a landing spot.** IAA is the existing silicon closest to "select what is
  delivered":
  - decompress then filter is chained in one descriptor (the opcode names the last stage) [D,
    S15 §3.1, §3.8];
  - Select/Extract/Expand are exactly index- or mask-driven delivery.

  The limits that matter:
  - The secondary input (the mask) of Select and Expand is always read from memory [D, S15
    §2.1]. A data-dependent "scan then select" is two descriptors with an intermediate bit
    vector [I].
  - Elements are unsigned integers only: there are no floating-point filters [D, S15 §2.1,
    §3.7].
  - The output buffer must hold the whole result, otherwise the operation fails "with an
    unknown amount of the input processed" [D, S15 §3.7].
- **Performance.** No primary-source throughput or latency figures were found in this pass
  **[U]**. Intel PCM exposes inbound and outbound bandwidth counters for IAA (pointer: the
  `intel/pcm` `PCM_ACCEL_README`). Intel QPL (`intel/qpl`, maintained) is the software
  interface [S14].

### A.2 Intel QuickAssist Technology (QAT)

- Crypto and compression engine (the algorithm list per generation was not researched here). It is a separate PCIe
  function, integrated on some 4th Gen Xeon SKUs as "4xxx": PCI IDs `0x4940/4942/4944/4946/4948`
  and their VFs [D, S16 `pci_ids.h:3068-3072`, `qat_common/adf_accel_devices.h:32-36`].
- Request/response rings, not WQ portals; the kernel `qat_4xxx` driver and the user-space
  QATlib.
- It fits as a landing spot for a compression or crypto transform on bulk data. It is not a
  memory-side selection engine.
- Throughput, latency and placement on the die were not researched here **[U]**.

### A.3 Intel I/OAT / Crystal Beach DMA (CBDMA)

- A DMA engine in the chipset (from 2006, Xeon 5100), later on die ("CBDMA"), succeeded by DSA
  in Sapphire Rapids [D, S11 §1-2].
- Kernel dmaengine channels: 16 channels on Ice Lake-SP [D, S11 Table 2]. Transfer capability
  is encoded per channel as XFERCAP (4 KB to 32 KB, or 32 GB) [D, S16 `ioat/registers.h:20-25`].
  Device versions run up to 3.4 (SKX `0x2021`, ICX `0x0b00`) [D, S16 `ioat/hw.h:55-64`].
- It needs memory pinning and kernel submission. It had "small feature set, high offloading
  cost" [D, S11 §2]. DSA averages ≈2.1× its throughput [M, S11 §4.2].
- Relevance: a historical baseline only. Its descriptor types beyond copy were not researched
  here.

---

## Summary (phone-length)

**DSA is a memory-to-memory engine on Intel Xeon dies** (SPR/EMR: 1-4 per socket, version 1.0;
Xeon 6: 2.0; spec 3.0 dated June 2025, probably Diamond Rapids). Cores push 64-byte
descriptors into on-device work queues (`MOVDIR64B` for dedicated, `ENQCMD` for shared at
~200-250 ns per submit). Engines read through the IOMMU with virtual addresses and write
results to memory, with a 32-byte completion record. It is coherent with the cores, and a
per-descriptor hint puts written data in the LLC or in memory. Reads do not pollute the cache.

**Numbers to use** (all SPR-class):
- ~30 GB/s per device (fabric-limited); 29 GiB/s on Xeon Max;
- 4 devices give ~90-101 GB/s;
- sync round trip ≈1.1-1.3 µs for small copies;
- ≈20 M small descriptors/s per engine;
- break-even against a core: ~4 KB sync, ~128-256 B async;
- Intel's transparent-offload default threshold is 64 KiB.

Engine clock, width and page-fault cost are not published.

**Spec 3.0 matters here.** It adds Gather/Scatter Copy driven by index lists (32/64-bit
indices × fixed block size), FP8/BF16/FP16/FP32 type conversion, and reduce. A host-side
"select then fetch" therefore already has a native form at DSA. Our memory-path harness's
`mp_index_gather` is functionally Gather Copy. What DSA lacks is a *data-dependent* selection,
gather with conversion in one step, scaled dequantisation and decompression (IAA covers
decompress, filter and select for integer columns). A research unit would sit as a new
operation between the read and write stages. It must be stateless per descriptor, resumable
after page faults, tolerant of unordered writes, and keep pace with one 64-byte line per
~2 ns.

**Measurements that would close the main unknowns:**
- (1) Check the available Xeons with `lspci`/`accel-config` and calibrate with
  `dsa-perf-micros` (the U280's AMD host has no DSA).
- (2) Price the same index-gather on the U280 harness and as a DSA batch.
- (3) Measure DSA-staged gathers feeding an H100, with the LLC effect.
