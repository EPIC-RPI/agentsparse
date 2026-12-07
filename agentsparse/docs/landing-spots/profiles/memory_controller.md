# Landing-spot profile: the memory controller

**Scope.** A unit placed in or beside a DRAM/HBM memory controller. It either decides what is
fetched (selection, reordering, gather) or transforms data on the read return path (precision
scaling, bit-plane selection, decompression). Commercial controllers are almost undocumented
internally, so the profile is built from four kinds of source:
- the simulators that model a controller: Ramulator 1, 2.0 and 2.1, DRAMsim3 and gem5;
- open controller RTL: LiteDRAM, UberDDR3, ultraembedded, PiDRAM, DRAM Bender and SoftMC;
- the vendor documentation for the group's U280 HBM2 card;
- the HBM IP configuration that the Vitis link actually wrote into the group's deployed bitstream.

Each statement carries a tag:
- **[D]** documented in the cited source;
- **[C]** read from source code or from a generated configuration file;
- **[M]** measured on the group's U280 (harness README);
- **[I]** inferred here, with the reasoning given;
- **[U]** unknown.

**How to read the citations.** Code is cited as `repo@commit:path:line`. The full commits are:

| Repository | Commit (date) |
|---|---|
| CMU-SAFARI/ramulator | `214f635` (2023-08-29) |
| ramulator2 tag v2.0a | `be93be7` |
| ramulator2 tag v2.1.0 | `38c51d4` (2026-06-27) |
| ramulator2 main | `7bead6c` (2026-11-04) |
| umd-memsys/DRAMsim3 | `2981759` |
| gem5 | `9d36889` (2026-11-04) |
| enjoy-digital/litedram | `01175b5` |
| AngeloJacobo/UberDDR3 | `79d8fd3` |
| ultraembedded/core_ddr3_controller | `a03492a` |
| CMU-SAFARI/DRAM-Bender | `ee802e6` |
| CMU-SAFARI/SoftMC | `50b09a6` |
| CMU-SAFARI/PiDRAM | `9a48d2a` |

The external simulator repositories and vendor guides above were inspected statically (read
only, never built or run). In the citations:
- "R2.1" means `ramulator2@38c51d4`, "R2.0" means `ramulator2@be93be7`, and "R1" means `ramulator@214f635`.
- **HBMxci** is the HBM IP configuration (`bd_85ad_hbm_inst_0.xci` and `ulp.bd`) emitted by
  the Vitis link of the memory-path U280 kernel (`mp_krnl`) on 2026-11-20.

---

## 1. What it is and where it sits

A DRAM controller sits between an on-chip interconnect and the DRAM PHY. Every published model
and every open design found splits it into the same stages, in this order on the request path.

| Stage | What it does | Examples |
|---|---|---|
| **Frontend / port** | Accepts transactions (AXI, TileLink, a native port). Assigns IDs and order, and splits bursts into DRAM transactions of fixed size. | 32 B on HBM2 pseudo-channels, 64 B on DDR4/DDR5 |
| **Address mapper** | Turns a physical address into channel, rank or pseudo-channel, bank group, bank, row and column. | |
| **Request queues** | Read, write and priority/maintenance queues, plus an "active" queue for requests whose row has been opened. | |
| **Scheduler** | Picks which queued request advances this cycle, usually first-ready first-come-first-served (FR-FCFS). Also does read/write grouping by watermarks and the row policy (open, closed, adaptive, capped). | |
| **Command generator and timing checker** | Turns the chosen request into the next legal DRAM command (ACT, RD/WR, PRE, REF) under the standard's timing constraints at bank, bank-group, rank or pseudo-channel and channel scope. | |
| **Refresh and maintenance manager** | Injects REF, ZQ and RowHammer-mitigation commands. | |
| **PHY interface** | Usually DFI. Reads come back after a fixed read latency. | |

The return path runs the other way: PHY read data, then ECC decode, then return or reorder
buffers, then the port.

On the **U280** this whole chain is a **hard IP block** (the AXI HBM controller, PG276).
Between the kernel and the block, the Vitis platform inserts an HBM memory subsystem (HMSS).
The deployed bitstream's path is:

```
kernel m_axi_gmem (300 MHz, 256-bit AXI)
  -> hmss_0/S01_AXI -> SmartConnect interconnect1_0 -> register slice slice1_0 -> axi_vip
  -> hbm_inst/SAXI_00 (450 MHz AXI3) -> AXI switch (enabled) -> MC0 (2 pseudo-channels)
  -> PHY -> HBM2 PC0 (900 MHz, 1.8 Gb/s)
```

- The wiring is [C] from `ulp.bd` and `bd_85ad.bd`.
- The clocks are [C] from HBMxci: `USER_AXI_CLK_FREQ=450`, `USER_HBM_TCK_0=900`, and `USER_SWITCH_ENABLE_00=TRUE`.
- The host path uses `S00_AXI` → `interconnect0_1` → `SAXI_01` [C].

A research unit can sit in five places, in increasing intimacy. Section 5 says what each must respect.

| | Position | What it sees | Examples in this profile |
|---|---|---|---|
| **P1** | Port side, outside the controller | AXI bursts and their beats | This is where the group's memory-path harness sits. |
| **P2** | In the frontend, before the scheduler | Fixed-size transactions with physical addresses, still unordered | Impulse remapping/gather; compression metadata look-up as in LCP and Compresso; selecting which 32 B or 64 B pieces to fetch |
| **P3** | In the scheduler or command generator | Bank and row state, and the commands | PiDRAM RowClone and D-RaNGe; EDEN's relaxed timings; GS-DRAM patterns |
| **P4** | On the read return path, after the PHY and ECC | One DRAM burst per controller cycle, no backpressure | ECC-like decode, bit-plane extraction, decompression |
| **P5** | At DFI, below the controller | Raw per-phase read data | Replacing the controller. On the U280 this is only possible in PG276 "PHY Only Mode" [D, PG276 /PHY-Only-Mode], as DRAM Bender does on a U50. |

## 2. Programming model and function

**Ordinary software asks nothing of the controller explicitly.**
- Loads, stores and DMA arrive as reads and writes of a cache line or a burst.
- Configuration such as address map, refresh mode, reordering and ECC is set at boot. On the U280 it is fixed at IP generation, plus an APB status/configuration bus (PG276 /Non-AXI-Ports [D]).
- Per operation, the contract is:
  - `read(addr, size, id)` → data. On the U280, returns come back "in the order of arrival at the Memory Controller" whatever the AXI ID (PG276 /System-Level-Considerations [D]).
  - `write(addr, data, strobe, id)` → response.

**Research proposals that put logic here add an explicit interface.** None needs an ISA change for ordinary data; they use addresses, MMIO or new request types.

| Proposal | Interface it adds | Source |
|---|---|---|
| PiDRAM | MMIO "IMO" registers at `0x04000000`; a 128-bit instruction with one-hot opcodes COPY, RLRD and RNG; completion polled in response bit 511; supervisor syscalls for aligned allocation | `pidram@9a48d2a:fpga-zynq/rocket-chip/src/main/scala/devices/tilelink/IMOController.scala:17,106-125`; `.../riscv-pk/pk/syscall.h:33-37` [C] |
| Ambit and SIMDRAM | Bulk bitwise instructions, plus a controller unit that expands them into ACT/PRE sequences | [D, papers in §9] |
| Impulse | OS-loaded remapping descriptors for "shadow" addresses | [D] |
| Ramulator 2.x (simulation) | Extra request types beyond Read/Write are a first-class mechanism in the processing-using-memory (PUM) controller added on main after 2.1. "Every request type the DRAM standard declares beyond Read and Write is a PUM request", with its own buffer | `ramulator2@7bead6c:src/ramulator/controller/impl/pum_controller.cpp:14-21` [C] |

## 3. Interfaces and data formats

**U280 HBM port** (PG276 [D] unless marked):

| Item | Value |
|---|---|
| Ports | 32 AXI3 ports of 256 bits, 16 per stack |
| AXI IDs | 6-bit, "64 AXI IDs support per port" |
| Burst length | ARLEN[3:0], so at most 16 beats; "maximum permissible burst size … 512 bytes" (PG310) |
| Size | Only 256-bit beats (ARSIZE=3'b101) |
| Burst types | FIXED unsupported |
| Alignment | Lower 5 address bits unused; unaligned reads cost two HBM reads; an 8-byte write costs as much as 32 B |
| 4 KB boundary | Comes from the AXI specification; PG276 does not restate it [I] |
| Ordering | Returns in order of arrival at the controller, regardless of ID |
| Single ID | "transactions with the same ID are blocked on a channel level and execute in the order in which they are received" (PG276 /System-Level-Considerations) |
| Address fields (4H) | bit 32 stack, bits 31:28 destination port/PC, bits 27:5 HBM address |
| DRAM transaction | 32 B: 64-bit pseudo-channel × BL4 ("always operates with a burst length of 4 in pseudo channel mode") |

**Deployed address map.** HBMxci gives the map as
`USER_MC0_ADDR_BIT = NA,RA13..RA0,BG1,BA1,BA0,CA5,CA4,CA3,CA2,CA1,BG0`, from MSB to LSB, for
addr[28:5] [C]. With `USER_MC0_PRE_DEF_ADDR_MAP_SEL=ROW_BANK_COLUMN` and
`USER_MC0_BG_INTERLEAVE_EN=true` [C], the fields are:

| Address bits | Field |
|---|---|
| addr[5] | BG0 |
| addr[10:6] | column |
| addr[12:11] | bank |
| addr[13] | BG1 |
| addr[27:14] | row |

This is exactly the "RGBCG" default (14R-1BG-2B-5C-1BG) measured by Shuhai (FCCM 2020, Table II) [D].

**Consequences of this map** [I]:
- Consecutive 32 B beats alternate between two bank groups, so tCCD_S rather than tCCD_L applies to a sequential stream.
- One bank's 1 KiB page (32 columns × 32 B) is spread over a 2 KiB window, interleaved at 32 B with its bank-group partner.
- The row repeats every 16 KiB.

**Other interfaces seen in open designs** (read from the cited sources):

| Design | Interface | Data unit | Read backpressure | Order |
|---|---|---|---|---|
| LiteDRAM native port | `cmd{we,addr}` valid/ready; `wdata` sampled on `wdata.ready`; "`rdata.ready` is ignored: the master captures or buffers the data on the `rdata.valid` pulse" | One controller word = one full burst, e.g. 128 b for x16 DDR3 at 1:4 | None (only behind the clock-domain-crossing port: 8 command / 32 read FIFO) | "commands of a port complete in order" |
| UberDDR3 | Wishbone (AXI wrapper); `i_aux` returned as an ID | 8 × DQ bits per ack | None | In order |
| ultraembedded | 32-bit AXI4 target or 128-bit native | 128 b | None | In order, one request at a time |
| PiDRAM | Rocket AXI4 (one outstanding read) + IMO MMIO | 512 b per 10 ns from the PHY | None | In order |
| DRAM Bender | Host program of 64-bit instructions over PCIe | 512 b | Credit-based readback | Program order |

Citations for this table:
- LiteDRAM: `litedram@01175b5:doc/manual/06_frontends.md:41-60` [D], spot-checked; `frontend/adapter.py:28-30` [C].
- UberDDR3: `uberddr3@79d8fd3:README.md:15,99-103` [D].
- ultraembedded: `ultraembedded_ddr3@a03492a:README.md:5-35` [D].
- PiDRAM: `pidram@9a48d2a:controller-hardware/sources/hdl/impl/controller/axi_to_mc.v:305` [C] and `top/controller_top.v:152-162` [C], spot-checked.
- DRAM Bender: `dram-bender@ee802e6:README.md:302,447` [D].

**Simulator request format.** Ramulator 2.1's `Request` carries:
- addr, intra_channel_addr, addr_vec;
- `type_id` (0 read, 1 write, −1 internal);
- `source_id`, `size_bytes`, the current and final DRAM command, `arrive`/`depart` cycles, and a completion `callback`.

It carries **no data** (`R2.1:src/ramulator/base/request.h:13-47` [C]). Two rules bound it:
- The memory system rejects any request larger than one DRAM transaction: `size_bytes > m_tx_bytes` throws (`R2.1:src/ramulator/memory_system/impl/generic_dram_system.cpp:55-59` [C]).
- `tx_bytes = internal_prefetch_size × channel_width / 8` (`R2.1:src/ramulator/dram/dram_spec.h:149-151` [C]), which gives:

| Preset | Arithmetic | tx_bytes | Source |
|---|---|---|---|
| HBM2 | 4 × 64 / 8 | 32 B | `python/ramulator/dram/hbm2.py:8,188-193` |
| HBM3 | 8 × 32 / 8 | 32 B | `hbm3.py:8,210-221` |
| DDR5 | 16 × 32 / 8 | 64 B | `ddr5.py:8,172-182` |
| DDR4 | 8 × 64 / 8 | 64 B | |
| LPDDR5 x16 | 16 × 16 / 8 | 32 B | `lpddr5.py:8` |

All [C]. An AXI burst therefore has to be split into one request per 32 B or 64 B by the
caller, exactly as a real controller frontend does.

## 4. Performance facts

### 4a. U280 HBM2: vendor, literature and the group's card

| Quantity | Value | Conditions | Tag, source |
|---|---|---|---|
| Memory clock / data rate | 900 MHz / 1.8 Gb/s | Deployed bitstream | [C] HBMxci `USER_HBM_TCK_0=900`; [D] PG276 /Performance |
| AXI port clock | 450 MHz | Deployed | [C] HBMxci; [D] PG276 |
| Kernel clock | 300 MHz | Platform default | [D] UG1120; [M] |
| Peak per PC | 14.4 GB/s (32 B × 450 MHz); 460.8 GB/s for 32 PCs | Raw, before refresh | [D] PG276 /Raw-Throughput-Evaluation |
| Peak at the harness port | 9.6 GB/s (32 B × 300 MHz) = **66.7 %** of the PC peak | 256-bit kernel port at 300 MHz | [I] |
| Refresh loss | "approximately 7%" (tRFC 260 ns / tREFI 3.9 µs, 4H); tREFI 1.95 µs above 85 °C | | [D] PG276; deployed refresh period `REF_CMD_PERIOD=0x0DB6` = 3510 memory clocks = 3.9 µs [C] |
| Hard-IP latency | 90 (open page) / 108 (closed page) memory clocks with global addressing off; **110 / 128 minimum** with it on, "a maximum latency cannot be provided" | AXI port to data | [D] PG276 /Performance Table 2. The deployed bitstream has the switch on [C], so ≥ 122 / 142 ns [I] |
| Shuhai, switch off, idle (450 MHz cycles) | Page hit 48 = 106.7 ns, closed 55 = 122.2 ns, miss 62 = 137.8 ns. +7 cycles with the switch; up to 22 cycles more for distant ports | RTL, no Vitis | [D] Shuhai Tables IV and VI |
| Vitis path latency (literature) | Read 289 ns (HBM Connect); pointer chase 229 ns = 47 ns HLS PE + 182 ns memory (HLS-meets-HBM) | Vitis HLS, ~300 MHz | [D] |
| Group's card | **86 cycles = 287 ns** round trip (fitted); 81–101 cycles lightly loaded; 120 (2 streams) and 150 (4 streams) cycles loaded | Hand-written AXI3 master in RTL, 300 MHz | [M] `agentsparse/hwtools/sim.py:200-212`; harness README *Buffer sizing* |
| Outstanding: HBM port | "Each AXI port can accept 64 read transactions and 32 write transactions." | | [D] PG276 /AXI-Port-Details |
| Outstanding: group's card | **17** read bursts, `occ_max` 17 at every credit depth | | [M] |
| Controller queues | 12-entry look-ahead command queue in the controller, plus an optional 64-entry AXI reorder queue (default row-bank-column map only, age limit) | | [D] PG276 /HBM-Reordering-Options |
| Deployed queue settings | `USER_MC0_REORDER_EN=true`, `USER_MC0_REORDER_QUEUE_EN=true` (the 64-entry queue **is on**), `LOOKAHEAD_ACT/PCH=true`, `CLOSE_PAGE_REORDER=false`, `Q_AGE_LIMIT=0x7F`, `MAINTAIN_COHERENCY=true`, `EN_SBREF=false` (all-bank refresh), ECC correction and scrubbing on | | [C] HBMxci |
| Lateral switch traffic | At most 50 % of bandwidth; 100 % page-hit write streams reach 24.9 % (32 B) to 47 % (512 B) | Ports reaching a remote PC | [D] PG276 /Lateral-AXI-Switch-Access-Throughput-Loss |
| Banks per PC (4H) | 16 = 4 bank groups × 4 banks; 16K rows; 32 columns of 32 B (1 KiB page, inferred) | | [D] PG276 Address Map Table 1; [I] page |
| Achieved per PC | 13.27 GB/s (RTL, 450 MHz, sequential); 12.9–13.1 GB/s (HLS) | | [D] Shuhai Table V; HBM Connect Table 2 |
| Bank collisions on the card | Streams a multiple of 16 KiB apart: 4 streams lose 5.7–5.8 %, 2 streams 1–1.4 %; one 4 KiB page of offset removes it | 16-beat requests | [M] harness README *Several streams* |

### 4b. Controller and DRAM timing in simulators, per standard

Values are in device clocks from the Ramulator 2.1 presets [C]. The latency columns are
computed here as row hit = nCL + nBL, closed bank = nRCD + nCL + nBL, conflict = + nRP [I].
That is the formula Ramulator's own validation uses: "Expected (nRP+nRCD+nCL)*tCK"
(`R2.1:tests/latency_throughput/test_fast.py:93-94`).

| Preset | tCK | nCL | nRCD | nRP | nRAS | nRC | nCCD_S/L | nBL | tx | Hit / closed / conflict (ns) | Peak per channel [I] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HBM2_2000Mbps | 1000 ps | 14 | 14 (RD) / 12 (WR) | 14 | 34 | 48 | 2/4 | 2 | 32 B | 16 / 30 / 44 | 16 GB/s per PC |
| HBM3_6400Mbps | 625 ps | 20 | 31 (RD) / 15 (WR) | 26 | 45 | 72 | 2/4 | 2 | 32 B | 13.8 / 33.1 / 49.4 | 25.6 GB/s per PC |
| DDR4_2400R | 833 ps | 16 | 16 | 16 | 39 | 55 | 4/6 | 4 | 64 B | 16.7 / 30.0 / 43.3 | 19.2 GB/s |
| DDR5_4800AN | 416 ps | 34 | 34 | 34 | 77 | 111 | 8/12 | 8 | 64 B | 17.5 / 31.6 / 45.8 | 19.2 GB/s per 32-bit subchannel |
| LPDDR5_6400 | 1250 ps | 17 | 15 | 15 | 34 | 49 | 2/4 | 2 (min) | 32 B | 23.8 / 42.5 / 61.3 | 12.8 GB/s per x16 |

Notes on the table:
- **Source lines** [C]: `R2.1:python/ramulator/dram/hbm2.py:205-210`, `hbm3.py:225-236`, `ddr4.py:191`, `ddr5.py:191`, `lpddr5.py:206-213`.
- **Clock conventions differ.** HBM3 uses a half-clock tick (`tick_multiplier = 2`, `hbm3.py:9`), and the HBM3 nBL of 2 CK reflects 4 bits per CK per pin [I].
- **HBM refresh.** All-bank refresh for HBM2/3/4 is scoped to the pseudo-channel (`R2.1:src/ramulator/controller/refresh/impl/all_bank.cpp:18-30` [C]).

**The simulators disagree on HBM core timings, and no public primary source settles them.**

| Standard | Ramulator 2.1 | Ramulator 2.0 | gem5 | DRAMsim3 |
|---|---|---|---|---|
| HBM2 | tCL 14, tRCD 14, tRP 14 ns at 2 Gb/s (above) | nCL = nRCD = nRP = 7 at tCK 1 ns, with "TODO: Find more sources on HBM2 timings" (`R2.0:src/dram/impl/HBM2.cpp:19-20`) [C] | `HBM_2000_4H_1x64`: tRCD 12, tCL 18, tRP 14, tRAS 28 ns, 16 banks, 1 KiB rows, `close_adaptive`, 64-entry read buffer (`gem5@9d36889:src/mem/DRAMInterface.py:1184-1255`) [C] | `HBM2_8Gb_x128.ini`: CL = tRCD = tRP = 14 at tCK 1 ns, but a 128-bit legacy channel, per-bank queues of 8, transaction queue 32 [C] |
| HBM3 | tRCD-RD 19.4 ns, tRP 16.25 ns | | `HBM_6400_8H_1x64`: tRCD 14, tCL 18, tRP 14 ns, "values … taken from public HBM3 6.4 Gbps part datasheets" (`DRAMInterface.py:1285-1335`) [C] | |

JESD235D and JESD238 are paywalled, and no vendor HBM datasheet was found [U]. The DDR4 and DDR5 figures are backed by Micron datasheets:
- DDR4-3200 22-22-22: tAA = tRCD = tRP = 13.75 ns, tRAS 32 ns, tRFC 350 ns at 8 Gb [D, Micron 8Gb DDR4 Rev. N, Table 159/160];
- DDR5 16 Gb: tAA = tRCD = tRP = 16.0 ns, tREFI 3.9 µs [D, Micron 16Gb DDR5 die Rev D].

### 4c. Controller model parameters (queue depths and policies)

| Model | Read / write queue | Scheduler | Row policy | Read return | Source [C] |
|---|---|---|---|---|---|
| Ramulator 1 | `Queue.max = 32` each, plus actq and otherq | `FRFCFS_Cap`, cap 16 (FCFS, FRFCFS, FRFCFS_PriorHit selectable) | `Opened` (Closed, ClosedAP, Timeout with 50 cycles) | `pending` deque, depart = clk + read_latency | `R1:src/Controller.h:78-96,460`; `Scheduler.h:72-76,217-221` |
| Ramulator 2.0 | `ReqBuffer.max_size = 32` (enqueue tests `<=`, so 33 fit); priority buffer 512·3+32 | FRFCFS | Open or Closed (cap) | **One read served per tick** | `R2.0:src/base/request.h:49,60`; `src/dram_controller/impl/generic_dram_controller.cpp:73,298-318` |
| Ramulator 2.1 | `read_buffer_size` 32, `write_buffer_size` 32, priority 1568; write mode at 0.8 / back at 0.2 | `FRFCFS` or `FRFCFS-RowHit` | `Open` or `ClosedCAP` (cap 4) | All due reads drained per tick, in RD-issue order | `R2.1:src/ramulator/controller/controller_base.cpp:46-51,385-413`; `scheduler/impl/frfcfs.cpp:17-55`; `rowpolicy/impl/closed_cap.cpp:38` |
| DRAMsim3 | transaction queue 32, per-bank command queue 16 by default (8 in the HBM2 config) | Round-robin over per-bank queues, first ready | OPEN_PAGE | read_delay = RL + burst | `dramsim3@2981759:src/configuration.cc:222-226,342`; `src/command_queue.cc:36-45,178` |
| gem5 MemCtrl | Read 32 / write 64 by default (HBM presets 64/64) | frfcfs or fcfs | open_adaptive by default (HBM presets close_adaptive) | **Adds `static_frontend_latency` 10 ns + `static_backend_latency` 10 ns** to reads served by memory | `gem5@9d36889:src/mem/MemInterface.py:66-70`; `MemCtrl.py:93-100`; `mem_ctrl.cc:512,519` |
| U280 hard IP | 12-entry controller queue, 64-entry AXI reorder queue (both on) | Look-ahead activate/precharge; reorder favours open rows and different bank groups | "Dynamic open page" unless disabled | In order of arrival | [D] PG276; [C] HBMxci |

Gem5 is the only model with an explicit controller/PHY pipeline latency. The Ramulator versions
and DRAMsim3 return data `nCL + nBL` after the RD command, with zero frontend or backend
latency [C].

## 5. Fixed versus configurable; where a unit could go and what it must respect

**On the U280, the controller is fixed silicon.**
- **Configurable at IP generation:** address map, reordering, look-ahead, close-page, refresh mode, ECC, and switch on or off. Vitis's HMSS chose the values in §4a [C]. Whether a Vitis user can override them through the link configuration is [U].
- **Not reachable:** the scheduler and the return path. The only hook below the AXI port is PHY-only mode, which replaces the whole controller with user logic at DFI [D, PG276]. That is what DRAM Bender's U50 project does: it drives the HBM PHY at DFI with no scheduler (`dram-bender@ee802e6:projects/U50-HBM`, per the RTL review) [C].
- **Consequence:** a unit "in the controller" can be measured on this card only at P1, or at P5 with a hand-built controller.

### Hook points in Ramulator 1, 2.0 and 2.1

| Hook | Ramulator 1 | Ramulator 2.0 | Ramulator 2.1 |
|---|---|---|---|
| Configuration | `.cfg` key/values (`R1:configs/HBM-config.cfg`); policies chosen by editing enum defaults in headers | YAML (`R2.0:README.md:35,81`) | Python objects whose C++ wrappers are generated; YAML export for C++ use (`R2.1:README.md:162-212,778-808`) |
| What is fetched | Caller or frontend (Processor, gem5 wrapper) | Frontend interface; gem5 frontend | `External` frontend: `receive_external_requests(type, addr, source_id, callback, size_bytes)` returns false when the queue is full (`R2.1:src/ramulator/frontend/impl/external.cpp:18-24`) |
| Address mapping | `Memory.h` enum ChRaBaRoCo / RoBaRaCoCh (default RoBaRaCoCh, `R1:src/Memory.h:77-81`) | `IAddrMapper` in the **memory system** (`R2.0:src/memory_system/impl/generic_DRAM_system.cpp:50-51`); ChRaBaRoCo, RoBaRaCoCh, MOP4CLXOR, RIT variants | `IAddrMapper` moved **into the controller** (`controller_base.cpp:137`), plus `IChannelMapper` (cache-line interleave) at the memory system; RoBaRaCoCh, ChRaBaRoCo, MOP4CLXOR, RIT, PassThrough |
| Scheduling | Edit `Scheduler<T>` lambdas | `IScheduler::compare` / `get_best_request(buffer)` (`R2.0:src/dram_controller/scheduler.h:16-18`) | `IScheduler::get_best_request(ReqBuffer&, filter)`; sees every queued request (addr_vec, arrive, source_id, command) (`R2.1:src/ramulator/controller/scheduler/i_scheduler.h:21-23`) |
| Plugins | None; specialise `Controller<T>` (e.g. TLDRAM, SALP) | `IControllerPlugin::update(bool request_found, ReqBuffer::iterator& req_it)`, called after scheduling and **before** issue with a mutable iterator (`R2.0:src/dram_controller/plugin.h:20`; `generic_dram_controller.cpp:194-204`) | Observer-only: `pre_schedule()`, `on_issue(const Request&)`, `post_schedule()` (`R2.1:src/ramulator/controller/plugin/i_controller_plugin.h:20-29`). They can still inject commands with `priority_send`, as PARA does (`plugin/impl/para.cpp:54-62`) |
| Row policy | Enum | `IRowPolicy::update` | `IRowPolicy` with `try_upgrade_command` (RD → RDA) and PREpb injection (`rowpolicy/i_row_policy.h:24-38`) |
| New commands or request types | `Request::Type::EXTENSION` (`R1:src/Request.h:22-31`) | Edit C++ DRAM spec LUTs | Subclass a Python `DRAMStandard` and add `commands/*.h`; code is generated (`R2.1:README.md:976-1025`). New request types use the PUM controller on main (`pum_controller.cpp:14-21`) |
| Data payload | None | `void* m_payload` and `scratchpad[4]`, which no controller uses (`R2.0:src/base/request.h:35,39`) | **None** |
| HBM command bus | One command per cycle | One command per cycle (Generic controller) | Separate row and column command slots per cycle (`controller/impl/hbm_controller_base.cpp:16-21`). HBM3/4 adds rising/falling-edge rules and ACT/PRE pairing (`hbm34_controller.cpp:54-104`) |
| Python | None | None | nanobind exposes only `Simulation(config).run()` and stats (`src/ramulator/python/bindings.cpp:85-89`), **no per-cycle step** |

Other changes from 2.0 to 2.1, all [C] or [D]:
- **Write handling.** Read-after-write forwarding moved from a linear search to a hash set (`controller_base.cpp:143-153`), and writes are coalesced (`:161-170`).
- **HBM presets.** The 7-cycle HBM2/HBM3 presets were replaced by JEDEC-referenced ones.
- **New standards and refresh.** HBM4, LPDDR6, GDDR7, per-bank refresh and an HBM3/4 per-bank refresh were added.
- **Tests.** The README lists four test suites: smoke, latency-throughput, device timings and controller scheduling (`R2.1:README.md:415-645`).

After 2.1, main adds `Request.ingress_id` and a controller sequence `id`, a gem5 port-interleave
channel mapper, and the PUM controller (diff of `ramulator2@7bead6c` against `38c51d4`) [C].

**Where a unit hooks in Ramulator 2.1, by kind of unit** [I, from the interfaces above]:

| Kind of unit | Where it goes | What it sees |
|---|---|---|
| *Selection of what is fetched* | Outside Ramulator: the unit decides which 32 B or 64 B transactions to `send` | Only accept/reject and the completion callback |
| *Request reordering by the unit* | A custom `IScheduler` | The queue contents |
| *Read-path transform* | Timing only, since there is no data. Either a DRAM-standard subclass with `read_latency = "nCL + nBL + nXFORM"` (the base default is the expression `"nCL + nBL"`, `python/ramulator/dram/spec.py:81`), or a controller subclass with its own `tick()`. `retire_request` is protected and not virtual (`controller_base.h:135`) | Its throughput limit (one burst per beat) must be checked separately |
| *Command-level technique* | New DRAM command plus controller | As PiDRAM's RowClone, in simulation |
| *Different address interleave* | A custom `IAddrMapper` | About 25 lines, like `controller/addr_mapper/impl/ro_ba_ra_co_ch.cpp:17-26` |

**DRAMsim3 and gem5 for comparison.**
- DRAMsim3 has no plugin system. Changes go into `Controller::ClockTick` and `CommandQueue`. Its HBM model enables dual command issue by default (`dramsim3@2981759:src/configuration.cc:107-109`) [C].
- gem5's `MemCtrl` is subclassed (`HBMCtrl` manages "two pseudo channels of HBM2", `src/mem/HBMCtrl.py:32-44`), with QoS policies through `QoSMemCtrl` [C].

### What a controller-resident unit must respect

All items below are [I], drawn from the open RTL and the literature.

1. **No backpressure on read data at the controller core.** This holds in LiteDRAM, UberDDR3, ultraembedded and PiDRAM. A P4 unit must accept one DRAM burst per controller cycle, or sit behind a FIFO at the port.
   - Per-design rates: one LiteDRAM controller word per `rdata.valid`; PiDRAM 512 b per 10 ns.
   - U280 rate: 32 B per 450 MHz cycle per pseudo-channel.
2. **Order.** Per port, in order (U280, LiteDRAM). Inside the controller, data return in command issue order, which a reordering scheduler makes differ from arrival order (Ramulator 2.1 drains `m_pending` in depart order, `controller_base.cpp:385-401`). A unit below the reorder point therefore sees requests out of program order.
3. **Granularity.**
   - Selection below the DRAM transaction (32 B HBM, 64 B DDR5) saves nothing: an 8-byte write costs as much as 32 B on the U280 [D, PG276].
   - A bit-plane unit saves DRAM time only if the planes it skips are whole transactions, and ideally whole rows.
4. **Latency budget from published controller-side codecs:**

   | Codec | Added latency | Source [D] |
   |---|---|---|
   | BDI | 1 cycle | LCP, MICRO 2013 |
   | FPC | 5 cycles | LCP, MICRO 2013 |
   | Buddy Compression | +11 cycles | ISCA 2020 |
   | Compresso | 12 cycles: "8 cycles for buffering the cache line from DDR4, 2 cycles to process 17 bit-planes, and 2 cycles for the concatenation" | MICRO 2018 |
   | LZ-class (64 cycles) | Treated as too slow for the critical path | LCP, MICRO 2013 |

   The same codecs report area. SIMDRAM's transposition unit, horizontal to bit-sliced layout inside the controller, is 0.06 mm² [D].
5. **Order and coherence.** Read-after-write forwarding, write coalescing and the controller's ordering guarantees must survive. PG276 says the 12-entry queue "does not break Write/Read order dependency" [D].

## 6. Mapping to our harnesses

**Nearest stand-in: the memory-path harness.** The unit issues tagged read requests, receives
beats in per-tag order, and feeds a consumer through valid/ready. On the card it is an AXI
master at **P1**. In simulation it runs against `AxiReadMemory.hbm_u280`:
- 17 outstanding bursts, 86 + 0..8 cycles, per-ID in-order return, random interleave across IDs;
- or `hbm_u280_banks`: row | 16 banks | 1 KiB column, a 24-cycle same-row saving and a 16-cycle bank re-open cycle;
- sources: `agentsparse/hwtools/sim.py:162-292` [C] and the harness README.

The stream harness fits a P4 transform only if its stage is fully pipelined. The replay harness
does not apply.

**Differences a projection onto a real controller position must state.**

| # | Topic | Harness | Real controller position |
|---|---|---|---|
| 1 | **Position and clock** | 300 MHz kernel domain, 256-bit AXI bursts of 1–16 beats [M] | A P2–P4 unit runs in the controller domain: 450 MHz AXI / 900 MHz memory on the U280 [C]; DDR5/HBM3 controller clocks are [U]. It sees transactions after burst splitting (32 B or 64 B), not bursts. At P4 it must sustain the pseudo-channel peak: 14.4 GB/s, **1.5×** the harness's 9.6 GB/s per port (HBM3: 25.6 GB/s, 2.7×) [I]. A unit that keeps up with 1 beat per cycle at 300 MHz is not shown to keep up there. |
| 2 | **Round trip** | 287 ns [M] | The hard IP accounts for ≥ 122 ns with the switch on: PG276 110 memory clocks [D, C]. The DRAM core accounts for 16–44 ns (§4b). So ≈ 165 ns of the harness's round trip is platform: SmartConnect `interconnect1_0`, register slice `slice1_0`, the 300→450 MHz crossing and the kernel's own master [I; the split is U]. A P2/P4 unit sees only the controller + DRAM part. Little's-law sizing (credits, in-flight requests) taken from harness numbers overstates what a controller-side unit needs by about 2× [I]. |
| 3 | **Concurrency** | 17 outstanding bursts [M] | The HBM port accepts 64 [D]. The deployed HMSS SmartConnect on the kernel path reports `NUM_READ_OUTSTANDING=2` and its register slice reports 1/2 [C], which does not explain 17 either [U]. Inside a controller the bound is the queue: 12 + 64 on the U280 [D, C]; 32 in Ramulator, 32/64 in gem5 [C]. A P2/P3 unit's requests enter the reorder window. The harness unit cannot see bank state and cannot be reordered past the platform's 17. |
| 4 | **Ordering** | Each tag in order, tags interleaved freely and even mid-burst (`interleave_p`) — a worst case | The U280 returns everything in arrival order at the controller, whatever the ID [D, PG276]. The harness is therefore more permissive than the real port: a unit that passes the harness passes the port. A P4 unit below the reorder point sees **issue** order, which neither the harness nor the port shows. |
| 5 | **Backpressure** | The consumer may stall (`out_ready`, throttle modes) and the memory model waits | No P4 position allows that (§5.1). A projection must replace "consumer stall" with "unit must buffer or run at the burst rate". |
| 6 | **Bank model** | Default preset has none. Bank preset: row \| 16 banks \| 1 KiB column [C] | The deployed map is R(27:14) · BG1(13) · BA(12:11) · CA(10:6) · BG0(5) [C]. The 16 KiB row period agrees. The preset's "bank" (addr[13:10]) mixes a column bit with bank bits and misses the 32 B bank-group alternation [I]. Observed effects: the preset's 16-cycle bank cycle (53 ns) is close to tRC (48 ns at 2 Gb/s, Ramulator) [I]. Its fitted 24-cycle same-row saving (80 ns) is about 2.6× the DRAM page-state difference (Shuhai: hit to miss 14 cycles at 450 MHz = 31 ns), so most of the locality benefit on the card is controller behaviour (look-ahead, reorder queue), not DRAM physics [I]. Neither preset reproduces the 16 KiB-aligned multi-stream loss [M]. |
| 7 | **Writes** | Sink mode is read-only | Real controllers group reads and writes (watermarks 0.8/0.2 in Ramulator; read 64 / write 32 windows in LiteDRAM) and pay turnaround. The card's drain mode shows it: simulation is 1.24–1.59× optimistic [M]. |
| 8 | **Refresh, ECC, scrubbing** | Not modelled (the pricing profile keeps a 2 % residual) | 7 % refresh [D], and ECC scrubbing on in the deployed bitstream [C]. Its bandwidth is [U]. |
| 9 | **Switch** | One PC, direct port (HBM[0]) | Lateral traffic is capped at 50 % [D]. Multi-PC units need it stated. |
| 10 | **Area and timing** | Measured in FPGA LUTs at 300 MHz | A real controller unit is ASIC logic in a hardened block. The fabric number says nothing about it; the ASAP7 flow is the projection route, at the controller clock. |

## 7. Projection inputs

A first-order model of a unit at a controller position. The delivered rate of a read stream
is [I]:

```
rate = min( BW_pc · (1 - f_ref) · eta_bank(stream, map),            # DRAM / port bound
            N_q · B_req / (L_ctrl + L_dram(hit, miss mix) + L_unit), # occupancy bound (Little)
            R_unit )                                                  # the unit's own rate
```

The fixed transaction size B_tx enters through the request count: `requests = ceil(bytes / B_tx)`
for scattered selections.

| Coefficient | U280 HBM2 (value, tag) | HBM3 projection | DDR5 projection | How to measure or close |
|---|---|---|---|---|
| B_tx, DRAM transaction | 32 B [D] | 32 B [C, Ramulator] | 64 B [C] | Fixed by the standard |
| BW_pc, peak per channel | 14.4 GB/s [D] | 25.6 GB/s per PC at 6.4 Gb/s [I, from 819 GB/s per stack, JESD238 press release] | 19.2 GB/s per 32-bit subchannel at 4800 [I] | — |
| f_ref, refresh loss | ≈ 7 % [D] | 350/3900 ≈ 9 % for 8 Gb channels, all-bank [I, Ramulator]; less with per-bank refresh | 295/3900 ≈ 7.6 % at 16 Gb [I] | Card: latency histogram over time (Shuhai method) |
| L_dram, hit / closed / conflict | Shuhai: 7 cycles at 450 MHz (15.6 ns) per page step [D]; Ramulator 16/30/44 ns [C, I] | 13.8 / 33.1 / 49.4 ns [I, Ramulator; not primary] | 17.5 / 31.6 / 45.8 ns [I; Micron tAA = tRCD = tRP = 16 ns, D] | Primary HBM timings are [U] (paywalled JEDEC) |
| L_ctrl, controller + PHY fixed | ≈ 100 − 16 ≈ 84 ns with the switch off; ≈ 106 ns on (PG276 minimum minus DRAM hit) [I] | [U]; gem5's 20 ns is a modelling default, not a measurement [C] | [U] | Vendor talks; DRAM Bender at DFI on a U50 (§8) |
| L_fabric, platform (harness only, removed when projecting) | 287 − ≥ 122 ≈ 165 ns [I] | — | — | Card: an HLS or RTL probe with switch off vs on, as in Shuhai |
| N_q, requests the controller holds | 12 controller + 64 reorder [D, C]; port 64 [D]; harness 17 [M] | [U]; Ramulator 32 [C] | [U] | — |
| Banks × BG, page | 16 = 4 × 4, 1 KiB [D/I] | 16 per PC per SID × SIDs, 1 KiB [C] | x8: 32 = 8 × 4, 1 KiB [D, Micron] | — |
| Address map | RGBCG as deployed [C] | Vendor-specific [U]; Ramulator MOP4CLXOR as a stand-in | [U] (XOR hashing common, not documented) | Needed for eta_bank |
| eta_bank, bank efficiency of the unit's stream | From card sweeps [M] | Simulate the unit's address trace in Ramulator 2.1 with the target preset [I] | Same | Row hits, misses and conflicts per run |
| L_unit, R_unit | From the harness at 300 MHz (cycles, beats per cycle) | Convert to the controller clock through the ASAP7 run; budget 1–12 cycles from the literature | Same | Harness + ASAP7 |
| B_req, beats per request | From the harness counters (`beats_per_request`) | Becomes transactions per selection | Same | — |

**Known with values:**
- B_tx, BW_pc and f_ref for the U280;
- the deployed map and queue settings;
- Shuhai's page-state steps;
- the harness's 17 and 86.

**Measurable on the existing card:** loaded latency, refresh periodicity, and the effect of the
16 KiB alignment.

**Unknown:**
- primary HBM2/HBM3 core timings;
- L_ctrl and N_q of real DDR5 and HBM3 controllers;
- how the U280's 287 ns divides into SmartConnect and register-slice contributions;
- the origin of the 17.

### Proposal: a Ramulator-2.1-style timing backend for the harness

**Verdict: worth doing as an opt-in third memory preset, not as a replacement.** It turns the
bank and row behaviour from two fitted constants into a mechanism, and it is the only practical
route to stating eta_bank and L_dram for HBM3 or DDR5 targets.

**What it would take** (about two days of work; no bitstream; one new dependency to record in
`docs/INSTALL.md` and the lockfile):

1. **Build** Ramulator 2.1.0 (`38c51d4`) as `libramulator.so`.
   - Needs a C++20 compiler and CMake ≥ 3.14.
   - CMake fetches yaml-cpp, fmt and nanobind at configure time (`R2.1:README.md:99-103`), so pre-fetch them for an offline build.
   - Build in a dedicated environment such as `asparse-hw`. Not built or tested yet.
2. **Write a C ABI shim** of about 150 lines of C++, loaded through ctypes as the harness already does for XRT.
   - Functions: `create(yaml)`, `send(addr, is_write, tag) -> bool`, `tick(n)`, `drain() -> [(tag, depart)]`.
   - Reason: the Python bindings only run a self-driven simulation (`bindings.cpp:85-89`). Closed-loop coupling needs the `External` frontend plus `memory_system->tick()` (`R2.1:README.md:768-855`).
3. **Write `RamulatorReadMemory`** with `AxiReadMemory`'s `begin_cycle`/`end_cycle` contract, so `sim/env.py::AxiMemory` and the cocotb environment need no change. It does the following:
   - caps accepted AR at `max_outstanding` (17, the platform's, measured);
   - splits each burst into 32 B requests;
   - ticks Ramulator three times per 300 MHz kernel cycle, since the HBM clock is 900 MHz (`clock_ratio`);
   - adds fixed `front`/`back` latencies standing for the platform and controller pipeline that Ramulator lacks (fitted so the unloaded hit round trip is about 81–86 cycles);
   - reassembles beats per burst and returns bursts **in arrival order** by default, matching PG276, with per-ID order as an option;
   - keeps data in the harness's `mem` dict, since Ramulator carries none.
4. **Write a U280 address mapper**: a custom `IAddrMapper` of about 25 lines implementing R(27:14) BG1(13) BA(12:11) CA(10:6) BG0(5).
5. **Write an HBM2 1.8 Gb/s timing preset.**
   - `HBM2_2Gb` already matches the U280 pseudo-channel geometry: 16K rows, 4 BG × 4 banks, 32 columns of 32 B (`hbm2.py:190` against PG276 Table 1).
   - Add a subclass preset with tCK_ps 1111, scaling the 2000 Mbps n-values.
   - Mark it uncalibrated. JEDEC values are [U].
6. **Controller configuration.** Use `HBM12`, `read_buffer_size` 12 (or 64 to stand for the reorder queue; fit which), `FRFCFS-RowHit`, `Open` row policy, `AllBank` refresh. Add the row hit/miss/conflict counts to the run's counters.
7. **Calibrate and validate on records already on disk.**
   - Fit `front`/`back` on one unloaded point.
   - Hold out the rest:
     - the stride and window sweeps;
     - the 16 KiB-aligned 2- and 4-stream points (0.943 and 0.942 on the card), which neither current preset reproduces;
     - single-beat scattered requests;
     - the credit-limited sweep;
     - drain mode, since Ramulator models read/write switching.

**What it would buy:**
- a mechanism for the effects the current presets miss or fit: multi-stream bank conflicts, bank-group alternation, refresh stalls, read/write turnaround;
- per-run row-hit/miss/conflict counts;
- a stated projection: swap the DRAM preset (HBM3, DDR5, LPDDR5) and controller parameters (queue depth, scheduler, map) while holding the unit's request stream fixed. That answers "what would this unit's traffic cost behind a DDR5 or HBM3 controller" with L_ctrl kept as an explicit, labelled input.

**What it would not buy:**
- the Xilinx controller's actual reorder and age policy, or the 64-entry AXI queue's behaviour. Ramulator's FR-FCFS is a stand-in;
- the HMSS and SmartConnect latency (still fitted);
- the origin of the 17;
- any data-path or area information;
- primary-source HBM timings.

Its results stay T1 memory-model tier. Simulation speed is [U]: the per-cycle Python loop (about
20 k cycles/s today) probably remains the bottleneck. Measure it before choosing it as a
default.

**A cheaper first step** (half a day, no shim): log the harness's AR stream and replay it
open-loop through Ramulator's trace frontends. That yields row-hit statistics for a stream
under each map and preset, which is enough for eta_bank, but not the closed-loop timing.

## 8. Open questions and how to close them

1. **Where do the 17 outstanding bursts come from?**
   - The port accepts 64 [D]. The SmartConnect and register slice on the kernel path report 2 and 1/2 [C], which cannot be literal limits given the 17 [M].
   - To close: run a card sweep with 2 and 4 AXI IDs on one port, look in `occ_history` for a step at 16 (FIFO depth) versus 17, and read the SmartConnect's elaborated parameters in the kept routed checkpoint.
2. **How do the 287 ns split?**
   - To close: the Shuhai-style method of a pointer-chase probe with the switch disabled. That needs a link-config override, if Vitis allows one [U].
   - Alternatively, compare against the 289 ns HLS figure (HBM Connect), which suggests the platform path dominates.
3. **What causes the 16 KiB-aligned multi-stream loss?** Test it through the Ramulator backend under the deployed map and the reorder queue (a 12- vs 64-entry stand-in) before more card time.
4. **What are the HBM2/HBM3 core timings?**
   - JESD235D and JESD238 (paid) or a vendor datasheet under NDA.
   - Ask a contact at an HBM vendor or at AMD whether the U280 stack's tRCD, tRP and tCL can be shared.
   - Until then, carry the Ramulator / gem5 / DRAMsim3 spread as an uncertainty band (HBM3 tRCD 14 vs 19.4 ns).
5. **What are a real DDR5/HBM3 controller's L_ctrl and queue depth?**
   - These are not public. Look in vendor IP briefs (Synopsys, Cadence, Rambus) and in Hot Chips controller talks.
   - DRAM Bender's U50 HBM2 PHY-level path could measure PHY + DRAM latency without a controller. It drives the Xilinx PHY at DFI, a different card class but the same HBM2 generation.
6. **Can the HMSS controller options be overridden from a Vitis link** (reorder off, switch off, close page)? UG1700 and the HMSS IP documentation do not say [U]. Try it in a link-config experiment.
7. **What does ECC scrubbing cost in bandwidth?** `ECC_SCRUB_PERIOD=0x32` in units of 256 memory clocks [C, D for the unit]. A sustained-read card run with scrubbing on (the default) could show periodic gaps.

## 9. Sources

| Source | What it contributed | Trust |
|---|---|---|
| Ramulator 2.1.0 (`ramulator2@38c51d4`) source and README | Controller structure, queues, FR-FCFS variants, row policies, refresh scopes, HBM dual issue, presets, extension points | High for what the model does; timing presets are partly "Guesstimate" per the source comments |
| Ramulator 2.0 (`ramulator2@be93be7`) | 2.0 interfaces and differences (mutable plugin, mapper in memory system, 33-entry off-by-one, one read per tick, HBM presets with TODO) | High for the code; its HBM timings are unusable |
| Ramulator 2 main (`7bead6c`) | PUM controller, ingress_id | High; post-release |
| Ramulator 1 (`ramulator@214f635`) | Queue 32, FRFCFS_Cap 16, Opened, RoBaRaCoCh, HBM gen-1 preset | High; legacy |
| DRAMsim3 (`2981759`) | Per-bank queues, HBM dual command, HBM2 legacy config | Medium (2021, legacy channel mode) |
| gem5 (`9d36889`) `src/mem` | Static 10 + 10 ns controller latency, HBM2/HBM3 presets with stated sources | Medium; presets are rounded |
| HBMxci and the `ulp.bd` / `bd_85ad.bd` of the group's link | Deployed address map, reorder, look-ahead, refresh, ECC, switch, clocks and HMSS wiring | High; generated by the vendor tools for the bitstream actually used |
| AMD PG276 (2025-12-17), PG310, UG1700, UG1314, DS963, UG1120, UG1399 | Port limits, queue depths, latency table, refresh, address map, switch | High (vendor), with gaps (no page size, no internal latencies) |
| Shuhai (FCCM 2020; TC 2021) | Page hit/closed/miss latencies, the default RGBCG map, switch penalty | High; RTL measurements on the U280 |
| HBM Connect (FPGA 2021); "When HLS Meets FPGA HBM" (arXiv 2010.06075) | Vitis-path latency of 289 / 229 ns, per-PC bandwidth | Medium-high |
| Lu et al. (FPGA 2021); Li et al. (arXiv 2010.08916) | A conflicting 108 ns; clock not stated | Low-medium (methods differ) |
| Micron 8Gb DDR4 Rev. N; Micron 16Gb DDR5 die Rev D | DDR4 and DDR5 timings | High (primary datasheets) |
| JESD238 press release; JESD235A/B/C press pointers | HBM3 16 channels / 32 PCs, 6.4 Gb/s, 819 GB/s; HBM2 rates | Medium (press, not the standard) |
| LiteDRAM, UberDDR3, ultraembedded, PiDRAM, DRAM Bender, SoftMC (commits in the header) | Open controller structure, queues, interfaces, insertion points, the PiDRAM technique interface, DRAM Bender HBM2 at DFI on a U50 | High for structure; key lines re-checked in the source |
| LCP, Compresso, Buddy, BPC, SIMDRAM, Ambit, GS-DRAM, Impulse, EDEN, ComputeDRAM, Proteus, RecNMP, AxDIMM, HBM-PIM, AiM, CXL-PNM (citations below) | Positions, interfaces and latency/area budgets of logic in or near controllers | Medium; values taken from the papers' text, not re-verified |
| Harness README and `agentsparse/hwtools/sim.py`, `estimators/hbm_pricing.py` | The group's measured 17 / 86, bank effects, current memory models | High for the group's own measurements |

**Literature references:**

| Short name | Reference |
|---|---|
| Impulse | Carter et al., HPCA 1999; Zhang et al., IEEE TC 50(11) 2001 |
| GS-DRAM | Seshadri et al., MICRO 2015 |
| LCP | Pekhimenko et al., MICRO 2013 |
| MemZip | Shafiee et al., HPCA 2014 |
| Compresso | Choukse, Erez, Alameldeen, MICRO 2018 |
| Attaché | Hong et al., MICRO 2018 |
| Buddy Compression | Choukse et al., ISCA 2020 |
| Bit-Plane Compression | Kim et al., ISCA 2016 |
| SIMDRAM | Hajinazar et al., ASPLOS 2021 |
| Ambit | Seshadri et al., MICRO 2017 |
| ComputeDRAM | Gao et al., MICRO 2019 |
| EDEN | Koppula et al., MICRO 2019 |
| Proteus | Judd et al., ICS 2016 |
| RecNMP | Ke et al., ISCA 2020 |
| AxDIMM | Ke et al., IEEE Micro 42(1) 2022 |
| HBM-PIM | Kwon et al., ISSCC 2021; Lee et al., ISCA 2021 |
| AiM | Lee et al., ISSCC 2022; Hot Chips 34 poster |
| CXL-PNM | Samsung, Hot Chips 35 2023 |

No open HBM or CXL type-3 controller RTL was found. "OpenHBMC" is a HyperBus controller and
openHMC is for the Hybrid Memory Cube [D].

---

## Summary (phone-length)

**The spot.** A memory controller always has the same pipeline: port, address map, queues,
FR-FCFS-style scheduler, timing-checked command generator, refresh, and a fixed-latency PHY
return. A unit can select what is fetched (before the scheduler), steer the commands, or
transform data on the return path. On the return path it gets one DRAM burst per controller
cycle, with **no backpressure**, in command issue order. Published controller codecs spend
1–12 cycles there.

**On our U280 the controller is hard IP.** The Vitis link configured it as follows [C]:
- row-bank-column map with bank-group interleave (row from addr[14], so a 16 KiB period);
- 64-entry reorder queue and look-ahead on;
- switch on, ECC with scrubbing, refresh every 3.9 µs.

It has two vendor limits that matter:
- it returns everything in arrival order regardless of ID;
- it accepts 64 reads per port.

It cannot be modified. Only PHY-only mode, which replaces the controller, gives access below the
port.

**What the harness misses.** Our harness sits at the port, at 300 MHz. Its 86-cycle (287 ns)
round trip is about 165 ns platform, ≥ 122 ns hard IP and only 16–44 ns DRAM. Its 17
outstanding requests come from somewhere in the platform; the port takes 64. A projection to a
controller position must state:
- the faster beat rate (1.5× on the U280, 2.7× for HBM3);
- the shorter latency;
- the controller's queue in place of 17;
- arrival-order (not per-tag) returns;
- no-stall consumers;
- refresh, ECC and write turnaround.

**Coefficients.** Transaction size (32 B HBM, 64 B DDR5), peak per channel, refresh loss,
DRAM hit/miss latency, controller fixed latency (**unknown** for real DDR5/HBM3), queue depth
(**unknown**), and address map (**unknown** outside the U280). Primary HBM core timings are
paywalled, and the simulators disagree, for example HBM3 tRCD 14 vs 19.4 ns.

**Recommendation.** Add an opt-in Ramulator-2.1 timing backend behind the existing
`AxiReadMemory` interface:
- a C shim, a U280 address mapper, an HBM2 1.8 Gb/s preset, and fitted front/back latencies;
- validate it on the card records already on disk, especially the unexplained 16 KiB-aligned stream loss;
- use it to project the same request stream onto HBM3 and DDR5 presets, with controller latency kept as a labelled input.
