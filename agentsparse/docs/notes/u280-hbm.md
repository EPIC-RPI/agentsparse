# What the U280's HBM ports gave us

The Alveo U280 has 8 GiB of HBM2 in 32 pseudo-channels of 256 MiB, all reached from SLR0,
plus two DDR4 banks. A decode kernel for a small LLM is bound by how fast it can stream
weights and K/V bytes, so the port rates decide its speed. This page collects what we
measured on our card, with our own masters, and what the platform enforced. The
framework's memory planner, [`asp memplan`](../memplan.md), uses these numbers; this page
says where they came from and what they cost to learn.

All measurements are on one U280 with the `xilinx_u280_gen3x16_xdma_1_202211_1` shell,
Vitis and Vivado 2023.2.2 and XRT 2.16. Tier words: *card* (measured on the card), *link*
(a routed link's reports), *model* (a cycle model or simulation), *published* (vendor or
paper figure, cited).

## What the card documents

From the vendor's HBM guide (AMD PG276) and the shell's platform file (published, and read
from the platform): each pseudo-channel has a 256-bit AXI port on the HBM side at 450 MHz,
14.4 GB/s raw; ports accept at most 16-beat bursts; a port that reaches a pseudo-channel
outside its own pair goes through a lateral switch whose traffic is capped at about half the
bandwidth. A 256-bit kernel master at 300 MHz can move at most 9.6 GB/s, 67 % of a
pseudo-channel's raw rate.

Our designs bind each master to exactly one pseudo-channel and keep its data there, so no
request crosses the lateral switch. We have not measured lateral traffic.

## What one port gave us

| What | Value | Tier |
|---|---|---|
| one 256-bit master, plain sequential read, 300 MHz | 0.969 beats a cycle, 9.3 GB/s | card |
| the same port streaming int8 weights into a dense matrix-vector unit | 0.999 beats a cycle | card |
| memory-path harness, one pseudo-channel: 16-beat bursts / scattered 4-beat / scattered 1-beat | 0.998 / 0.69 / 0.21 of a beat a cycle | card |
| read bursts in flight through the platform, one port | 17, whatever the master's credit depth | card |
| round trip, unloaded / with 2 streams / with 4 streams | 86 cycles (287 ns) / 120 / 150-261 | card |
| several streams in one pseudo-channel that start a multiple of 16 KiB apart | 0.943 (4 streams), 0.864 (8 regions on one bank); a 1 KiB pad restores 0.992-0.999 | card |
| read and write through one port | 0.8 beats a cycle | card |

What follows for a design: lay out each port's data as long sequential streams of 16-beat
bursts, never gather, and offset regions that are read at the same time in one
pseudo-channel so that they do not share a bank. The pseudo-channel's map is row, bank,
column with 16 banks of 1 KiB pages, so one 16 KiB block is one row in every bank.

These rates agree with published benchmarks of the same card where they overlap (9.3 GB/s
against 9.2 GB/s per pseudo-channel for 256-bit HLS masters; see
[related work](related-work.md)).

## What the platform enforced

- **At most 32 HBM masters per kernel.** Two links with 37 and 33 HBM masters were refused
  by `v++` in the block design, within minutes, with "You have run out of port connections
  on /hmss_0". The platform keeps one port of the HBM subsystem, and a master that shares a
  pseudo-channel with another still takes its own port. Neither our memory planner nor the
  floorplanner counted ports at the time; the vendor tool was the first to say so. Plan the
  master count before anything else.
- **No DDR master in a crowded SLR0.** A link with six small masters on DDR[0] routed, but
  the DDR controller's clock failed in an SLR0 at 94.6 % of its slices. That clock is the
  platform's and `v++` cannot scale it, so the link wrote no bitstream. The same design with
  every master on HBM met 300 MHz. Removing the DDR controller also freed about 50k LUT of
  platform logic in SLR0. We now bind every master to HBM.
- **The host's own path to one pseudo-channel costs wires.** When a kernel master shares
  the pseudo-channel the host uses through the platform's switch (HBM[12] on this shell),
  the platform builds a switch path whose crossing nets doubled in our links (inferred from
  two links; rebinding was judged not worth a link). With 32 masters, one of them must
  share it.
- **All ports sit in SLR0.** So do the platform's HBM subsystem (about 57k LUT) and every
  memory adapter. SLR0's density, not the ports' rate, limited our clock
  ([floorplanning](floorplanning.md)).

## What the full kernel got (1B decode kernel, 22 weight ports, 8 K/V ports)

- **Weights.** Each weight port carries one sequential stream per token. Per phase on the
  card (first 1B bitstream, 262.6 MHz; cycles derived from the sequencer's trip counts), the
  phases that stream weights took 1.5 % (LM head) to 14 % (MLP) more cycles
  than their beats at one beat a cycle per port. The weight stream itself was not the
  bottleneck; the element-wise work between streams was.
- **K/V reads.** The card's cycle counters (a bitstream with counters, 275 MHz) gave 0.97 of a beat a cycle on the page-summary
  stream and 0.987 on dense frames. Page fetches ran at 0.60, and the cause was the
  attention engine's consumer (a key-side splitter taking a beat every two cycles with no
  buffer in front), not memory. A cycle model of the read path with a ready consumer gives
  0.96-0.99.
- **The adapter is not a limit.** A 16-beat request leaves the K/V memory task as 16
  single-beat addresses; TAPA's memory adapter merges contiguous addresses back into one
  16-beat AXI burst, at a cost of about 17 cycles of latency per burst and no loss of rate
  (model, consistent with the card's dense rate). The model puts the first-beat latency at
  80-130 kernel cycles.
- **Capacity was never the constraint.** At 65,536 tokens of context the design plan
  (derived, not measured) uses about 2.2 GB of the 8 GiB; the weight ports are 87 % empty. The binding resource is the number
  of ports and their rate.

## Host to card

Measured on the same card: host to card 12.4 GB/s and card to host 13.1 GB/s over PCIe,
plus about 19 microseconds per sync; a kernel call with card-resident operands costs about
11 microseconds of dispatch. This is why the decode kernel runs many decode steps per call
with token feedback on the card.

## Limits

- One card and one shell; the 32-master limit is of this shell.
- We never ran our masters across the lateral switch, never measured DDR, and never ran a
  512-bit master through our own shell (published figures put a 512-bit master at about 1.4
  times a 256-bit one per pseudo-channel at 300 MHz).
- Simultaneous read and write on one pseudo-channel at rate was not measured with our
  masters beyond the single-port figure above.
- The aggregate rate of many of our masters at once was measured only inside the decode
  kernel (per-phase cycles, per-port counters), not with a dedicated bandwidth test.
- No energy or power figures: the card's power readout was not usable during this work.
