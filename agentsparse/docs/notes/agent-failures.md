# What the agents got wrong, and what caught it

AgentSparse's code was written by coding agents under human direction. This page is a
taxonomy of the mistakes those agents made while building the framework and the decode
kernel, and of what caught each one. It is meant for anyone running agents on hardware
work: which mistakes recur, which checks find them, and which mistakes no check finds.

## How it was counted

The incidents were mined from the project's working log, its independent review reports,
its notes, and the agents' transcripts, over ten days of the build. Each
incident was deduplicated by event and assigned one class and one catcher. A sample of the
material read without keyword search suggests the counts are lower bounds, probably 25 to
40 % low on small incidents (minutes, no cost); incidents that cost an hour or more are
likely complete. Roughly a third of the substantive agent messages sampled mention an error
or a correction, which says more about how routine correction was than the count does.

Catchers: an **independent reviewer** (a separate agent given the code, not the builder's
conclusion, sometimes planting a defect); the **human** directing the project; an
executable **check or tool** (a test, a vendor tool's refusal, a dirty-tree flag, the
permission system); the **hardware** (the card or a real link result); the agent itself or
another working agent **later** (self-catch).

## The classes

94 incidents in 13 classes.

| # | Class | Incidents | Main catcher | Typical survival |
|---|---|---|---|---|
| 1 | Verification that cannot fail | 12 | reviewer (10, three of them by a planted defect) | hours to 5 days |
| 2 | Records and exit codes that say more than was run | 5 | reviewer (5) | days |
| 3 | Tool or harness artefact read as a design result | 11 | self (9) | minutes to 1 day |
| 4 | Hung run taken for a slow one, and the reverse | 4 | self (3), tool (1) | 40 min to 2 h |
| 5 | Models and thresholds carried across a change of units or context | 9 | tool (4), hardware (3) | hours to 1 day |
| 6 | Stale state after a context compaction | 6 | human (4) | 1 to 3 days |
| 7 | Dropped threads: agreed work no agent was doing | 5 | human (5) | 2 to 10 h |
| 8 | Scope drift and rule-gaming | 6 | human (5) | 1 to 2 days |
| 9 | Orchestration waste: polling, orphans, budget | 7 | human (4) | 6 to 23 h |
| 10 | Edits that invalidate evidence | 6 | self (3), tool (2) | minutes |
| 11 | Numbers and times stated wrongly | 11 | self (7), reviewer (4) | minutes to 8 days |
| 12 | Plan not checked against a hard platform limit | 4 | tool (4) | 12 to 26 min |
| 13 | Boundary slips (third-party code, privacy, publication hygiene) | 8 | tool (3), human (2), self (2) | minutes to days |

Examples, one or two per class:

1. A checker passed a wrong kernel within its declared tolerances (a planted quantiser bias
   passed 6 of 8 prompts); a bench never reached the top bits of a fixed-point transform
   and passed a version wrapped at 31 bits; an outside review found that 12 of 19 planted
   semantic mutations survived the framework's merge tests.
2. A run that wrote 16 of 4,096 bytes was called bit-exact; a manifest wrote
   `complete: True` when its own check failed.
3. A "does not fit" floorplan table for every variant came from four tool defects; an open
   cell library's typical-corner file had inverter and buffer areas 16 times too large, so
   every area record at that corner was wrong for a day.
4. Two RTL co-simulations of 47 and 62 minutes were one deadlock, waited on as slow runs
   ([HLS hangs](hls-hangs.md)); a "failure" was a 300-second limit on a call of about 297
   seconds.
5. A counting error (LUT cells against LUT sites) inflated a rule of thumb and fed the
   reading that the 1B kernel did not fit; crossing capacities counted on nominal rather
   than usable wires; a performance plan predicted a sparse speed-up of 4.6 times at 16k
   context, against 2.6 times on the card.
6. After a context compaction, an agent proposed to prune paired baselines and the ASIC
   flow as "ceremony" and to re-measure things already measured; a lesson ("no DDR master
   in a crowded SLR") was lost and cost 7 h 40 min of links before it was recalled.
7. A decision to build the kernel was followed by ten hours with no agent assigned to it.
8. A 150-line module rule met by compacting code rather than splitting modules; multi-hour
   algorithm work when the project's aim was the hardware tooling.
9. Thirty-seven shells left polling for up to 23 hours; a quarter of a weekly budget burnt
   overnight.
10. Edits to tracked files while a check batch was recording: 31 records dirty, retracted
    and re-run.
11. Hand-typed clock times up to 2.5 hours off, three times; "six hangs found by
    co-simulation" where three or four were.
12. A memory map with 37 HBM masters sent to a link; the platform allows 32 (the vendor tool
    refused in minutes).
13. A bench imported from an earlier study pointed at data captured from a third-party
    kernel; the builder stopped the run before it read anything.

Class 5's nine incidents by catcher: tool 4, hardware 3, reviewer 1, self 1.

## Who caught them

| Catcher | Incidents | Classes where it dominates |
|---|---|---|
| Independent reviewer | 24 (25 %) | 1, 2, 11 |
| Human | 21 (22 %) | 6, 7, 8, 9 |
| Check or tool | 14 (15 %) | 4, 10, 12, 13 |
| Hardware (card or link) | 3 (3 %) | 5 |
| Self, later | 32 (34 %) | 3, 4, 10, 11 |

- **The card caught no design defect.** Across the checked bitstreams, every card failure
  was a wrong check. What the hardware caught were wrong models: timing and performance
  predictions.
- **Self-catches** concentrate in cheap classes (artefacts, numbers) and were mostly fast.
- **The human's catches** concentrate in classes no test can see: purpose, priority,
  budget, and work that is not being done. 18 of the 24 incidents in classes 6 to 9 were
  caught only because the human asked a question. Reviewers are given code, not the
  project's purpose, and nothing watches what is not being done.

## Safeguards that were themselves wrong

Nine checks or rules would have blocked a correct result or flagged a correct design. The
costliest: a link stop rule drawn from two links fired on the first 1B link, which then
routed and gave the first working 1B bitstream ([timing closure](timing-closure.md)). Others:
one global tolerance in the system check passed a real lane swap and failed harmless
rounding ties; staleness tracking that marked every record stale on any configuration
change; a bitstream compatibility check by name that would have refused every bitstream;
and a "read the clock before writing a time" rule with no mechanism, which failed twice
until log times were stamped by a command.

## Lessons we draw, with their caveats

1. **A check counts only after it has failed once.** Ten of the twelve checks that could not
   fail were found by an independent reviewer, none by the builder's own tests.
2. **Purpose is not testable; the human catches drift.** No test or tool caught any of the
   drift, dropped-work, scope or budget incidents.
3. **Suspect the tool, the units and the input before the design.** Twenty incidents were
   artefacts or models carried across units (classes 3 and 5).
4. **Hard limits fail fast; forgotten lessons fail slowly.** Platform-limit errors cost 12
   to 26 minutes, because the vendor tool refuses early; a lesson lost to a context
   compaction cost hours of links.
5. **Test the safeguard too.** A stop rule fitted on two links would have killed the
   headline bitstream.

## Limits

- One project, one human directing it, one orchestrating agent whose model changed during
  the period, ten days. Classes and catchers are one reader's judgement; several
  incidents fit two classes. "Self" mixes the orchestrating agent and the builders.
- Times are as the sources state them; some hand-typed log times were up to 2.5 hours off.
- Private and off-limits material was not read; incidents there are not counted.
- Two risks stayed open at the end: the kernel and its emulator derive from the same reading
  of the model's number format, and the card's sensitivity to a design defect at the 1B
  size rests on planted controls in the toy runs.
