# Stream example walkthrough

The units are the harness's own (agentsparse/harness/stream/walkthrough.md).

## st_starter

**What it does.** (Starter: a copy of the stream baseline.) Takes the input frame one word
per cycle through a registered skid stage and re-cuts it from `IN_W` to `OUT_W` bits.

**Why this shape.** Replace with the unit's reason for existing.

**Timing.** 1 cycle from an input handshake to `out_valid` (3 when packing, from the word
that completes a packed word: `asp_width`'s register and the FIFO's); one word per cycle.
