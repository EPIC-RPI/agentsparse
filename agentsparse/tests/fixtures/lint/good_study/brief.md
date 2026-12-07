# Brief

Zero every element of a stream of signed DATA_W-bit integers whose magnitude is below a
static threshold, flag the survivors, and count them. One element per cycle, no stalls
beyond those the consumer imposes.

This study is the reference example for the understandable-hardware contract
(`docs/contracts/hardware-style.md`): small, but every rule is met.
