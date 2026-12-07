# Testbench recipes

Short recipes for cocotb testbenches written against `agentsparse.flow.tb.Bench`. Its
timing discipline is the one every recipe keeps: **drive just after the falling edge, decide
at `ReadOnly`, move on with the next falling edge.** A testbench that leaves that grid
(a `Timer` step, an `await RisingEdge`) and then drives a clocked input can lose a pulse:
the write lands between two falling edges, and if no rising edge falls inside that window
the design never samples it. No error is raised; a later check fails far from the cause.

## Bench: reading a combinational output

A combinational read port (a histogram bin, a register file, a lookup table) is read by
setting its address and looking at the output once it has settled. Do it on the grid, one
read per clock, with `Bench.peek` (`agentsparse/flow/tb.py`): it drives the inputs just
after a falling edge, reads the output at `ReadOnly` (every combinational path settled for
those inputs) and returns on the next falling edge, so whatever the testbench drives next
is on the grid again.

```python
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge

bench = Bench(dut)
await bench.start(idle={"clear": 0, "rd_bin": 0})
...
counts = [await bench.peek({"rd_bin": b}, "rd_count") for b in range(N_BINS)]
dut.clear.value = 1           # on the grid: the next rising edge samples it
await FallingEdge(dut.clk)
dut.clear.value = 0
```

`bench.peek(drive, read, signed=False) -> int` reads one output;
`bench.peek_many(drive, reads, signed=()) -> dict[str, int]` reads several in the same
`ReadOnly` (all settled there), still in one clock.

Do not read with `await Timer(1, unit="ns")` steps: after N of them the testbench sits at
an arbitrary time inside a cycle (and may have crossed rising edges), so the `clear` above
would be driven off the grid and can be missed. If a faster read is needed (all bins in one
cycle), read several outputs in the same `ReadOnly` (they are all settled there), never by
stepping time. A read costs one clock, so take the cycles from the testbench, not from the
design's latency, when you `report()` throughput.

Tested in simulation, against the `Timer`-step read that loses the clear:
`tests/test_testbench_recipe.py`.

## Bench: the protocol monitor is on by default

Every stream `Bench.send` or `Bench.receive` drives is watched by the handshake rules of
`agentsparse/harness/lib/protocol.py` from the first call to the end of the test: **V1**
valid dropped without a transfer, **V2** payload changed while `valid && !ready`, **V3**
`last` changed while stalled. The payload is the fields the call names
(`receive("out", n, fields=("data", "keep"))`, the keys of `send`'s dicts, else `data`),
so name every field. The first violation fails the test at its cycle:

```
ProtocolError: V2 cycle 4 keep_filter.out: payload changed while stalled: (0x0, 0x0) -> (0x71e5, 0x1)
```

That line is an output whose payload depends on its own ready (`out_data = out_ready ?
data_q : '0`, a "quiet bus"), which the golden comparison cannot see because the value is
right at the transfer. It shows only while the output is stalled, so stall every output
at least once (`stall_p`, or `stalls` from `pattern`). `bench.monitor.summary()` gives the
beats and stalls each stream saw. `Bench(dut, protocol=False)` turns the monitor off;
`agentsparse.harness.lib.monitor.attach` adds rules on other streams, FIFOs or AXI ports.
The monitor samples at `ReadOnly` after the falling edge, the settled point of both the
falling-edge discipline above and a testbench that drives just after the rising edge.

Tested in simulation (a correct stage passes, a quiet bus and a dropped valid fail):
`tests/test_monitor_bench.py`.

## Reporting from several tests

`report()` may be called by every test of a bench; `asp regress` folds the calls of one
bench into its one `sim_rtl` record (`agentsparse.flow.tb.fold`):

| Metric | Folded as |
|---|---|
| `cycles`, `elems`, `vectors` | **added** over the calls |
| `cycles_per_elem` | **recomputed** from the added `cycles` and `elems`, never added or averaged |
| `latency_cycles` | the **largest** call's |
| a metric whose calls declare its fold (`report(..., fold={"bytes_read": "sum", "max_err": "max", "port_efficiency": ("mean", cycles)})`) | **added** (`"sum"`, a count; refused for a ratio's unit: `fraction`, `ratio`, `x/y`), the **largest** or **smallest** call's (`"max"`, `"min"`), or the **weighted mean** (`("mean", weight)`, a finite weight >= 0: a ratio weighted by its denominator is the summed numerator over the summed denominator); every call that reports it declares the same kind |
| anything else (`max_err`, a figure a test computed) | must **agree**: calls that give different values are **refused** |

Agreement is exact: a float that differs in its last bit differs (`0.1 + 0.2` against
`0.3`); NaN agrees with NaN; a bare value agrees with the same value given with a unit
(`3` and `(3, "count")`, kept with the unit); two units differ. An error metric
(`max_err`, a mismatch count of the worst case) folds by `"max"`, never by a mean, which
would average the worst test away. Beyond the ratio units it refuses to add, a declared
fold is trusted as declared: the fold cannot tell a count from a figure that must not be
added.
The operator harness's `report_traffic` declares its traffic metrics: `bytes_read`,
`requests`, `res_active_cycles` and `preamble_cycles` add (with `per_elem`, they are
weighted by each call's items), `beats_per_request` is weighted by the requests,
`port_efficiency` by the cycles and `active_port_efficiency` by the active cycles, so each
folded ratio is the summed beats over its summed denominator. Two tests that each call
it fold into one correct record.

Because the ratio comes from the sums, `cycles` and `elems` come together: when any call of
a bench reports `elems`, a call that reports one of the two without the other is refused,
and so is a `cycles_per_elem` reported beside them. Any other metric whose calls
disagree is refused too (`tb/<module>: report() calls disagree on max_err (max_err = 0, 3):
...`): one call's figure is not the bench's. In every case the bench's run fails with the
rule (`tb/<module>: report() call(s) 1 of 2 give cycles or elems without the other ...`)
and **no record is written**: it is the bench that is wrong, not the design. Report the
count of items a test checked, with no rate, as `report(vectors=n)`, never `elems=n` (three
lane-group benches did so on 2026-11-27 and were refused; the refusal names this fix);
report throughput from the tests whose cycles you counted, each with its own `cycles` and
`elems`; report any other metric once (from the test that measures it, or folded by the
bench itself: the largest error over its tests), or declare how it folds.

Found 2026-11-27: one test of a lane-group bench reported `elems` without `cycles`, another
both, and the record's `cycles_per_elem` came out about a fifth of the true value.
Tested in `tests/test_tb_fold.py`. The operator harness's unit-level records (`asp harness
sim --level unit`) fold the same calls by the same rule (contract `harness.md`). Before
2026-11-27 a metric whose calls disagreed kept the last call's value, with a note; the
refusal was adopted on 2026-11-27. No library bench or starter reported such a
metric (each reports once, or counts and `latency_cycles` only); `report_traffic`, whose
per-call ratios differ between tests, declares its folds instead.
