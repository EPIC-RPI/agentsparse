from agentsparse.harness.lib.model.asp_fx_stream import fx_stream, latency, period
from agentsparse.harness.lib.model.fable5_fx import recip_q, rsqrt_q


def test_results_in_order_and_cycle_counts():
    items = [(3, 0), (1 << 47, 63), (12345, 7)]
    assert fx_stream(items, rsqrt=False) == [recip_q(*i) for i in items]
    assert fx_stream(items, rsqrt=True) == [rsqrt_q(*i) for i in items]
    assert (latency(False), latency(True)) == (23, 32)
    assert period(False) == latency(False)
