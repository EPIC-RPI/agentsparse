from agentsparse.harness.lib.model.asp_rst_bridge import bridge


def test_bridge_is_rst_n_one_cycle_late():
    assert bridge([0, 0, 1, 1, 0, 1]) == [None, 0, 0, 1, 1, 0]
