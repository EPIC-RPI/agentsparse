from agentsparse.harness.lib.model.asp_adder_tree import (
    adder_tree,
    pack,
    pipeline_trace,
    stages,
    sum_width,
)


def test_sum_and_widths():
    assert adder_tree([0x7F, 0x80, 0xFF], 8) == 127 - 128 - 1
    assert sum_width(40, 8) == 14 and sum_width(1, 8) == 8
    assert stages(1, 2) == 1 and stages(8, 2) == 2 and stages(40, 2) == 3 and stages(5, 1) == 3


def test_all_ones_at_forty_lanes():  # the case a copied fan-4 tree lost
    assert adder_tree([1] * 40, 8) == 40


def test_pipeline_holds_while_stalled():
    data = pack([1, 2, 3], 4)
    tr = pipeline_trace([(True, data, False), (False, 0, False), (False, 0, False),
                         (False, 0, True)], 3, 4, 1)
    # 2 stages: the sum appears after two advances and is held while out_ready is low
    assert [t[1] for t in tr] == [False, False, True, True]
    assert tr[2][2] == 6 and tr[2][0] is False
