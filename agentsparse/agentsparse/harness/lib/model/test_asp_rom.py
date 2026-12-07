from agentsparse.harness.lib.model.asp_rom import init_literal, rom_read


def test_literal_layout():
    assert init_literal([1, 2, 3], 2, 4) == "16'h0321"
    assert rom_read([5, 6, 7, 8], [3, 0, 1], 4) == [None, 8, 5]
