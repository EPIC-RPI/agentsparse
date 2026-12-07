from code_select import code_select


def test_select() -> None:
    assert [code_select(s, 1, 2, 3) for s in range(4)] == [1, 2, 3, 0]
