from absval import magnitude, magnitude_wrapped


def test_magnitude() -> None:
    assert list(magnitude([-3, 0, 5])) == [3, 0, 5]
    assert list(magnitude_wrapped([-3, 0, 5])) == [3, 0, 5]
