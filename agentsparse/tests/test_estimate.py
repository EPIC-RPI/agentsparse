import pytest

from agentsparse.estimate import cost_model, estimate, list_models


def test_memory_bound_linear_scales_with_density():
    dense = estimate(
        "memory_bound_linear", out_features=1024, in_features=1024, bytes_per_weight=1
    )
    quarter = estimate(
        "memory_bound_linear",
        out_features=1024,
        in_features=1024,
        bytes_per_weight=1,
        density=0.25,
    )
    assert dense["estimated"] is True
    assert quarter["speedup_vs_dense"] == pytest.approx(4.0)
    assert quarter["bytes_fetched"] == pytest.approx(dense["bytes_fetched"] * 0.25)


def test_floor_caps_speedup():
    capped = estimate(
        "memory_bound_linear",
        out_features=1024,
        in_features=1024,
        bytes_per_weight=1,
        density=0.01,
        bandwidth_gbps=10.0,
        floor_us=50.0,
    )
    # dense: 1 MiB / 10 GB/s ~= 105 us; sparse would be ~1 us but the floor holds at 50.
    assert capped["latency_us"] == pytest.approx(50.0)
    assert capped["speedup_vs_dense"] < 4.0


def test_registry_and_errors():
    assert "memory_bound_linear" in list_models()
    with pytest.raises(KeyError):
        estimate("nope")
    with pytest.raises(ValueError):
        estimate(
            "memory_bound_linear", out_features=1, in_features=1, bytes_per_weight=1, density=0
        )

    @cost_model("test_dummy")
    def dummy(x: int):  # pragma: no cover - trivial
        return {"y": x + 1}

    assert estimate("test_dummy", x=1)["y"] == 2
