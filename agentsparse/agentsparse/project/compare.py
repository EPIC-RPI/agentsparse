"""Predicted against measured: the gap per metric (an estimator-diff
habit carried over from earlier work by the same authors).

``compare(predicted, measured)`` takes two records and reports, for every metric they
share, both values, ``ratio = predicted / measured`` and ``gap = ratio - 1`` (positive:
the prediction is high). ``compare_tiers`` does the same over a whole study, pairing a
projection (or any lower tier) with a measurement at the same design point through
:func:`agentsparse.results.fidelity`.
"""

from __future__ import annotations

from typing import Any

from agentsparse import results

Row = dict[str, Any]


def _gap(pred: Any, meas: Any) -> tuple[float | None, float | None]:
    numeric = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (pred, meas))
    if not numeric or meas == 0:
        return None, None
    ratio = pred / meas
    return ratio, ratio - 1.0


def compare(predicted: Row, measured: Row, metrics: list[str] | None = None) -> list[Row]:
    """One row per metric present in both records (or per name in ``metrics``)."""
    names = metrics or sorted(set(predicted.get("metrics", {})) & set(measured.get("metrics", {})))
    out = []
    for m in names:
        p, q = results.value(predicted, m), results.value(measured, m)
        if p is None or q is None:
            continue
        ratio, gap = _gap(p, q)
        out.append({"metric": m, "predicted": p, "measured": q, "ratio": ratio, "gap": gap,
                    "predicted_id": predicted["id"], "measured_id": measured["id"],
                    "predicted_tier": predicted["tier"], "measured_tier": measured["tier"]})
    return out


def compare_tiers(rows: list[Row], metric: str, measured_tier: str, *,
                  predicted_tier: str = "projection", model: str | None = None) -> list[Row]:
    """Prediction against measurement for ``metric`` at every design point that has both.
    ``model`` keeps only projection records of that projection model (two models at one
    point would otherwise be confused)."""
    if model is not None:
        rows = [r for r in rows if r["tier"] != predicted_tier
                or r.get("tools", {}).get("projection") == model]
    # a projection to a provisional landing spot predicts another place, not the harness:
    # it has no measured counterpart here (only the reference spot does)
    rows = [r for r in rows if r["tier"] != predicted_tier
            or r.get("tools", {}).get("spot_status", "reference") == "reference"]
    out = []
    for pair in results.fidelity(rows, metric, predicted_tier, measured_tier):
        ratio, gap = _gap(pair["low_value"], pair["high_value"])
        out.append({"metric": metric, "unit": pair["unit"], "variant": pair["variant"],
                    "params": pair["params"], "workload": pair["workload"],
                    "predicted": pair["low_value"], "measured": pair["high_value"],
                    "ratio": ratio, "gap": gap, "predicted_id": pair["low_id"],
                    "measured_id": pair["high_id"], "predicted_tier": predicted_tier,
                    "measured_tier": measured_tier})
    return out
