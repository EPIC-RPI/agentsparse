"""Small accounting helpers shared by policies and reports."""

from __future__ import annotations

from typing import Any


class RunningMean:
    """Weighted running mean; ``count`` is the number of updates."""

    def __init__(self) -> None:
        self._total = 0.0
        self._weight = 0.0
        self.count = 0

    def update(self, value: float, weight: float = 1.0) -> None:
        self._total += value * weight
        self._weight += weight
        self.count += 1

    @property
    def mean(self) -> float | None:
        return self._total / self._weight if self._weight > 0 else None


#: How each policy kind weights its targets when averaging stats, unless the policy
#: declares its own (``Policy.weight_stat``): module policies by the wrapped parameter
#: count (the entry's ``parameters``), attention policies by their dense KV bytes.
WEIGHTING = {"module": "parameters", "attention": "kv_bytes_dense"}
#: Stat-name endings that mean "the worst case of one target": ``summarize`` reports their
#: ``max_`` over targets and no ``mean_`` (a mean of per-layer maxima is not a maximum)
#: unless the policy declares the stat a rate (``Policy.rate_stats``).
MAX_SUFFIXES = ("_max", "_absmax")


def weight_name(entry: dict[str, Any]) -> str | None:
    """The name of the weight of one ``collect_stats`` entry: its declared ``weight_stat``,
    else its kind's default (``WEIGHTING``)."""
    return entry.get("weight_stat") or WEIGHTING.get(entry.get("kind", "module"))


def _weight(entry: dict[str, Any]) -> float:
    name = weight_name(entry)
    w = entry.get("parameters") if name == "parameters" else entry.get("stats", {}).get(name)
    return float(w) if isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0 else 0.0


def is_maximum(key: str, maxima: set[str] | tuple[str, ...] = (),
               rates: set[str] | tuple[str, ...] = ()) -> bool:
    """Whether stat ``key`` is a per-target worst case: declared in ``maxima``
    (``Policy.max_stats``) or named ``*_max`` / ``*_absmax``, and not declared a rate."""
    return key not in rates and (key in maxima or key.endswith(MAX_SUFFIXES))


def summarize(per_target: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate ``collect_stats`` output across targets.

    Every numeric stat ``x`` yields ``mean_x`` (a ``mean_`` prefix already on the key is
    not doubled), weighted per target: by the policy's declared ``weight_stat``, else
    module policies by wrapped parameter count and attention policies by dense KV bytes
    (an unweighted mean over unequal layers misleads). ``weighting`` names the weight per
    policy kind; when no target carrying a stat has a weight (a renamed weight stat, stats
    collected before any forward call) that stat's mean is unweighted, and ``weighting``
    says so (``"unweighted (no target carries kv_bytes_dense)"``) and
    ``unweighted_stats`` lists the stats it applies to.
    Stats a policy declares summable (``Policy.summable_stats``, carried in each entry's
    ``summable`` list by ``collect_stats``) also get ``total_x`` sums; nothing else does,
    because a sum of per-layer rates or config echoes means nothing. Worst cases (declared
    ``max_stats``, carried as ``maxima``, and every stat named ``*_max`` / ``*_absmax``)
    get ``max_x`` over targets and no ``mean_x``, unless the policy declares the stat a
    rate (``rate_stats``, carried as ``rates``): then it gets its mean as any other stat.
    """
    weighted: dict[str, tuple[float, float]] = {}
    plain: dict[str, tuple[float, int]] = {}
    kinds: dict[str, set[str]] = {}
    summable: set[str] = set()
    maxima: set[str] = set()
    rates: set[str] = set()
    peak: dict[str, float] = {}
    for entry in per_target.values():
        kinds.setdefault(entry.get("kind", "module"), set()).add(weight_name(entry) or "?")
        summable.update(entry.get("summable", ()))
        maxima.update(entry.get("maxima", ()))
        rates.update(entry.get("rates", ()))
    weighted_kinds: set[str] = set()
    for entry in per_target.values():
        w = _weight(entry)
        if w > 0:
            weighted_kinds.add(entry.get("kind", "module"))
        for key, value in entry.get("stats", {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                t, n = plain.get(key, (0.0, 0))
                plain[key] = (t + value, n + 1)
                peak[key] = max(peak.get(key, value), value)
                tw, nw = weighted.get(key, (0.0, 0.0))
                weighted[key] = (tw + value * w, nw + w)
    weighting = {}
    for kind in sorted(kinds):
        name = ",".join(sorted(kinds[kind]))
        weighting[kind] = (name if kind in weighted_kinds
                           else f"unweighted (no target carries {name})")
    out: dict[str, Any] = {"targets": len(per_target), "weighting": weighting}
    unweighted: list[str] = []
    for key, (total, n) in plain.items():
        if is_maximum(key, maxima, rates):
            out[f"max_{key}"] = peak[key]
        else:
            name = key if key.startswith("mean_") else f"mean_{key}"
            tw, nw = weighted[key]
            out[name] = tw / nw if nw > 0 else total / n
            if nw <= 0:
                unweighted.append(key)
            if key in maxima:  # declared a maximum and a rate: both
                out[f"max_{key}"] = peak[key]
        if key in summable:
            out[f"total_{key}"] = total
    if unweighted:
        out["unweighted_stats"] = sorted(unweighted)
    return out
