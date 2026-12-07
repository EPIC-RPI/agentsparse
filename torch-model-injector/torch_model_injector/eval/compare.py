"""Compare result documents: task metrics with deltas against a baseline, plus policy stats.

Stat columns are discovered from the documents: the ``headline`` stats each policy
declares (``Policy.headline_stats``, carried in ``per_target``), else — for documents
written before policies declared any — a known list of display names, else every
numeric summary stat that is not a config echo (``mean_<config field>``) or the call
count. ``columns=`` picks columns explicitly (summary keys; without a prefix the ``mean_``,
then ``max_``, then ``total_`` key),
``columns="all"`` shows every numeric summary stat.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..metrics import is_maximum
from ..sharedspec import LEGACY_LAW

# Display names for stats documents carried before policies declared headline stats.
STAT_COLUMNS = [
    ("mean_transfer_ratio", "transfer"),
    ("mean_transfer_ratio_sparse_rows", "transfer (sparse rows)"),
    ("mean_alpha", "alpha"),
    ("mean_achieved_weight_sparsity", "weight sparsity"),
    ("mean_achieved_activation_density", "act. density"),
    ("mean_attended_positions", "attended pos"),
    ("mean_attended_positions_sparse_rows", "attended pos (sparse rows)"),
    ("mean_kv_length", "kv len"),
    ("mean_channel_mass", "chan mass"),
    ("mean_topr_hit", "top-r hit"),
    ("mean_channel_overlap", "chan overlap"),
    ("mean_position_overlap", "pos overlap"),
    ("mean_hw_bytes_per_position", "hw B/pos"),
    ("mean_hw_requests_per_row", "hw req/row"),
    ("mean_columns_read", "columns read"),
    ("total_weight_bytes_read", "weight bytes read"),
]
LOWER_IS_BETTER = ("perplexity", "bits_per_byte", "loss")
_SKIP = {"targets", "weighting", "mean_calls"}


def stat_label(key: str) -> str:
    return dict(STAT_COLUMNS).get(key) or key.removeprefix("mean_")


def _summary(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("injector", {}).get("summary", {}) or {}


def _numeric(summary: dict[str, Any]) -> list[str]:
    return [
        k
        for k, v in summary.items()
        if k not in ("targets", "weighting")
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
    ]


def discover_columns(docs: list[dict[str, Any]]) -> list[str]:
    """Default stat columns for ``docs`` (see the module docstring), in a stable order."""
    cols: list[str] = []

    def add(key: str) -> None:
        if key not in cols and any(_summary(d).get(key) is not None for d in docs):
            cols.append(key)

    known = [k for k, _ in STAT_COLUMNS]
    for d in docs:
        per_target = d.get("injector", {}).get("per_target", {}) or {}
        declared = [e for e in per_target.values() if isinstance(e, dict) and "headline" in e]
        if declared:
            for e in declared:
                summable = set(e.get("summable", ()))
                maxima, rates = set(e.get("maxima", ())), set(e.get("rates", ()))
                for h in e["headline"]:
                    if h in summable:
                        add(f"total_{h}")
                    elif is_maximum(h, maxima, rates) and f"max_{h}" in _summary(d):
                        add(f"max_{h}")
                    else:  # documents written before maxima lost their mean
                        add(f"mean_{h}")
            continue
        summary = _summary(d)
        hits = [k for k in known if summary.get(k) is not None]
        if hits:
            for k in hits:
                add(k)
            continue
        echoes = {
            f"mean_{f}"
            for e in per_target.values()
            if isinstance(e, dict)
            for f in (e.get("config") or {})
        }
        for k in _numeric(summary):
            if k not in _SKIP and k not in echoes:
                add(k)
    return cols


def resolve_columns(docs: list[dict[str, Any]], columns: list[str] | str | None) -> list[str]:
    if columns is None:
        return discover_columns(docs)
    available = sorted({k for d in docs for k in _numeric(_summary(d))})
    if columns == "all":
        return available
    out = []
    for c in columns:
        key = next((k for k in (c, f"mean_{c}", f"max_{c}", f"total_{c}") if k in available),
                   None)
        if key is None:
            raise KeyError(f"no stat column {c!r} in these documents; available: {available}")
        out.append(key)
    return out


def load_docs(paths: list[str | Path]) -> list[dict[str, Any]]:
    docs = []
    for p in paths:
        doc = json.loads(Path(p).read_text())
        doc.setdefault("label", Path(p).stem)
        doc["_path"] = str(p)
        docs.append(doc)
    return docs


def metrics_of(doc: dict[str, Any]) -> dict[str, float]:
    """Flatten ``results`` to ``task/metric`` → value, dropping stderr and non-numeric."""
    out = {}
    for task, res in doc.get("results", {}).items():
        for key, value in res.items():
            if "stderr" in key or key in ("alias", "name", "sample_len"):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[f"{task}/{key.replace(',none', '')}"] = float(value)
    return out


def spec_short(doc: dict[str, Any]) -> str:
    spec = doc.get("injector", {}).get("spec")
    if not spec:
        return "baseline"
    clauses = spec if isinstance(spec, list) else [spec]
    parts = []
    for c in clauses:
        cfg = ", ".join(f"{k}={v}" for k, v in (c.get("config") or {}).items())
        parts.append(f"{c['policy']}({cfg})" if cfg else c["policy"])
    shared = doc.get("injector", {}).get("shared_spec") or {}
    if shared.get("fixed_point"):
        # any law but div is named, as in the record's variant; a document without a
        # recorded law ran div (evaluator.document_law)
        law = shared.get("law") or LEGACY_LAW
        tail = "" if law == LEGACY_LAW else f", law {law}"
        parts[-1] += f" [fixed point: {Path(shared.get('path') or 'spec').name}{tail}]"
    return " + ".join(parts)


def default_baseline(docs: list[dict[str, Any]]) -> tuple[int, str]:
    """Index of the baseline when none is named, and why it was taken: the document
    labelled ``baseline`` (``tmi eval --baseline`` writes that label), else the only
    document run without any policy or shared spec, else the first document given."""
    labelled = [i for i, d in enumerate(docs) if d.get("label") == "baseline"]
    if len(labelled) == 1:
        return labelled[0], "labelled 'baseline'"
    plain = [i for i, d in enumerate(docs)
             if not (d.get("injector") or {}).get("spec")
             and not (d.get("injector") or {}).get("shared_spec")]
    if len(plain) == 1:
        return plain[0], "the only document run without a policy"
    why = "first document given"
    if len(labelled) > 1 or len(plain) > 1:
        why += " (several candidates: name one with --baseline)"
    else:
        why += " (no document is labelled 'baseline' or ran without a policy)"
    return 0, why


#: Run settings that make two documents' metrics incomparable when they differ:
#: ``_run_meta`` key, the words used in the warning, and the value of a document that
#: does not record the key.
REGIME_KEYS = (
    ("softmax_dtype", "scoring precision", "not recorded (scored in the model dtype)"),
    ("max_length", "context length", "not recorded"),
    ("limit", "document limit", "not recorded"),
    ("dtype", "model dtype", "not recorded"),
)


def regime_warnings(docs: list[dict[str, Any]]) -> list[str]:
    """One warning per run setting of ``REGIME_KEYS`` that differs between the documents
    (only documents that carry ``_run_meta`` are considered). A difference means the
    deltas mix the policy's effect with the setting's: rerun the baseline the same way."""
    metas = [(d.get("label"), d["_run_meta"]) for d in docs if isinstance(d.get("_run_meta"), dict)]
    out = []
    for key, words, missing in REGIME_KEYS:
        values: dict[str, list[str]] = {}
        for label, meta in metas:
            v = meta.get(key)
            values.setdefault(missing if v is None else str(v), []).append(str(label))
        if len(values) > 1:
            parts = "; ".join(f"{v}: {', '.join(labels)}" for v, labels in values.items())
            out.append(f"rows differ in {words} (_run_meta.{key}): {parts}")
    return out


def compare(
    docs: list[dict[str, Any]],
    baseline_index: int | None = None,
    columns: list[str] | str | None = None,
) -> dict[str, Any]:
    """Structured comparison; ``rows`` carry metrics, deltas vs baseline and stats.
    Without ``baseline_index`` the baseline is ``default_baseline(docs)``; the result names
    it (``baseline``, ``baseline_path``, ``baseline_reason``) and carries ``warnings`` for
    mixed models and run settings."""
    if baseline_index is None:
        baseline_index, reason = default_baseline(docs)
    else:
        reason = "named"
    base = docs[baseline_index]
    base_metrics = metrics_of(base)
    metric_names = sorted({m for d in docs for m in metrics_of(d)})
    stat_keys = resolve_columns(docs, columns)
    rows = []
    for d in docs:
        m = metrics_of(d)
        summary = d.get("injector", {}).get("summary", {})
        meta = d.get("_run_meta", {})
        rows.append(
            {
                "label": d.get("label"),
                "spec": spec_short(d),
                "metrics": {name: m.get(name) for name in metric_names},
                "delta": {
                    name: (m[name] - base_metrics[name])
                    if name in m and name in base_metrics
                    else None
                    for name in metric_names
                },
                "stats": {k: summary.get(k) for k in stat_keys},
                "max_length": meta.get("max_length"),
                "attn": meta.get("attn_implementation"),
                "model": meta.get("model"),
            }
        )
    warnings = []
    models = {r["model"] for r in rows if r["model"]}
    if len(models) > 1:
        warnings.append(f"rows come from different models: {sorted(models)}")
    warnings += regime_warnings(docs)
    return {
        "baseline": base.get("label"),
        "baseline_path": base.get("_path"),
        "baseline_reason": reason,
        "metrics": metric_names,
        "stat_keys": stat_keys,
        "rows": rows,
        "warnings": warnings,
    }


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}" if abs(v) < 1e4 else f"{v:.3g}"
    return str(v)


def markdown(cmp: dict[str, Any]) -> str:
    heads = ["run", "spec"]
    for m in cmp["metrics"]:
        heads += [m, "Δ"]
    heads += [stat_label(k) for k in cmp["stat_keys"]] + ["max_len", "attn"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in cmp["rows"]:
        cells = [str(r["label"]), r["spec"]]
        for m in cmp["metrics"]:
            cells.append(_fmt(r["metrics"].get(m)))
            d = r["delta"].get(m)
            cells.append("-" if d is None or r["label"] == cmp["baseline"] else f"{d:+.3f}")
        cells += [_fmt(r["stats"].get(k)) for k in cmp["stat_keys"]]
        cells += [_fmt(r["max_length"]), str(r["attn"] or "-")]
        lines.append("| " + " | ".join(cells) + " |")
    for w in cmp.get("warnings", ()):
        lines.append(f"\n**Warning:** {w}")
    return "\n".join(lines)
