"""Curated lm-eval tasks, with their regime knobs and which policy kinds they suit.

This is the ``tmi tasks`` table: what each task measures, which policy kinds it
is a meaningful test for (``module``: a Linear's weights or activations, e.g. MLP
activation sparsity; ``attention``: KV-cache reads), how to state its regime, and
what it needs beyond the ``eval`` extra. It is a starting point, not a fence —
any lm-eval task name works with ``tmi eval``.

Regime in one line: a module policy acts per token, so sequence length barely
matters — score ``wikitext`` at the model's native context (TinyLlama 2048) with a
few documents. An attention policy's effect grows with context, so the length is
the experiment — state it, and use the long-context tasks.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

CATALOG: list[dict[str, Any]] = [
    {
        "task": "wikitext",
        "kind": "perplexity (rolling loglikelihood)",
        "metric": "word_perplexity (lower is better)",
        "regime": "--max-length N sets the window; each document ≤ N tokens is one window",
        "suggested": "--max-length <native context> --limit 8 --batch-size 1 (module); "
        "--max-length 8192 --limit 16 --batch-size 1 (attention)",
        "requires": [],
        "policies": ["module", "attention"],
        "notes": "The default first check for any policy. Module policies: every scored token "
        "passes through the target, so a few documents at the native context suffice. "
        "Attention policies: every token attends over its own prefix; use prefill=sparse.",
    },
    {
        "task": "ruler_qa_squad",
        "kind": "QA generation (SQuAD + distractor passages), F1",
        "metric": "<length> (F1 at that input length)",
        "regime": "--max-length N and --metadata '{\"max_seq_lengths\":[N]}' size inputs to N",
        "suggested": "--max-length 4096 --metadata '{\"max_seq_lengths\":[4096]}' --limit 100",
        "requires": ["wonderwords", "nltk"],
        "policies": ["attention"],
        "notes": "Paper-style: prefill=dense policies so only decode reads sparsely.",
    },
    {
        "task": "ruler_qa_hotpot",
        "kind": "multi-hop QA generation with distractors, F1",
        "metric": "<length>",
        "regime": "as ruler_qa_squad",
        "suggested": "--max-length 4096 --metadata '{\"max_seq_lengths\":[4096]}' --limit 100",
        "requires": ["wonderwords", "nltk"],
        "policies": ["attention"],
        "notes": "",
    },
    {
        "task": "longbench_qasper",
        "kind": "document QA generation (LongBench), F1",
        "metric": "qa_f1_score",
        "regime": "--max-length N truncates prompts from the left to N - max_gen_toks",
        "suggested": "--max-length 8192 --limit 50",
        "requires": [],
        "policies": ["attention"],
        "notes": "Instruction-tuned models do markedly better; base models often answer poorly.",
    },
    {
        "task": "longbench_triviaqa",
        "kind": "few-shot QA generation with long context (LongBench), F1",
        "metric": "qa_f1_score",
        "regime": "as longbench_qasper",
        "suggested": "--max-length 8192 --limit 50",
        "requires": [],
        "policies": ["attention"],
        "notes": "",
    },
    {
        "task": "lambada_openai",
        "kind": "short-context loglikelihood (sanity only)",
        "metric": "acc, perplexity",
        "regime": "contexts are < 256 tokens: not KV-bound",
        "suggested": "--limit 30 (module policies: --limit 500 for a usable accuracy)",
        "requires": [],
        "policies": ["module"],
        "notes": "A short-context accuracy check for module policies (next-word accuracy next "
        "to wikitext perplexity); a smoke test only for attention policies.",
    },
]


def missing_requirements(entry: dict[str, Any]) -> list[str]:
    return [pkg for pkg in entry["requires"] if importlib.util.find_spec(pkg) is None]


def task_manager(metadata: dict[str, Any] | None = None,
                 include_path: list[str] | None = None):
    """lm-eval's ``TaskManager``, with ``include_path`` (directories of out-of-tree task
    YAML files, searched beside lm-eval's own) only when one is given."""
    from lm_eval.tasks import TaskManager

    if include_path:
        missing = [p for p in include_path if not Path(p).is_dir()]
        if missing:
            raise RuntimeError(f"--include-path: not a directory: {', '.join(missing)}")
        return TaskManager(include_path=[str(p) for p in include_path],
                           metadata=metadata or {})
    return TaskManager(metadata=metadata or {})


def check_tasks(names: list[str], metadata: dict[str, Any] | None = None,
                include_path: list[str] | None = None) -> dict[str, Any]:
    """Resolve task names through lm-eval *before* any model is loaded.

    Raises ``RuntimeError`` with the fix spelled out when a task is unknown or
    its dependencies are missing; returns ``{task: version}`` otherwise.
    ``include_path``: out-of-tree task directories (``task_manager``).
    """
    by_name = {e["task"]: e for e in CATALOG}
    for name in names:
        entry = by_name.get(name)
        if entry:
            miss = missing_requirements(entry)
            if miss:
                raise RuntimeError(
                    f"task {name!r} needs {miss}: pip install {' '.join(miss)} "
                    "(included in the 'eval' extra)"
                )
    try:
        from lm_eval.tasks import get_task_dict
    except ImportError:
        raise RuntimeError(
            "lm-eval is not installed: pip install 'torch-model-injector[eval]'"
        ) from None
    tm = task_manager(metadata, include_path)
    unknown = [n for n in names if n not in tm.all_tasks]
    if unknown:
        raise RuntimeError(
            f"unknown lm-eval task(s) {unknown}; see `tmi tasks` or lm_eval --tasks list"
        )
    try:
        task_dict = get_task_dict(names, tm)
    except ImportError as e:
        raise RuntimeError(f"task import failed — a dependency is missing: {e}") from None
    versions = {}
    for k, t in task_dict.items():
        versions[k] = getattr(t, "VERSION", None) if not isinstance(t, dict) else None
    return versions
