"""``asp next``: read a study's state and say what to do next, with the command for it.

Deterministic and local: it reads ``study.toml``, the study documents, git, lint and the
records, and never calls a model, a vendor tool or the network. It follows the phases of
a study (brief, contract, harness, golden model, modules, cost, card, dossier) and the
human gates of ``docs/contracts/brief.md``.

```python
from agentsparse import guide
state = guide.read(study_dir)          # State: what exists, what is missing
steps = guide.steps(state)             # [Step], the first is the next one
print(guide.render(state, steps))
```

A step is advice, not a verdict: the study's ``AGENTS.md`` and the contracts decide what
counts as done, and ``asp regress`` decides what counts as working.
"""

from __future__ import annotations

from .advice import Step, render, steps
from .state import State, read

__all__ = ["State", "Step", "read", "render", "steps"]
