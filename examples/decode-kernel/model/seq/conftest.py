"""Test setup: the vendored kernel files (kernel/model, pinned in study.toml [[depends]])
and this study's model directory are importable by name, as the kernel's own files import
each other."""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for p in (_HERE, _HERE.parent, _HERE.parent / "kernel" / "model"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
