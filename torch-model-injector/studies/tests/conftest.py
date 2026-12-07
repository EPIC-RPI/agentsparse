"""The study plugin tree's tests: the tree loaded as a plugin (``--policy-path``), as a
user loads it."""

from __future__ import annotations

from pathlib import Path

from torch_model_injector.policies import load_policy_path

load_policy_path(Path(__file__).resolve().parents[1] / "tmi_studies")
