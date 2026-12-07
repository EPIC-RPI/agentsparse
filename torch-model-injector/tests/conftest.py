"""The core suite uses the study plugin tree's policies (``sparq``, ``block_topk_attention``,
``scaled_page_attention``) as examples in a few tests, loaded through the plugin mechanism
as a user loads them (``--policy-path``); the core itself imports nothing from the tree
(``tests/test_core_isolation.py``)."""

from __future__ import annotations

from pathlib import Path

from torch_model_injector.policies import load_policy_path

STUDIES = Path(__file__).resolve().parents[1] / "studies" / "tmi_studies"
load_policy_path(STUDIES)
