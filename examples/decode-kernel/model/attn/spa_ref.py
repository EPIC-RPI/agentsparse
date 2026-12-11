"""The fused-frame reference of the injector, imported without a second copy (contract.md,
phase-2 revision, section 1): ``tmi_studies.units.spa_core`` and ``spa_frame`` (the
injector's study plugin tree) are NumPy only and import without torch;
``agentsparse.bridge.injector`` finds the injector checkout (installed, ``$ASP_INJECTOR``,
or beside the framework's checkout).

``PINNED`` still names the files' SHA-256 the study's records were checked against
(``model/test_spa_ref.py`` fails with both digests when the injector changes either file:
re-test, then re-pin in a commit of its own); the import itself no longer depends on it.
"""

from __future__ import annotations

from agentsparse.bridge import injector

injector.ensure(studies=True)

from tmi_studies.units import spa_core as core  # noqa: E402
from tmi_studies.units import spa_frame as frame  # noqa: E402

PINNED = {  # injector next db34274 (spa_frame.py last changed in 0a27821: write_kv_image
    # refuses tokens before the boundary with no pages; spa_core.py in e57406c)
    "spa_core.py": "14867eeceb0524339b64eb19daf4359e8b9217cdeea5f2d8d567bbae0af614dc",
    "spa_frame.py": "2407dd4dc45965e68957ec8839459450898ffa32a39fac431644e5bb9a2c84e1",
}

__all__ = ["PINNED", "core", "frame"]
