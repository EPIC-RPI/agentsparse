"""The injector's study plugin tree: policies, golden models and tools of particular studies,
kept apart from the injector's core (which imports nothing from here) and loaded through the
plugin mechanism::

    tmi eval --policy-path <checkout>/studies/tmi_studies ...   (or TMI_POLICY_PATH)

- ``block_topk`` (``block_topk_attention``) and ``units.block_attention``: block-sparse
  attention, the block-sparse attention study (``docs/BLOCK_ATTENTION.md``);
- ``scaled_page`` (``scaled_page_attention``), ``units.scaled_page``, ``units.spa_core``,
  ``units.spa_frame`` (the fused frame's NumPy golden), ``units.spa_engine`` (the engine in
  the loop), ``frames`` (frame export and operator-frame captures): the precision-scaled
  paged-attention study;
- ``sparq`` (``sparq``), ``hwcost``, ``calibrate``, ``cli_sparq`` (``tmi calibrate``,
  ``tmi hwcost``): the SparQ study.

``units.spa_core``, ``units.spa_frame`` and the NumPy functions of ``units.block_attention``
import without torch (the hardware environment imports them through
``agentsparse.bridge.injector.ensure(studies=True)``). Nothing in this package's
``__init__`` imports torch.
"""
