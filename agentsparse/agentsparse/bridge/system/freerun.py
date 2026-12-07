"""Free-running tokens and their divergences (``docs/system-check.md``, "Free-running
tokens").

The emulator decodes from the run's prompt state on its own (its own tokens fed back,
its own K/V appends) for as many steps as the run. Tokens are never a pass criterion by
themselves: a lane swap can leave every token unchanged, and two correct sources part at
the first near-tie. The rung passes when the first divergence, if any, is **explained**:

- every step before it and the step itself were checked teacher-forced, and passed (with
  a step before it unchecked the divergence is **not judged**: a gap, never "explained");
- the emulator's top-2 logit margin on the kernel's own state at that step is below the
  declared ``logit_tie``.

After the first differing token the two sources decode different texts, so later
differences say nothing more and are not judged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..errors import BridgeError
from .emulator import Emulator
from .manifest import Manifest
from .teacher import Result


def decode(manifest: Manifest, emu: Emulator, state: dict[str, np.ndarray],
           steps: int) -> tuple[np.ndarray, np.ndarray]:
    """The emulator's own tokens and top-2 margins over ``steps`` steps from ``state``."""
    hps = manifest.histories()
    if not hps:
        raise BridgeError("free-running decode needs a history probe (the K/V appends)")
    hist = {p.name: [np.asarray(state[manifest.history_key(p)][ly])
                     for ly in range(manifest.layers)] for p in hps}
    pos, tok = int(state["position"]), int(state["token"])
    tokens = np.zeros(steps, dtype=np.int64)
    margins = np.zeros(steps, dtype=np.float64)
    for s in range(steps):
        h = emu.run_embed(tok)
        if h is None:
            raise BridgeError("the emulator does not model the embedding: no free-running "
                              "decode")
        for ly in range(manifest.layers):
            fed = (hist[hps[0].name][ly] if len(hps) == 1
                   else {n: hist[n][ly] for n in hist})
            o = emu.run_layer(ly, h, fed, pos + s)
            for p in hps:
                hl = hist[p.name][ly]
                hist[p.name][ly] = np.concatenate(
                    [hl, o.taps[p.quantiser].codes[None].astype(hl.dtype)])
            h = o.value
        logits = np.asarray(emu.run_head(h).value, dtype=np.float64)
        top = int(np.argmax(logits))
        rest = np.delete(logits, top)
        tokens[s], margins[s] = top, float(logits[top] - rest.max()) if rest.size else np.inf
        tok = top
    return tokens, margins


@dataclass
class Divergence:
    step: int
    card: int
    emulator: int
    margin_card_state: float | None
    margin_free: float
    teacher_passed: bool | None
    earlier_failure: int | None
    explained: bool
    why: str
    judged: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def first_step_differing(card: np.ndarray, emu: np.ndarray) -> int | None:
    n = min(len(card), len(emu))
    d = np.flatnonzero(np.asarray(card[:n]).astype(np.int64) != np.asarray(emu[:n]))
    return int(d[0]) if d.size else None


def divergence(card: np.ndarray, emu: np.ndarray, emu_margins: np.ndarray,
               teacher: Result, logit_tie: float) -> Divergence | None:
    """The first divergence of the kernel's tokens from the emulator's, judged (module
    docstring); ``None`` when the tokens agree."""
    d = first_step_differing(card, emu)
    if d is None:
        return None
    blocks_bad = {b.step for b in teacher.blocks if b.verdict == "fail"}
    steps = {s.step: s for s in teacher.steps}
    bad = sorted({s.step for s in teacher.steps if s.input == "differs" or s.token == "fail"}
                 | blocks_bad)
    earlier = next((s for s in bad if s < d), None)
    st = steps.get(d)
    passed = None if st is None else (d not in bad)
    margin = st.margin if st is not None else None
    unchecked = [s for s in range(d) if s not in steps]
    judged = True
    if earlier is not None:
        why = f"the teacher-forced check failed at step {earlier}, before it"
    elif st is None or unchecked:
        judged = False
        why = ("NOT JUDGED: steps before it were not checked" if unchecked
               else "NOT JUDGED: the step was not checked teacher-forced")
    elif not passed:
        why = "the teacher-forced check failed at this step"
    elif st.token == "logit_tie" or (margin is not None and margin < logit_tie):
        why = f"a logit tie on the kernel's own state (margin {margin:.3g} < {logit_tie:g})"
    else:
        why = (f"no logit tie on the kernel's own state (margin {margin:.3g}, logit_tie "
               f"{logit_tie:g})")
    explained = why.startswith("a logit tie")
    return Divergence(d, int(card[d]), int(emu[d]), margin, float(emu_margins[d]), passed,
                      earlier, explained, why, judged)


__all__ = ["Divergence", "decode", "divergence", "first_step_differing"]
