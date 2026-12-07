"""The unit bench's write port model (``harness/operator/tb/common.py::WritePort``) against
``op_wr_adapter``'s rule: one B handshake a cycle on AWID 0, so ``wr_pending`` falls by
at most one a cycle and bursts are acknowledged in the order they were written (as a
KV-writer study found: a latency drawn per burst acknowledged two bursts on one
cycle, which the HLS write starter's B cell assumes never happens). No simulator: the
model is driven through stand-in signals."""

from __future__ import annotations

import pytest

pytest.importorskip("cocotb")

from agentsparse.harness.operator.tb.common import P, WritePort  # noqa: E402


class _Sig:
    def __init__(self, v: int = 0) -> None:
        self.value = v


class _Dut:
    def __init__(self) -> None:
        for n in ("wr_valid", "wr_ready", "wr_addr", "wr_beats", "wr_dvalid", "wr_dready",
                  "wr_data", "wr_dlast", "wr_pending"):
            setattr(self, n, _Sig())


class _Env:
    def __init__(self) -> None:
        self.dut, self.cycle = _Dut(), 0

    def _in_reset(self) -> bool:
        return False


class _Rng:
    """random() always 0 (every offer taken), randint the scripted latencies."""

    def __init__(self, lats: list[int]) -> None:
        self.lats = list(lats)

    def random(self) -> float:
        return 0.0

    def randint(self, lo: int, hi: int) -> int:
        return self.lats.pop(0)


def _run(lats: list[int], n_bursts: int) -> list[int]:
    """``n_bursts`` one-beat bursts, one a cycle (request, then its beat the next cycle);
    returns wr_pending as the unit sees it, cycle by cycle."""
    bb = P["BEAT_BYTES"]
    image = {k * bb: bytes(bb) for k in range(n_bursts)}
    wp = WritePort(image, ack=(1, 40))
    wp.rng = _Rng(lats)
    env, d, seen = _Env(), None, []
    d = env.dut
    for c in range(80):
        env.cycle = c
        wp.drive(env)
        seen.append(wp.pending)
        d.wr_valid.value = int(c < n_bursts)
        d.wr_addr.value, d.wr_beats.value = c * bb, 1
        d.wr_dvalid.value = int(1 <= c <= n_bursts)
        d.wr_data.value, d.wr_dlast.value = c, 1
        wp.sample(env)
    wp.check_idle()
    return seen


def test_at_most_one_acknowledgement_a_cycle_and_in_order():
    # burst 0's beat at cycle 1 draws 10 (ack at 11), burst 1's at cycle 2 draws 9 (11):
    # before the fix both were acknowledged at cycle 11, pending 2 -> 0
    seen = _run([10, 9, 1], 3)
    drops = [a - b for a, b in zip(seen, seen[1:], strict=False) if b < a]
    assert drops and max(drops) == 1, seen
    # a later burst drawing a shorter latency does not overtake an earlier one
    seen = _run([20, 1], 2)
    assert seen.index(1, 3) > 2 + 1 and seen[2 + 2] == 2, seen
