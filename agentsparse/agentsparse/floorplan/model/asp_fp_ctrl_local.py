"""Golden model of ``rtl/asp_fp_ctrl_local.sv``."""

from __future__ import annotations

from collections.abc import Sequence

IDLE, START, RUN, DONE, WAIT_FALL = range(5)


def ctrl_local(rst_n: Sequence[int], fsm_start: Sequence[int], task_accept: Sequence[int],
               task_done: Sequence[int]) -> list[tuple[int, int] | None]:
    """``(task_start, done_pulse)`` per cycle for the per-cycle inputs, sampled before
    the cycle's clock edge (None until the first cycle with ``rst_n`` low has passed:
    the state is not known before a reset).

    IDLE waits for ``fsm_start``; START requests until the task accepts (``task_accept``,
    its ap_ready), and a done in the same cycle ends the job at once; RUN waits for
    ``task_done``; DONE is the cycle ``done_pulse`` is high (the done was seen one cycle
    earlier); WAIT_FALL waits for ``fsm_start`` to drop before a new job can begin."""
    out: list[tuple[int, int] | None] = []
    state, done_q, known = IDLE, 0, False
    for rst, go, acc, dn in zip(rst_n, fsm_start, task_accept, task_done, strict=True):
        out.append((int(state == START), done_q) if known else None)
        finish = 0
        nxt = state
        if state == IDLE and go:
            nxt = START
        elif state == START and acc:
            nxt, finish = (DONE, 1) if dn else (RUN, 0)
        elif state == RUN and dn:
            nxt, finish = DONE, 1
        elif state == DONE:
            nxt = WAIT_FALL
        elif state == WAIT_FALL and not go:
            nxt = IDLE
        if not rst:
            state, done_q, known = IDLE, 0, True
        else:
            state, done_q = nxt, finish
    return out
