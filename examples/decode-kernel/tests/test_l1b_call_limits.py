"""card/l1b_call.py's tail limit (kernel contract 2.1, pos0, REVISED 2026-11-29): the host
refuses a call whose last frame's n_tail passes the unit's 16-bit field."""
import importlib.util
from pathlib import Path

_P = Path(__file__).resolve().parents[1] / "card" / "l1b_call.py"
_spec = importlib.util.spec_from_file_location("l1b_call", _P)
l1b_call = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(l1b_call)


def test_dense_64k_card_call_is_refused():
    # the card's dense64k call: pos0 65,528, 8 steps, dense (boundary 0): n_tail 65,536 at step 7
    assert l1b_call.tail_limit(65528, 8, 0) is not None


def test_dense_one_step_shorter_passes():
    # the same call at 7 steps ended with status 0 on the card
    assert l1b_call.tail_limit(65528, 7, 0) is None
    assert l1b_call.tail_limit(65534, 1, 0) is None
    assert l1b_call.tail_limit(65535, 1, 0) is not None


def test_sparse_64k_calls_pass():
    # sparse64k (B70, B140): the boundary keeps the tail short; both were exact on the card
    assert l1b_call.tail_limit(65528, 8, 64 * ((65528 - 1) // 64)) is None


def test_limit_is_the_field_width():
    assert l1b_call.N_TAIL_MAX == 65535
    assert l1b_call.tail_limit(70000, 8, 4500) is None        # n_tail 65,508
    assert l1b_call.tail_limit(70000, 8, 4400) is not None    # n_tail 65,608
