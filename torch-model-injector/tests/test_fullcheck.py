"""The full check of a runtime backend: every word of every frame the backend returns is
compared with the in-process golden model, mismatches are counted and logged instead of
stopping the run, and the sampled check draws its positions from a recorded seed."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector import collect_stats, inject, uninject, unit
from torch_model_injector.eval.evaluator import (
    _policy_label,
    function_record,
    record_fields,
    record_variant,
    result_line,
)
from torch_model_injector.fixed_point import (
    attach_fixed_point,
    detach_fixed_point,
    load_shared_spec,
)
from torch_model_injector.opbackend import POOL, BackendError, summarize_links
from torch_model_injector.unit import MISMATCH_LOG, UnitModel

INT8_ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
VM = "torch_model_injector.units.vector_matvec:matvec"
FAKE_CARD = {"backend": "card", "backend_options": {"runtime": "torch_model_injector.loopback"}}
N_OUT = 16  # TwoLayer.down


def shared():
    return load_shared_spec(
        {"format": 1, "quant": {"input": INT8_ROW, "weight": INT8_ROW},
         "arithmetic": {"cell": "exact"}}
    )


class TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(5)
        self.up = nn.Linear(32, 64)
        self.down = nn.Linear(64, N_OUT)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def run(config, x, passes=1, device="cpu", include=("down",)):
    model = TwoLayer().to(device)
    inject(model, UnitModel, config, include=list(include))
    try:
        attach_fixed_point(model, shared())
        with torch.no_grad():
            for _ in range(passes):
                y = model(x.to(device)).cpu()
    finally:
        timing = detach_fixed_point(model)
        per = collect_stats(model)
        uninject(model)
    return y, timing, per


def doc_of(timing, per, config):
    spec = shared()
    doc = {
        "injector": {
            "spec": {"policy": "unit_model", "config": config},
            "injected_targets": list(per), "per_target": per, "summary": {},
            "shared_spec": {"path": None, "content": spec.raw, "fixed_point": True,
                            "numerics": spec.describe(), "targets": list(per),
                            "cell_targets": [], "per_target": timing,
                            "backend": summarize_links(timing)},
        },
        "results": {"wikitext": {"word_perplexity,none": 15.0}},
        "_run_meta": {"model": "m", "tasks": ["wikitext"], "limit": 8, "max_length": 2048},
    }
    doc["record"] = record_fields(doc)
    return doc


@pytest.fixture(autouse=True)
def _no_leaked_sessions():
    yield
    assert POOL.sessions == {}, "a runtime session outlived its run"


def test_full_check_compares_every_word_of_every_frame():
    x = torch.randn(10, 32)
    golden, _, _ = run({"model": VM, "params": {"K": 8}}, x)
    config = {"model": VM, "params": {"K": 8}, "backend": "fake", "frames_per_call": 4,
              "check": "full", "check_rows": 0}
    y, t, per = run(config, x, passes=3)
    assert torch.equal(y, golden)
    b = t["down"]["unit"]["backend"]
    assert b["check"] == "full" and b["frames_sent"] == 30 and b["frames_checked"] == 30
    assert b["words_checked"] == 30 * N_OUT and b["words_mismatched"] == 0
    assert b["mismatches"] == 0 and b["first_mismatches"] == []
    s = summarize_links(t)
    assert s["check"]["mode"] == "full" and s["check"]["every_frame"] is True
    assert s["totals"]["words_checked"] == 30 * N_OUT
    st = per["down"]["stats"]["backend"]
    assert st["check"] == "full" and st["words_checked"] == 30 * N_OUT
    # the backend's integers feed the model; golden extras are not reported as the card's
    assert per["down"]["stats"]["selected_density"] is None


def test_a_single_low_bit_error_in_one_frame_is_found_and_the_run_goes_on(capsys):
    """One output word of one frame off by one LSB (backend call 2 of the session, frame 1,
    output 5), as a marginal timing path would produce. The full check finds it, counts
    it, logs its position and both values, and does not stop the run."""
    x = torch.randn(10, 32)
    fault = {"kind": "wrong_row", "call": 2, "row": 1, "col": 5}
    config = {"model": VM, "backend": "fake", "frames_per_call": 4, "check": "full",
              "check_rows": 0, "backend_options": {"fault": fault}}
    golden, _, _ = run({"model": VM}, x)
    y, t, per = run(config, x, passes=2)  # 3 calls per pass: call 2 is pass 0, rows 8..9
    b = t["down"]["unit"]["backend"]
    assert (b["frames_checked"], b["words_checked"]) == (20, 20 * N_OUT)
    assert (b["mismatches"], b["words_mismatched"]) == (1, 1)
    (e,) = b["first_mismatches"]
    assert e["layer"] == "down" and e["forward_call"] == 0 and e["backend_call"] == 2
    assert (e["frame"], e["row"], e["output"]) == (1, 9, 5)
    assert e["backend"] == e["golden"] + 1 and e["diff"] == 1
    assert "warning: unit_model on down" in capsys.readouterr().err
    assert torch.equal(y, golden)  # the last pass was clean: the run went on after it
    assert per["down"]["stats"]["backend"]["words_mismatched"] == 1


def test_function_record_of_a_full_check_counts_words_and_names_the_mismatch():
    x = torch.randn(6, 32)
    fault = {"kind": "wrong_row", "call": 0, "row": 2, "col": 7}
    config = {"model": VM, **FAKE_CARD, "frames_per_call": 4, "check": "full",
              "backend_options": {**FAKE_CARD["backend_options"], "fault": fault}}
    _, t, per = run(config, x)
    rec = function_record(doc_of(t, per, config))
    m = rec["metrics"]
    assert rec["ok"] is False and m["bit_exact"]["value"] is False
    assert m["frames_checked"]["value"] == m["vectors"]["value"] == 6
    assert m["words_checked"]["value"] == 6 * N_OUT and m["words_mismatched"]["value"] == 1
    assert m["mismatches"]["value"] == 1 and m["check_every_frame"]["value"] is True
    assert m["check_coverage"] == {"value": 1.0, "unit": "fraction"}
    assert "check_seed" not in m  # nothing was sampled
    assert "every frame, 96 output words compared" in rec["note"]
    assert "mismatch at down forward call 0 backend call 0 frame 2 output 7" in rec["note"]
    json.dumps(rec)
    line = result_line({"label": "L", "results": {}}, t)
    assert "6 frames sent, 6 checked, 1 mismatches (check full: 96 words compared, 1 " in line


def test_many_errors_are_all_counted_and_the_first_ones_kept():
    x = torch.randn(8, 32)
    config = {"model": VM, "backend": "fake", "frames_per_call": 1, "check": "full",
              "check_rows": 0,
              "backend_options": {"fault": {"kind": "wrong_row", "call": "every", "col": 3}}}
    _, t, _ = run(config, x, passes=3)
    b = t["down"]["unit"]["backend"]
    assert b["mismatches"] == 24 and b["words_mismatched"] == 24
    assert len(b["first_mismatches"]) == MISMATCH_LOG
    assert [e["row"] for e in b["first_mismatches"][:8]] == list(range(8))
    assert all(e["output"] == 3 and e["diff"] == 1 for e in b["first_mismatches"])


def test_full_check_with_sample_frames_compares_every_sent_frame_without_stopping():
    x = torch.randn(10, 32)
    config = {"model": VM, "backend": "fake", "sample_frames": 3, "check": "full",
              "backend_options": {"fault": {"kind": "wrong_row", "call": "every"}}}
    _, t, _ = run(config, x, passes=2)
    b = t["down"]["unit"]["backend"]
    assert b["frames_sent"] == b["frames_checked"] == 6 and b["mismatches"] == 2


def test_the_sampled_check_misses_what_the_full_check_finds():
    """check_rows 1 of 8 frames per call: with some seeds the sample misses the planted
    error (and the run passes), the full check never does."""
    x = torch.randn(8, 32)
    fault = {"kind": "wrong_row", "call": 0, "row": 6, "col": 0}
    base = {"model": VM, "backend": "fake", "check_rows": 1,
            "backend_options": {"fault": fault}}
    missed = caught = 0
    for seed in range(40):
        try:
            _, t, _ = run({**base, "check_seed": seed}, x)
        except BackendError:
            caught += 1
            continue
        b = t["down"]["unit"]["backend"]
        assert b["frames_checked"] == 1 and b["mismatches"] == 0 and b["check_seed"] == seed
        missed += 1
    assert missed and caught  # the sample depends on the seed
    _, t, _ = run({**base, "check": "full"}, x)
    assert t["down"]["unit"]["backend"]["mismatches"] == 1


def _sampled_inputs(monkeypatch, config, x):
    """The input frames the sampled check recomputed with NumPy, call by call."""
    seen = []
    orig = unit.UnitRunner._numpy

    def spy(self, xs, w):
        seen.append(np.asarray(xs).copy())
        return orig(self, xs, w)

    monkeypatch.setattr(unit.UnitRunner, "_numpy", spy)
    _, t, _ = run(config, x, passes=2)
    monkeypatch.setattr(unit.UnitRunner, "_numpy", orig)
    return seen, t


def test_sampled_positions_come_from_a_recorded_seed(monkeypatch):
    x = torch.randn(64, 32)
    config = {"model": VM, "backend": "fake", "check_rows": 2}
    a, ta = _sampled_inputs(monkeypatch, {**config, "check_seed": 7}, x)
    b, _ = _sampled_inputs(monkeypatch, {**config, "check_seed": 7}, x)
    c, _ = _sampled_inputs(monkeypatch, {**config, "check_seed": 8}, x)
    assert all(np.array_equal(p, q) for p, q in zip(a, b, strict=True))  # a given seed repeats
    assert not all(np.array_equal(p, q) for p, q in zip(a, c, strict=True))
    s = summarize_links(ta)["check"]
    assert s == {"mode": "sample", "every_frame": False, "seed": 7, "seed_given": True,
                 "first_mismatches": []}
    # without a seed, each process (a tmi run) draws one and records it
    monkeypatch.setattr(unit, "_PROCESS_SEED", None)
    d, td = _sampled_inputs(monkeypatch, config, x)
    seed = unit.process_seed()
    bd = td["down"]["unit"]["backend"]
    assert bd["check_seed"] == seed and bd["check_seed_given"] is False
    monkeypatch.setattr(unit, "_PROCESS_SEED", None)
    e, te = _sampled_inputs(monkeypatch, config, x)
    assert te["down"]["unit"]["backend"]["check_seed"] != seed  # 1 in 2**32 to collide
    assert not all(np.array_equal(p, q) for p, q in zip(d, e, strict=True))
    rec = function_record(doc_of(*run({**FAKE_CARD, "model": VM, "check_seed": 3}, x)[1:],
                                 {"model": VM, **FAKE_CARD}))
    m = rec["metrics"]
    assert m["check_seed"] == {"value": 3, "unit": "1"} and m["check_every_frame"]["value"] is False
    assert m["check_coverage"]["value"] == 2 / 64
    assert "positions from seed 3 (given); bit_exact is about those frames only" in rec["note"]


def test_check_options_are_validated_and_stay_out_of_labels_and_variants():
    p = UnitModel(model=VM, params={"K": 8}, backend="card", check="full", check_seed=4)
    assert p.config["check"] == "full" and p.config["check_seed"] == 4
    assert UnitModel(model=VM, backend="fake").config.get("check") is None  # default sample
    from torch_model_injector.eval.evaluator import _label_config

    assert _policy_label([(p.name, _label_config(p.config))]) == (
        "unit_model-vector_matvec.matvec-K8-oncard")
    doc = {"injector": {"spec": {"policy": "unit_model", "config": p.config}}}
    assert record_variant(doc) == "unit_model-vector_matvec.matvec-K8"
    for bad in (
        {"check": "full"},  # golden in process: no backend frames to compare
        {"backend": "fake", "check": "all"},
        {"backend": "fake", "check_seed": -1},
        {"backend": "fake", "check_seed": True},
    ):
        with pytest.raises(ValueError):
            UnitModel(model=VM, **bad)
    assert UnitModel(model=VM, check_seed=1).config == {"model": VM, "check_seed": 1}


@pytest.mark.gpu
@CUDA
def test_full_check_on_the_gpu_finds_a_planted_error():
    x = torch.randn(40, 32)
    fault = {"kind": "wrong_row", "call": 1, "row": 3, "col": 2}
    config = {"model": VM, "params": {"K": 16}, "backend": "fake", "frames_per_call": 16,
              "check": "full", "check_rows": 2,
              "backend_options": {"compute": "torch", "device": "cuda", "fault": fault}}
    _, t, _ = run(config, x, device="cuda")
    b = t["down"]["unit"]["backend"]
    assert b["words_checked"] == 40 * N_OUT and b["words_mismatched"] == 1
    (e,) = b["first_mismatches"]
    assert (e["backend_call"], e["frame"], e["row"], e["output"]) == (1, 3, 19, 2)


# ------------------------------------------------ regression tests from an outside review
def test_a_sampled_run_says_how_many_rows_the_golden_model_gave():
    """With ``sample_frames`` 2 of 64 rows per call go to the backend; the
    function record counts the model's rows, says the other 62 came from the in-process
    golden model (coverage 2/64, not every frame), and its variant is not the full run's."""
    x = torch.randn(64, 32)
    sampled = {"model": VM, **FAKE_CARD, "sample_frames": 2}
    rec = function_record(doc_of(*run(sampled, x)[1:], sampled))
    m = rec["metrics"]
    assert (m["vectors"]["value"], m["rows_total"]["value"], m["rows_from_golden"]["value"]) \
        == (2, 64, 62)
    assert m["backend_coverage"]["value"] == m["check_coverage"]["value"] == 2 / 64
    assert m["check_every_frame"]["value"] is False
    assert "62 of 64 rows from the in-process golden model" in rec["note"]
    assert "the model metric is that of the integers the backend returned" not in rec["note"]
    full = {"model": VM, **FAKE_CARD}
    rec_full = function_record(doc_of(*run(full, x)[1:], full))
    assert rec_full["metrics"]["rows_from_golden"]["value"] == 0
    assert rec_full["metrics"]["check_coverage"]["value"] == 2 / 64  # check_rows 2 of 64
    assert "the integers the backend returned" in rec_full["note"]
    assert rec["variant"] != rec_full["variant"]
    assert rec["variant"] == rec_full["variant"] + "+backend-sample2"


def _rows_off(y, ref):
    return sorted({int(r) for r in torch.nonzero(y != ref)[:, 0]})


def test_the_model_continues_with_the_backends_integers_under_the_full_check():
    """``check="full"`` compares every frame and never stops the run;
    the model goes on with the backend's integers, so a word the backend got wrong (frame 2
    of call 0, output 7) shows in that row of the output and nowhere else."""
    x = torch.randn(6, 32)
    golden, _, _ = run({"model": VM}, x)
    fault = {"kind": "wrong_row", "call": 0, "row": 2, "col": 7}
    y, _, _ = run({"model": VM, "backend": "fake", "check": "full", "check_rows": 0,
                   "backend_options": {"fault": fault}}, x)
    assert _rows_off(y, golden) == [2]


def test_the_sampled_rows_carry_the_backends_integers():
    """With ``sample_frames`` the sent rows are the backend's integers
    (the others the golden model's): a wrong word in the first sent frame shows in exactly
    one row of the output."""
    x = torch.randn(10, 32)
    golden, _, _ = run({"model": VM}, x)
    y, t, _ = run({"model": VM, "backend": "fake", "sample_frames": 3, "check": "full",
                   "backend_options": {"fault": {"kind": "wrong_row", "call": 0}}}, x)
    assert t["down"]["unit"]["backend"]["mismatches"] == 1
    assert len(_rows_off(y, golden)) == 1


def test_a_simulation_that_samples_its_own_frames_says_so():
    """``backend_options.sample_frames`` makes a sim/fastsim runtime
    simulate that many frames per call and write its golden model's bytes for the rest;
    only the simulated frames count as computed by the unit (vectors, coverage, every
    frame), the note says so and the variant is not the full run's."""
    x = torch.randn(16, 32)
    sim = {"model": VM, "backend": "sim", "check": "full",
           "backend_options": {"runtime": "torch_model_injector.loopback", "sample_frames": 3}}
    _, t, per = run(sim, x)
    b = t["down"]["unit"]["backend"]
    assert (b["frames_sent"], b["frames_simulated"], b["frames_checked"]) == (16, 3, 3)
    rec = function_record(doc_of(t, per, sim))
    m = rec["metrics"]
    assert (m["vectors"]["value"], m["frames_runtime_golden"]["value"],
            m["rows_from_golden"]["value"]) == (3, 13, 13)
    assert m["check_every_frame"]["value"] is False
    assert m["check_coverage"]["value"] == m["backend_coverage"]["value"] == 3 / 16
    assert "the sim runtime simulated 3 of the 16 frames sent" in rec["note"]
    assert rec["variant"].endswith("+backend-sample3")
    full = {**sim, "backend_options": {"runtime": "torch_model_injector.loopback"}}
    _, t2, per2 = run(full, x)
    rec2 = function_record(doc_of(t2, per2, full))
    assert rec2["metrics"]["check_every_frame"]["value"] is True
    assert rec2["metrics"]["vectors"]["value"] == 16 and "frames_runtime_golden" not in \
        rec2["metrics"]
    assert rec2["variant"] + "+backend-sample3" == rec["variant"]


def test_a_simulation_that_names_no_simulated_frames_is_refused(monkeypatch):
    """A sim/fastsim runtime that does not say which frames it simulated is not trusted
    (as on the engine path)."""
    from torch_model_injector import loopback

    orig = loopback.LoopbackSession.counters

    def no_sim(self):
        c = orig(self)
        c.pop("frames_simulated", None)
        return c

    monkeypatch.setattr(loopback.LoopbackSession, "counters", no_sim)
    with pytest.raises(BackendError, match="did not say which frames it simulated"):
        run({"model": VM, "backend": "fastsim",
             "backend_options": {"runtime": "torch_model_injector.loopback"}},
            torch.randn(4, 32))


def test_a_sampled_run_without_fixed_point_has_its_own_variant_too():
    """The ``+backend-sample<N>`` suffix also on a variant without
    fixed-point operands (record_variant's early return)."""
    base = {"model": VM, "backend": "card"}
    plain = record_variant({"injector": {"spec": {"policy": "unit_model", "config": base}}})
    sampled = record_variant({"injector": {"spec": {"policy": "unit_model",
                                                    "config": {**base, "sample_frames": 2}}}})
    assert "fxp" not in plain and sampled == plain + "+backend-sample2"
