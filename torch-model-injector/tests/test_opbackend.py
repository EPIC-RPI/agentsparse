"""Backends of the unit-in-the-loop operator: the loopback fake runtime, the session
discipline, batching, checks, injected faults, records, and the general operand API."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector import collect_stats, inject, loopback, uninject
from torch_model_injector.eval.evaluator import (
    _policy_label,
    backend_artifact_path,
    function_record,
    record_fields,
)
from torch_model_injector.fixed_point import (
    attach_fixed_point,
    detach_fixed_point,
    load_shared_spec,
)
from torch_model_injector.opbackend import (
    POOL,
    BackendError,
    Operator,
    runtime_name,
    summarize_links,
    to_card,
)
from torch_model_injector.unit import UnitModel
from torch_model_injector.units import vector_matvec as vm

INT8_ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
VM = "torch_model_injector.units.vector_matvec:matvec"
FAKE_CARD = {"backend": "card", "backend_options": {"runtime": "torch_model_injector.loopback"}}


def shared(params=None):
    return load_shared_spec(
        {"format": 1, "params": params or {}, "quant": {"input": INT8_ROW, "weight": INT8_ROW},
         "arithmetic": {"cell": "exact"}}
    )


class TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(5)
        self.up = nn.Linear(32, 64)
        self.down = nn.Linear(64, 16)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def run(config, x, spec=None, include=("down",), passes=1, device="cpu", probe=None):
    """Forward ``x`` ``passes`` times with ``unit_model`` on ``include``; returns the last
    output, the per-target describe() blocks and the policy stats."""
    model = TwoLayer().to(device)
    inject(model, UnitModel, config, include=list(include))
    try:
        attach_fixed_point(model, spec or shared())
        with torch.no_grad():
            for _ in range(passes):
                y = model(x.to(device)).cpu()
        if probe is not None:
            probe(model)
    finally:
        timing = detach_fixed_point(model)
        per = collect_stats(model)
        uninject(model)
    return y, timing, per


@pytest.fixture(autouse=True)
def _no_leaked_sessions():
    yield
    assert POOL.sessions == {}, "a runtime session outlived its run"


# ------------------------------------------------------------------ unit_model backends
def test_fake_backend_equals_the_golden_path_with_batching_and_resident_weights():
    x = torch.randn(6, 32)
    golden, gt, _ = run({"model": VM, "params": {"K": 8}}, x)
    sessions = []
    y, t, per = run(
        {"model": VM, "params": {"K": 8}, "backend": "fake", "frames_per_call": 4},
        x,
        passes=3,
        probe=lambda m: sessions.extend(e[0] for e in POOL.sessions.values()),
    )
    assert torch.equal(y, golden)
    b = t["down"]["unit"]["backend"]
    assert b["backend"] == "fake" and b["fake"] and b["tier"] == "model"
    assert b["backend_calls"] == 3 * 2  # 6 rows in calls of 4 + 2, three forward passes
    assert b["frames_sent"] == 18 and b["frames_checked"] == 3 * 2 and b["mismatches"] == 0
    assert set(b["wall_s"]) >= {"host_prep", "backend_call", "backend_host", "backend_kernel"}
    (sess,) = sessions
    assert sess.loads == 1 and sess.calls == 6  # weights loaded once, reused by every call
    assert sess.closed  # closed at detach
    st = per["down"]["stats"]
    assert st["path"] == "fake backend" and st["backend"]["frames_sent"] == 18
    assert gt["down"]["unit"].get("backend") is None  # golden: no session at all


def test_layers_of_a_run_share_one_session_and_each_load_their_weights():
    seen = []
    x = torch.randn(3, 32)
    _, t, _ = run({"model": VM, "backend": "fake"}, x, include=("up", "down"),
                  probe=lambda m: seen.extend(e[0] for e in POOL.sessions.values()))
    (sess,) = seen
    assert sess.loads == 2 and sess.calls == 2
    totals = summarize_links(t)["totals"]
    assert totals["frames_sent"] == 6 and summarize_links(t)["targets"] == 2


def test_golden_label_and_config_unchanged_and_option_validation():
    p = UnitModel(model=VM, params={"K": 8})
    assert p.config == {"model": VM, "params": {"K": 8}}
    assert _policy_label([(p.name, p.config)]) == "unit_model-vector_matvec.matvec-K8"
    q = UnitModel(model=VM, backend="card", frames_per_call=256)
    assert q.config["backend"] == "card" and q.config["frames_per_call"] == 256
    for bad in (
        {"backend": "gpu"},
        {"frames_per_call": 8},  # golden runs in process: nothing is batched
        {"backend": "fake", "frames_per_call": 0},
        {"backend": "fake", "sample_frames": -1},
        {"backend": "fake", "backend_options": []},
        {"backend": "fake", "counters_every": -2},
    ):
        with pytest.raises(ValueError):
            UnitModel(model=VM, **bad)
    assert runtime_name("golden", {}) is None
    assert runtime_name("sim", {}) == "agentsparse.runtime"
    assert runtime_name("golden", {"runtime": "m"}) == "m"


@pytest.mark.parametrize(
    "fault, match",
    [
        ({"kind": "wrong_row", "call": 1, "row": 1, "col": 3},
         r"disagrees with the NumPy golden model at forward call 0, backend call 1, row 3, "
         r"output 3"),
        ({"kind": "short", "call": 0}, r"returned shape \(1, 16\) for 2 frames"),
        ({"kind": "timeout", "call": 2}, r"backend call 0: the backend call failed: TimeoutError"),
        ({"kind": "float", "call": 0}, r"returned ndarray of float64, not an integer ndarray"),
    ],
)
def test_injected_faults_stop_the_run_naming_layer_call_and_row(fault, match):
    x = torch.randn(4, 32)
    # check_rows 4: every frame is compared, so the corrupted row is always among them
    config = {"model": VM, "backend": "fake", "frames_per_call": 2, "check_rows": 4,
              "backend_options": {"fault": fault}}
    with pytest.raises(BackendError, match=match) as err:
        run(config, x, passes=2)
    assert "on down (fake backend" in str(err.value) or "on down:" in str(err.value)


def test_sample_frames_sends_a_sample_and_compares_every_sampled_frame():
    x = torch.randn(10, 32)
    golden, _, _ = run({"model": VM}, x)
    y, t, _ = run({"model": VM, "backend": "fake", "sample_frames": 3}, x, passes=2)
    assert torch.equal(y, golden)
    b = t["down"]["unit"]["backend"]
    assert b["frames_sent"] == 6 and b["frames_checked"] == 6
    with pytest.raises(BackendError, match="disagrees with the in-process golden model"):
        run({"model": VM, "backend": "fake", "sample_frames": 3,
             "backend_options": {"fault": {"kind": "wrong_row", "call": "every"}}}, x)


def test_card_backend_needs_xrt_and_sim_needs_the_runtime(monkeypatch):
    monkeypatch.delenv("XILINX_XRT", raising=False)
    with pytest.raises(BackendError, match=r"XILINX_XRT is not set.*source /opt/xilinx/xrt"):
        run({"model": VM, "backend": "card"}, torch.randn(2, 32))
    with pytest.raises(BackendError, match="cannot import"):
        run({"model": VM, "backend": "sim",
             "backend_options": {"runtime": "no_such_runtime_mod"}}, torch.randn(2, 32))


def test_a_card_run_adds_a_function_record_with_the_wall_clock_split(tmp_path):
    x = torch.randn(5, 32)
    _, timing, per = run({"model": VM, "params": {"ACC_W": 24}, **FAKE_CARD,
                          "frames_per_call": 2}, x)
    b = timing["down"]["unit"]["backend"]
    assert b["counters"]["every"] == 1 and b["counters"]["samples"] == 3  # card default
    assert b["counters"]["sums"]["frames"] == 5
    spec = shared()
    doc = {
        "injector": {
            "spec": {"policy": "unit_model", "config": {"model": VM, **FAKE_CARD}},
            "injected_targets": ["down"],
            "per_target": per,
            "summary": {},
            "shared_spec": {"path": None, "content": spec.raw, "fixed_point": True,
                            "numerics": spec.describe(), "targets": ["down"],
                            "cell_targets": [], "per_target": timing,
                            "backend": summarize_links(timing)},
        },
        "results": {"wikitext": {"word_perplexity,none": 15.0}},
        "_run_meta": {"model": "m", "tasks": ["wikitext"], "limit": 8, "max_length": 2048},
    }
    doc["record"] = record_fields(doc)
    art = backend_artifact_path(tmp_path / "run.json")
    assert art.name == "run.backend.json"
    rec = function_record(doc, tmp_path / "run.json", art)
    assert rec["link"] == "function" and rec["tier"] == "model"  # the fake says so itself
    assert rec["note"].startswith("LOOPBACK FAKE") and "never a speed-up claim" in rec["note"]
    m = rec["metrics"]
    assert m["vectors"]["value"] == 5 and m["mismatches"]["value"] == 0
    assert m["bit_exact"]["value"] is True and m["ppl"]["value"] == 15.0
    assert m["wall_backend_call_us"]["unit"] == "us"
    assert rec["params"] == doc["record"]["params"] and rec["variant"] == doc["record"]["variant"]
    # the variant names the design, not where it ran (the tier does)
    assert doc["record"]["variant"] == "unit_model-vector_matvec.matvec+fxp-int8row+exact"
    json.dumps(rec)
    doc["injector"]["shared_spec"]["backend"]["backend"] = "fake"
    assert function_record(doc) is None  # the plain fake writes no function record


@pytest.mark.gpu
@CUDA
def test_fake_backend_computing_on_the_gpu_matches():
    x = torch.randn(40, 32)
    golden, _, _ = run({"model": VM, "params": {"K": 16}}, x, device="cuda")
    y, _, _ = run({"model": VM, "params": {"K": 16}, "backend": "fake", "frames_per_call": 16,
                   "backend_options": {"compute": "torch", "device": "cuda"}}, x, device="cuda")
    assert torch.equal(y, golden)


# ------------------------------------------------------------------ general operand API
def _attn_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(-127, 128, (5, 8), generator=g, dtype=torch.int8)
    k = torch.randint(-127, 128, (12, 8), generator=g, dtype=torch.int8)
    v = torch.randint(-127, 128, (12, 6), generator=g, dtype=torch.int8)
    return q, k, v


def test_operator_with_two_resident_operands_through_the_general_path():
    q, k, v = _attn_inputs()
    want = torch.from_numpy(loopback.attend(q.numpy(), k.numpy(), v.numpy(), SHIFT=4))
    with Operator("fake", loopback.ATTEND, {"SHIFT": 4}) as op:
        kc = op.to(k, name="keys", layout="row")
        vc = op.to(v, name="values", layout="row")
        assert op.to(k, name="keys", layout="row").handle is kc.handle  # idempotent by name
        assert torch.equal(kc.cpu(), k) and kc.handle.channel != vc.handle.channel
        assert torch.equal(op(q, kc, vc), want)
        out = op.empty((5, 6), "int64")
        assert op(q, kc, vc, out=out) is out and torch.equal(out.cpu(), want)
        on_card = op(q, kc, vc, out="card")
        assert torch.equal(on_card.cpu(), want)
        # an int64 result is not an int8 query: the signature refuses the chain
        with pytest.raises(BackendError, match=r"operand q \(stream\): dtype int64"):
            op(on_card, kc, vc)
        with pytest.raises(BackendError, match="takes 3 operands"):
            op(q, kc)
        with pytest.raises(BackendError, match="layout 'column', the unit needs 'row'"):
            op(q, op.to(k, layout="column"), vc)
        with pytest.raises(BackendError, match=r"n=11, another operand has n=12"):
            op(q, kc, op.to(v[:11]))
        with pytest.raises(ValueError, match="already on the card with other data"):
            op.to(v, name="keys")
        vc.free()
        with pytest.raises(BackendError, match="was freed"):
            op(q, kc, vc)
        sess = op.session
    assert sess.closed and sess.resident_bytes == 0


def test_runtime_sugar_and_session_discipline():
    sess = loopback.open(backend="sim", unit=VM, params={"K": 4})
    w = np.random.default_rng(0).integers(-127, 128, (16, 64)).astype(np.int8)
    x = np.random.default_rng(1).integers(-127, 128, (3, 64)).astype(np.int8)
    h = sess.load("weights/down", w)
    assert h.layout == "column" and sess.load("weights/down", w) is h and sess.loads == 1
    y = sess.call(x, resident=h)
    ref = vm.matvec(x.astype(np.int64), w.astype(np.int64), K=4)["out"]
    assert np.array_equal(y, ref) and sess.last_timing.keys() == {"host_s", "kernel_s"}
    assert sess.counters()["frames"] == 3
    with pytest.raises(ValueError, match="layout 'row', the unit needs 'column'"):
        sess.call(x, sess.to(w))  # moved without the unit's layout
    with pytest.raises(ValueError, match="unknown cfg keys"):
        sess.call(x, resident=h, cfg={"mode": 1})
    with pytest.raises(ValueError, match="C-contiguous"):
        sess.call(np.asfortranarray(np.repeat(x, 2, axis=0)), resident=h)
    other = loopback.open(unit=VM)
    with pytest.raises(ValueError, match="another session"):
        other.call(x, resident=h)
    other.close()
    sess.close()
    with pytest.raises(RuntimeError, match="closed"):
        sess.call(x, resident=h)
    with pytest.raises(ValueError, match="roles must be"):
        loopback.check_signature([{"name": "w", "role": "resident", "dtype": "int8",
                                   "shape": ["n"]}])


def test_to_card_round_trips_torch_tensors_exactly():
    sess = loopback.open(unit=loopback.ATTEND)
    t = torch.arange(-6, 6, dtype=torch.int16).reshape(3, 4)
    c = to_card(t, sess, name="t")
    assert c.shape == (3, 4) and c.handle.dtype == np.int16 and torch.equal(c.cpu(), t)
    sess.close()


# ------------------------------------------------------------------ the real runtime
def test_the_operator_runtime_golden_backend_when_importable():
    """``agentsparse.runtime`` (golden backend, built-in ``op_dense_small``: 32 outputs) in
    the loop gives the int8 dense path's output exactly. Skips without the runtime."""
    runtime = pytest.importorskip("agentsparse.runtime")
    from torch_model_injector.policy import Identity

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(3)
            self.up = nn.Linear(16, 64)
            self.down = nn.Linear(64, 32)

        def forward(self, x):
            return self.down(torch.relu(self.up(x)))

    def go(policy, config):
        m = M()
        inject(m, policy, config, include=["down"])
        try:
            attach_fixed_point(m, shared())
            with torch.no_grad():
                y = m(x)
        finally:
            t = detach_fixed_point(m)
            uninject(m)
        return y, t

    x = torch.randn(12, 16)
    ref, _ = go(Identity, None)
    config = {"model": "agentsparse.harness.operator.model.dense_small:dense_small",
              "params": {"N_IN": 64}, "backend": "golden", "frames_per_call": 5,
              "check_rows": 3,
              "backend_options": {"runtime": runtime.__name__, "unit": "op_dense_small"}}
    y, t = go(UnitModel, config)
    b = t["down"]["unit"]["backend"]
    assert torch.equal(y, ref)
    assert (b["backend_calls"], b["frames_sent"], b["mismatches"]) == (3, 12, 0)


FILTER_RT = '''
from torch_model_injector import loopback
from torch_model_injector.units import vector_matvec as vm

SEEN = []


def tk(x, w, K=0, DENSE=0, N_IN=None, N_OUT=None):
    assert (N_OUT, N_IN) == w.shape
    return vm.matvec(x, w, K=0 if DENSE else K)


def unit_info(unit):
    if unit != "tk_unit":
        raise KeyError(unit)
    return {"signature": {"params": ["N_IN", "N_OUT", "K", "DENSE"]}, "params": {"K": 704}}


def open(backend, unit, params, **options):
    SEEN.append((unit, dict(params), dict(options)))
    return loopback.open(backend=backend, unit="filter_rt:tk", params=params, **options)
'''


def test_runtime_params_filtered_through_unit_info(tmp_path, monkeypatch):
    (tmp_path / "filter_rt.py").write_text(FILTER_RT)
    monkeypatch.syspath_prepend(str(tmp_path))
    import filter_rt

    x = torch.randn(5, 32)
    opts = {"runtime": "filter_rt", "unit": "tk_unit", "record_note": "bitstream b at 1 MHz"}
    base = {"model": VM, "params": {"LANES": 16, "ACC_W": 32, "K": 8}, "backend": "golden"}
    golden, _, _ = run({"model": VM, "params": {"K": 8}}, x)
    y, t, _ = run({**base, "backend_options": opts}, x)
    assert torch.equal(y, golden)
    b = t["down"]["unit"]["backend"]
    assert b["runtime_params"] == {"K": 8, "N_IN": 64, "N_OUT": 16}
    assert b["dropped_params"] == {"LANES": 16, "ACC_W": 32}
    assert b["record_note"] == "bitstream b at 1 MHz"
    unit, params, options = filter_rt.SEEN[-1]
    assert unit == "tk_unit" and params == b["runtime_params"]
    assert not set(options) & {"runtime", "unit", "params", "record_note"}
    # runtime-only parameters: DENSE mode of the unit is the injector's dense model
    dense, _, _ = run({"model": VM}, x)
    y, t, _ = run({"model": VM, "backend": "golden",
                   "backend_options": {**opts, "params": {"DENSE": 1}}}, x)
    assert torch.equal(y, dense) and t["down"]["unit"]["backend"]["runtime_params"]["DENSE"] == 1
    with pytest.raises(BackendError, match=r"backend_options.params \['LANES'\]"):
        run({"model": VM, "backend": "golden",
             "backend_options": {**opts, "params": {"LANES": 4}}}, x)
    with pytest.raises(BackendError, match="set backend_options.unit"):
        run({"model": VM, "backend": "golden",
             "backend_options": {"runtime": "filter_rt", "unit": "nope"}}, x)
    summary = summarize_links(t)
    assert summary["runtime_params"]["DENSE"] == 1 and summary["dropped_params"] == {}


def test_counter_sums_flatten_nested_counters_and_skip_checksums():
    from torch_model_injector.opbackend import _flat_counters

    c = {"counters": {"beats": 4, "cycles": 9}, "checksum": 123, "status": 7, "polls": 2,
         "ok": True}
    assert _flat_counters(c) == {"counters.beats": 4, "counters.cycles": 9, "polls": 2}


def test_labels_of_backend_runs_stay_short_and_writing_never_loses_a_run(
    tmp_path, capsys, monkeypatch
):
    from torch_model_injector.eval.evaluator import (
        MAX_LABEL,
        NAME_BYTES,
        label_for,
        result_line,
        writable_path,
        write_document,
    )
    from torch_model_injector.spec import parse_spec

    note = "bitstream " + "/very/long/path/op_krnl.xclbin " * 20 + "kernel clock 281 MHz"
    spec = parse_spec({"policy": "unit_model", "include": ["down"], "config": {
        "model": VM, "params": {"K": 704, "ACC_W": 32}, "backend": "card", "frames_per_call": 2048,
        "backend_options": {"runtime": "agentsparse.runtime", "unit": "topk_matvec",
                            "xclbin": "/x" * 200, "record_note": note}}})
    label = label_for(spec, shared())
    assert label == "unit_model-vector_matvec.matvec-ACC_W32-K704-oncard-fxp-spec"
    assert "record_note" not in label and "xclbin" not in label
    many = parse_spec({"policy": "unit_model", "include": ["down"], "config": {
        "model": VM, "params": {f"P{i}": "v" * 20 for i in range(30)}}})
    capped = label_for(many)
    assert len(capped) == MAX_LABEL and capped != label_for(parse_spec(
        {"policy": "unit_model", "include": ["down"],
         "config": {"model": VM, "params": {f"P{i}": "w" * 20 for i in range(30)}}}))
    # a name that cannot be a file name falls back to a short one, and says so
    long = tmp_path / ("x" * 300 + ".json")
    alt = writable_path(long, "lbl")
    assert alt.parent == tmp_path and len(alt.name.encode()) <= NAME_BYTES
    assert "too long" in capsys.readouterr().err
    monkeypatch.chdir(tmp_path)  # the last fallback is the working directory
    blocker = tmp_path / "file"
    blocker.write_text("")
    written = write_document(blocker / "sub" / "doc.json", "{}", "lbl")  # parent is a file
    assert written.read_text() == "{}" and written.name.startswith("run-")
    assert written.parent == tmp_path
    assert "was written to" in capsys.readouterr().err
    x = torch.randn(4, 32)
    _, timing, _ = run({"model": VM, **FAKE_CARD}, x)
    doc = {"label": "L", "results": {"wikitext": {"word_perplexity,none": 26.25}}}
    line = result_line(doc, timing)
    assert "wikitext/word_perplexity 26.25" in line
    assert "4 frames sent, 2 checked, 0 mismatches" in line


def test_a_run_on_two_backends_is_named_mixed_and_gets_no_function_record():
    """One target on the fake runtime, one on the loopback card; the run
    summary said ``fake`` (the first target's) with both targets' frames, and a real card
    second would have been written at the first's tier."""
    model = TwoLayer()
    inject(model, UnitModel, {"model": VM, "backend": "fake"}, include=["up"])
    inject(model, UnitModel, {"model": VM, **FAKE_CARD}, include=["down"])
    try:
        attach_fixed_point(model, shared())
        with torch.no_grad():
            model(torch.randn(5, 32))
    finally:
        timing = detach_fixed_point(model)
        per = collect_stats(model)
        uninject(model)
    s = summarize_links(timing)
    assert {v["backend"] for v in s["per_target"].values()} == {"fake", "card"}
    assert s["backend"] == s["tier"] == "mixed" and "backend" in s["mixed"]
    assert s["totals"]["frames_sent"] == 10 and s["fake"] is True
    doc = {"injector": {"spec": [{"policy": "unit_model", "config": {"model": VM}}],
                        "per_target": per, "summary": {},
                        "shared_spec": {"backend": s}}, "results": {}, "_run_meta": {}}
    assert function_record(doc) is None


def _link_block(backend, fake, frames=4, rows=None, checked=None):
    b = {"backend": backend, "runtime": "rt", "unit": "u", "tier": TIERS_OF[backend],
         "fake": fake, "backend_calls": 1, "frames_sent": frames,
         "frames_checked": frames if checked is None else checked, "mismatches": 0,
         "words_checked": 0, "words_mismatched": 0, "resident_bytes": 1,
         "wall_s": {"session_open": 0.0}}
    if rows is not None:
        b["rows_total"] = rows
    return {"unit": {"backend": b}}


TIERS_OF = {"card": "fpga", "sim": "sim_rtl", "fake": "model"}


def test_a_mixed_run_is_fake_when_any_target_is_and_says_why_it_has_no_function_record(
        capsys):
    """``fake`` comes from every target, not the first; the
    accuracy record's tools say why no function record was written."""
    from torch_model_injector.eval.evaluator import mixed_note

    s = summarize_links({"a": _link_block("card", False), "b": _link_block("sim", True)})
    assert s["backend"] == "mixed" and s["fake"] is True
    doc = {"injector": {"spec": {"policy": "unit_model", "config": {"model": VM}},
                        "per_target": {}, "summary": {},
                        "shared_spec": {"backend": s}}, "results": {}, "_run_meta": {}}
    note = record_fields(doc)["tools"]["no_function_record"]
    assert note == mixed_note(s) and "card (fpga), sim (sim_rtl)" in note
    assert "no function record written" in note


def test_every_frame_needs_every_row_through_the_backend():
    """The run's ``every_frame`` is false when rows did not go
    through the backend, and the record's ``check_every_frame`` is false whenever rows
    came from the golden model, whatever the summary says."""
    s = summarize_links({"a": _link_block("card", False, frames=4, rows=6)})
    assert s["check"]["every_frame"] is False
    s_all = summarize_links({"a": _link_block("card", False, frames=4, rows=4)})
    assert s_all["check"]["every_frame"] is True
    s["check"]["every_frame"] = True  # a summary that claims it anyway
    doc = {"injector": {"spec": {"policy": "unit_model", "config": {"model": VM}},
                        "per_target": {}, "summary": {}, "shared_spec": {"backend": s}},
           "results": {}, "_run_meta": {}}
    assert function_record(doc)["metrics"]["check_every_frame"]["value"] is False


def test_sessions_with_other_options_are_not_shared():
    """Two targets with different backend options (two bitstreams,
    two build directories) must not share the first one's session."""
    a = Operator("fake", VM, {}, {"channels": 4})
    b = Operator("fake", VM, {}, {"channels": 2})
    c = Operator("fake", VM, {}, {"channels": 4})
    try:
        assert a.session is not b.session and a.session is c.session
        assert b.session.channels == 2
    finally:
        for op in (a, b, c):
            op.close()
