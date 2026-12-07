"""Result-document bookkeeping: labels, summaries, layer weights, provenance, counters."""

from __future__ import annotations

from pathlib import Path

import pytest

from torch_model_injector.eval.evaluator import _policy_label, record_variant


# --------------------------------------------------------------------------- labels
def test_true_booleans_and_lists_reach_the_label() -> None:
    sink = _policy_label([("block_topk_attention", {"mode": "page", "sink_block": True})])
    plain = _policy_label([("block_topk_attention", {"mode": "page"})])
    off = _policy_label([("block_topk_attention", {"mode": "page", "sink_block": False})])
    assert sink == "block_topk_attention-modepage-sink_block"
    assert off == "block_topk_attention-modepage-nosink_block"
    assert len({sink, plain, off}) == 3
    lst = _policy_label([("p", {"layers": [0, 3, 12], "names": ["a", "b"]})])
    assert lst == "p-layers0_3_12-namesa_b"
    assert _policy_label([("p", {"layers": [0, 3]})]) != _policy_label([("p", {"layers": [0]})])


def test_record_variant_tells_the_sink_block_apart() -> None:
    def doc(cfg):
        return {"injector": {"spec": {"policy": "block_topk_attention", "config": cfg}}}

    a = record_variant(doc({"mode": "cluster", "blocks": 16, "sink_block": True}))
    b = record_variant(doc({"mode": "cluster", "blocks": 16}))
    assert a != b and a.endswith("-sink_block")


def _engine_doc(engine=None):
    cfg = {"block": 16, "budget": 16, "mode": "cluster", "softmax": "frame"}
    if engine is not None:
        cfg["engine"] = engine
    return {"injector": {"spec": {"policy": "scaled_page_attention", "config": cfg},
                         "summary": {}},
            "_run_meta": {"model": "m", "tasks": ["t"], "limit": 2, "max_length": 9}}


def test_an_engine_table_is_where_the_run_was_not_the_design_point() -> None:
    """One design on two bitstreams (and in the policy alone) is one point: the engine table
    stays out of variant and params and is named in tools (push 2 A2, item 1)."""
    from torch_model_injector.eval.evaluator import record_fields

    def card(xclbin):
        return {"backend": "card", "check": "policy", "dense_layers": [16],
                "options": {"xclbin": xclbin}, "unit": "/s/study::op_spa"}

    a = record_fields(_engine_doc(card("/b/opspa2/op_krnl.xclbin")))
    b = record_fields(_engine_doc(card("/b/opspa4/op_krnl.xclbin")))
    plain = record_fields(_engine_doc())
    assert a["variant"] == b["variant"] == plain["variant"]
    assert a["params"] == b["params"] == plain["params"] and "engine" not in a["params"]
    assert a["tools"]["engine_backend"] == "card" and "opspa2" in a["tools"]["engine"]
    assert "opspa4" in b["tools"]["engine"] and "engine" not in plain["tools"]
    assert "op_spa on the card backend" in a["note"]
    # a document written before carries the table in its own record block, imported as
    # written; only the label of its file still names the engine (file names stay apart)
    from torch_model_injector.eval.evaluator import _label_config

    assert "engine" in _label_config({"engine": card("/x"), "block": 16})


# --------------------------------------------------------------------------- maxima
def _entry(stats, policy=None, kind="attention", **extra):
    from torch_model_injector.inject import _declared

    out = {"kind": kind, "stats": stats, **extra}
    if policy is not None:
        out.update(_declared(policy))
    return out


def test_worst_cases_are_maximised_not_averaged() -> None:
    from tmi_studies.block_topk import BlockTopKAttention

    from torch_model_injector.metrics import summarize

    per = {
        "l0": _entry({"kv_bytes_dense": 1.0, "resident_blocks_max": 9.0, "acc_absmax": 4.0,
                      "checked_frames": 2, "transfer_ratio": 0.5}, BlockTopKAttention),
        "l1": _entry({"kv_bytes_dense": 3.0, "resident_blocks_max": 30.0, "acc_absmax": 9.0,
                      "checked_frames": 3, "transfer_ratio": 0.25}, BlockTopKAttention),
    }
    sm = summarize(per)
    assert sm["max_resident_blocks_max"] == 30.0 and sm["max_acc_absmax"] == 9.0
    assert "mean_resident_blocks_max" not in sm and "mean_acc_absmax" not in sm
    assert sm["total_checked_frames"] == 5
    assert sm["mean_transfer_ratio"] == (0.5 * 1 + 0.25 * 3) / 4  # weighted by dense bytes
    # an undeclared *_max stat is a maximum too
    sm = summarize({"a": _entry({"kv_bytes_dense": 1, "x_max": 2}),
                    "b": _entry({"kv_bytes_dense": 1, "x_max": 5})})
    assert sm["max_x_max"] == 5 and "mean_x_max" not in sm


def test_a_declared_rate_keeps_its_mean() -> None:
    from torch_model_injector.metrics import summarize

    per = {"a": _entry({"kv_bytes_dense": 1, "hit_max": 0.2}, rates=["hit_max"]),
           "b": _entry({"kv_bytes_dense": 1, "hit_max": 0.4}, rates=["hit_max"])}
    sm = summarize(per)
    assert sm["mean_hit_max"] == pytest.approx(0.3) and "max_hit_max" not in sm


def test_attention_and_unit_policies_declare_traffic_and_maxima_for_records() -> None:
    from tmi_studies.block_topk import BlockTopKAttention

    from torch_model_injector.eval.evaluator import record_fields
    from torch_model_injector.metrics import summarize
    from torch_model_injector.unit import UnitModel

    assert {"resident_blocks_max", "acc_bound_max"} <= set(BlockTopKAttention.max_stats)
    assert {"acc_hwm_max", "acc_bound_max"} <= set(UnitModel.max_stats)
    per = {f"l{i}": _entry({"kv_bytes_dense": 2.0, "kv_bytes_per_token_kv_head": 100.0 + i,
                            "transfer_ratio_vs_shared_dense": 0.25, "resident_blocks_max": i,
                            "mass_captured": 0.9, "checked_frames": 4}, BlockTopKAttention)
           for i in range(3)}
    doc = {"injector": {"spec": {"policy": "block_topk_attention", "config": {}},
                        "summary": summarize(per)}, "results": {}, "_run_meta": {}}
    m = record_fields(doc)["metrics"]
    assert m["kv_bytes_per_token_kv_head"] == {"value": 101.0, "unit": "bytes"}
    assert m["transfer_ratio_vs_shared_dense"] == {"value": 0.25, "unit": "ratio"}
    assert m["resident_blocks_max"]["value"] == 2 and m["checked_frames"]["value"] == 12
    per = {f"t{i}": _entry({"rows": 10, "saturated": i, "acc_hwm_max": 1000 * (i + 1),
                            "acc_bound_max": 5000, "selected_density": 0.25},
                           UnitModel, kind="module", parameters=100) for i in range(2)}
    doc = {"injector": {"spec": {"policy": "unit_model", "config": {}},
                        "summary": summarize(per)}, "results": {}, "_run_meta": {}}
    m = record_fields(doc)["metrics"]
    assert m["acc_hwm_max"]["value"] == 2000 and m["saturated"]["value"] == 1


def test_compare_shows_the_maximum_of_a_headline_maximum() -> None:
    from torch_model_injector.eval.compare import discover_columns, resolve_columns
    from torch_model_injector.metrics import summarize
    from torch_model_injector.unit import UnitModel

    per = {"t": _entry({"rows": 1, "saturated": 0, "acc_hwm_max": 7, "selected_density": 1},
                       UnitModel, kind="module", parameters=1)}
    doc = {"injector": {"summary": summarize(per), "per_target": per}}
    cols = discover_columns([doc])
    assert "max_acc_hwm_max" in cols and "mean_acc_hwm_max" not in cols
    assert resolve_columns([doc], ["acc_hwm_max"]) == ["max_acc_hwm_max"]
    # a document written before keeps its mean_ column
    old = {"injector": {"summary": {"mean_acc_hwm_max": 7.0}, "per_target": per}}
    assert "mean_acc_hwm_max" in discover_columns([old])


# --------------------------------------------------------------------------- weighting
def test_summary_names_its_weight_and_says_when_it_fell_back() -> None:
    from tmi_studies.scaled_page import ScaledPageAttention

    from torch_model_injector.metrics import summarize

    per = {"a": _entry({"kv_bytes_dense": 1.0, "r": 1.0}, ScaledPageAttention),
           "b": _entry({"kv_bytes_dense": 3.0, "r": 2.0}, ScaledPageAttention)}
    sm = summarize(per)
    assert sm["weighting"] == {"attention": "kv_bytes_dense"}
    assert sm["mean_r"] == 1.75 and "unweighted_stats" not in sm
    # the weight stat renamed away: unweighted, and the summary says so
    per = {"a": _entry({"dense_bytes": 1.0, "r": 1.0}), "b": _entry({"dense_bytes": 3.0, "r": 2.0})}
    sm = summarize(per)
    assert sm["weighting"] == {"attention": "unweighted (no target carries kv_bytes_dense)"}
    assert sm["mean_r"] == 1.5 and "r" in sm["unweighted_stats"]


def test_a_policy_declares_its_weight_stat() -> None:
    from torch_model_injector.metrics import summarize
    from torch_model_injector.policy import Policy

    class P(Policy):
        name = "weighted_by_tokens"
        kind = "attention"
        weight_stat = "tokens"

    per = {"a": _entry({"tokens": 1.0, "r": 1.0}, P), "b": _entry({"tokens": 3.0, "r": 2.0}, P)}
    sm = summarize(per)
    assert sm["weighting"] == {"attention": "tokens"} and sm["mean_r"] == 1.75


# --------------------------------------------------------------------------- provenance
def test_checkout_state_is_read_when_the_process_starts(monkeypatch) -> None:
    from torch_model_injector import provenance as prov
    from torch_model_injector.eval.evaluator import record_fields

    commit, dirty = prov.STARTUP_STATE
    meta = prov.provenance("cpu", ("abc1234", True))
    assert meta["torch_model_injector_commit"] == "abc1234"
    assert meta["torch_model_injector_dirty"] is True
    # a later commit does not change what a run that started before it records
    monkeypatch.setattr(prov, "checkout_state", lambda: ("fff0000", False))
    assert prov.provenance("cpu", prov.STARTUP_STATE)["torch_model_injector_commit"] == commit
    doc = {"injector": {}, "results": {}, "_run_meta": meta}
    tools = record_fields(doc)["tools"]
    assert tools["torch_model_injector_commit"] == "abc1234"
    assert tools["torch_model_injector_dirty"] == "true"
    # documents written before carry no dirty flag: their tools stay as they were
    old = {"injector": {}, "results": {},
           "_run_meta": {"torch_model_injector_commit": "abc1234+dirty"}}
    assert "torch_model_injector_commit" not in record_fields(old)["tools"]


def _git(root: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def _package(at: Path) -> Path:
    """A stand-in package directory ``<at>/torch_model_injector`` (what checkout_state reads
    is the directory holding it)."""
    (at / "torch_model_injector").mkdir(parents=True)
    (at / "torch_model_injector" / "__init__.py").write_text("x = 1\n")
    return at


def test_checkout_state_in_both_layouts_and_outside_git(tmp_path, capfd) -> None:
    """The injector's own repository (``.git`` beside the package) and the public single
    repository (``.git`` one level up, the framework beside it) both give the commit; the
    dirty flag looks at the injector's directory only; outside git, and in a repository
    that does not track the package (a copy), the state is unknown and nothing is printed.
    Before: ``(root / ".git").exists()`` gave ``(None, None)`` in the single repository."""
    from torch_model_injector.provenance import checkout_state

    own = _package(tmp_path / "own")
    _git(own, "init", "-q")
    _git(own, "add", "-A")
    _git(own, "commit", "-qm", "c")
    assert checkout_state(own) == (_git(own, "rev-parse", "--short", "HEAD"), False)

    pub = tmp_path / "pub"
    inj = _package(pub / "torch-model-injector")
    (pub / "agentsparse").mkdir()
    (pub / "agentsparse" / "mod.py").write_text("y = 1\n")
    _git(pub, "init", "-q")
    _git(pub, "add", "-A")
    _git(pub, "commit", "-qm", "c")
    head = _git(pub, "rev-parse", "--short", "HEAD")
    assert checkout_state(inj) == (head, False)
    (pub / "agentsparse" / "mod.py").write_text("y = 2\n")  # the framework's change
    assert checkout_state(inj) == (head, False)
    (inj / "torch_model_injector" / "__init__.py").write_text("x = 2\n")
    assert checkout_state(inj) == (head, True)

    plain = _package(tmp_path / "plain" / "torch-model-injector")
    other = tmp_path / "other"  # a repository holding an untracked copy of the package
    other.mkdir()
    (other / "README").write_text("r\n")
    _git(other, "init", "-q")
    _git(other, "add", "README")
    _git(other, "commit", "-qm", "c")
    copy = _package(other / "vendored")
    capfd.readouterr()
    assert checkout_state(plain) == (None, None)
    assert checkout_state(copy) == (None, None)
    out, err = capfd.readouterr()
    assert out == "" and err == ""


def test_lm_eval_git_probe_is_quiet_outside_a_checkout(tmp_path, monkeypatch, capfd) -> None:
    """lm-eval asks ``git describe`` about the current directory without capturing its
    error, so ``tmi eval`` outside a checkout printed "fatal: not a git repository".
    ``quiet_git_probe`` answers the same question silently (None outside git)."""
    pytest.importorskip("lm_eval")
    import lm_eval.evaluator as lev

    from torch_model_injector.eval.evaluator import quiet_git_probe

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    before = lev.get_git_commit_hash
    capfd.readouterr()
    with quiet_git_probe():
        assert lev.get_git_commit_hash() is None
    assert lev.get_git_commit_hash is before
    with pytest.raises(KeyboardInterrupt), quiet_git_probe():  # restored on any exit
        raise KeyboardInterrupt
    assert lev.get_git_commit_hash is before
    out, err = capfd.readouterr()
    assert "fatal" not in err and out == ""


def test_framework_version_is_the_record_writers_stamp(monkeypatch) -> None:
    """``_run_meta.agentsparse``: the framework the run could use, in the form
    agentsparse's record writer stamps (``results.records.package_version``)."""
    import importlib.util
    import subprocess

    from torch_model_injector import provenance as prov

    spec = importlib.util.find_spec("agentsparse")
    if spec is None:
        assert prov.framework_version() is None
        return
    got = prov.framework_version()
    import agentsparse

    root = Path(agentsparse.__file__).resolve().parent.parent
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    assert got.startswith(f"{agentsparse.__version__}+{sha}") if sha else got == \
        agentsparse.__version__
    try:
        from agentsparse.results.records import package_version
    except Exception:  # noqa: BLE001 - the framework's own deps may be absent here
        package_version = None
    if package_version is not None:
        package_version.cache_clear()
        assert got == package_version()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    assert prov.framework_version() is None


@pytest.mark.network
def test_a_run_records_the_checkout_it_started_from(monkeypatch, tmp_path) -> None:
    """``Evaluator.run`` records ``STARTUP_STATE``, and the checkout at the end when it
    moved during the run (tiny hub Llama, CPU)."""
    pytest.importorskip("lm_eval")
    from torch_model_injector import provenance as prov
    from torch_model_injector.eval.evaluator import Evaluator

    monkeypatch.setattr(prov, "STARTUP_STATE", ("0000000", False))
    seen = iter(["0.2.0.dev0+aaaaaaa", "0.2.0.dev0+bbbbbbb.dirty"])  # moved mid-run
    monkeypatch.setattr(prov, "framework_version", lambda: next(seen))
    ev = Evaluator("hf-internal-testing/tiny-random-LlamaForCausalLM", device="cpu",
                   dtype="float32", batch_size=2)
    try:
        try:
            ev.prepare(["lambada_openai"])
        except Exception as e:  # offline or hub unreachable
            pytest.skip(f"cannot reach lm-eval task data: {e}")
        doc = ev.run(["lambada_openai"], None, limit=2, output_path=tmp_path / "b.json")
    finally:
        ev.close()
    meta = doc["_run_meta"]
    assert meta["torch_model_injector_commit"] == "0000000"
    assert meta["torch_model_injector_dirty"] is False
    real = prov.checkout_state()
    if real != ("0000000", False):
        assert meta["torch_model_injector_commit_at_end"] == real[0]
    assert doc["record"]["tools"]["torch_model_injector_commit"] == "0000000"
    assert meta["agentsparse"] == "0.2.0.dev0+aaaaaaa"
    assert meta["agentsparse_at_end"] == "0.2.0.dev0+bbbbbbb.dirty"


# --------------------------------------------------------------------------- counters (8)
def test_run_totals_carry_counter_sums_and_maximise_peaks() -> None:
    from torch_model_injector.opbackend import merge_counters, summarize_links

    def link(busy, active, occ, samples=2, calls=2):
        return {"unit": {"backend": {
            "backend": "card", "runtime": "agentsparse.runtime", "unit": "u", "tier": "fpga",
            "fake": False, "backend_calls": calls, "frames_sent": 4, "frames_checked": 4,
            "mismatches": 0, "words_checked": 8, "words_mismatched": 0, "resident_bytes": 1,
            "wall_s": {"session_open": 0.1, "backend_call": 1.0},
            "counters": {"samples": samples, "every": 1, "sums": {
                "counters.busy_cycles": busy, "counters.res_active_cycles": active,
                "counters.res_occ_max": occ}}}}}

    b = summarize_links({"a": link(100, 80, 17), "b": link(50, 40, 12)})
    c = b["totals"]["counters"]
    assert c["sums"]["counters.res_active_cycles"] == 120
    assert c["sums"]["counters.busy_cycles"] == 150
    assert c["sums"]["counters.res_occ_max"] == 17  # a peak: the larger, not 29
    assert c["samples"] == 4 and c["calls"] == 4 and c["every_call"]
    per: dict = {}
    merge_counters(per, {"counters.res_occ_max": 17, "x": 1})
    merge_counters(per, {"counters.res_occ_max": 9, "x": 2})
    assert per == {"counters.res_occ_max": 17, "x": 3}
