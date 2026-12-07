"""``tmi eval`` protocol options: out-of-tree task directories, per-example samples beside
the document, the chat template. Defaults call lm-eval exactly as before."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from torch import nn

from torch_model_injector.eval import evaluator as ev_mod
from torch_model_injector.eval.evaluator import Evaluator, record_fields, sample_rows

LONG = "x" * 1000


class _FakeLM:
    def __init__(self) -> None:
        self.model = nn.Linear(2, 2)
        self.model.config = SimpleNamespace(_attn_implementation="eager")
        self.max_length = 64
        self.max_gen_toks = 8


def _raw() -> dict:
    sample = {"doc_id": 3, "doc": {"context": LONG, "question": "q?", "answers": ["a"],
                                   "long_field": LONG, "length": 12},
              "target": ["a"], "arguments": [["prompt", {}]], "resps": [["a b"]],
              "filtered_resps": ["a b"], "doc_hash": "h", "prompt_hash": "p",
              "target_hash": "t", "filter": "none", "qa_f1_score": 0.5}
    return {"results": {"tsk": {"qa_f1_score,none": 0.5}}, "versions": {"tsk": 1},
            "n-samples": {"tsk": {"effective": 1}}, "samples": {"tsk": [sample]}}


@pytest.fixture
def fake(monkeypatch):
    lm_eval = pytest.importorskip("lm_eval")
    seen: dict = {"calls": [], "check": [], "tm": []}

    def simple_evaluate(**kw):
        seen["calls"].append(kw)
        return _raw()

    monkeypatch.setattr(lm_eval, "simple_evaluate", simple_evaluate)
    monkeypatch.setattr(ev_mod, "check_tasks",
                        lambda names, md=None, ip=None: seen["check"].append(ip) or {})
    monkeypatch.setattr(ev_mod, "task_manager",
                        lambda md=None, ip=None: seen["tm"].append(ip) or "tm")
    return seen


def _evaluator(**kw) -> Evaluator:
    ev = Evaluator("fake-model", device="cpu", dtype="float32", **kw)
    ev._lm = _FakeLM()
    return ev


def test_defaults_call_lm_eval_as_before_and_write_no_samples(fake, tmp_path) -> None:
    ev = _evaluator()
    doc = ev.run(["tsk"], None, output_path=tmp_path / "b.json")
    kw = fake["calls"][0]
    assert "apply_chat_template" not in kw and "log_samples" not in kw
    assert fake["check"] == [None] and fake["tm"] == [None]
    meta = doc["_run_meta"]
    assert not {"chat_template", "include_path", "samples"} & set(meta)
    assert not (tmp_path / "b.samples.jsonl").exists()
    assert ":chat" not in doc["record"]["workload"]


def test_chat_template_samples_and_include_path(fake, tmp_path) -> None:
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    ev = _evaluator(include_path=[tasks], chat_template=True, log_samples=True)
    doc = ev.run(["tsk"], None, output_path=tmp_path / "out" / "b.json")
    kw = fake["calls"][0]
    assert kw["apply_chat_template"] is True and kw["log_samples"] is True
    assert fake["check"] == [[str(tasks)]] and fake["tm"] == [[str(tasks)]]
    meta = doc["_run_meta"]
    assert meta["chat_template"] is True and meta["include_path"] == [str(tasks)]
    assert meta["samples"] == "b.samples.jsonl"
    assert doc["record"]["workload"].endswith(":chat")
    rows = [json.loads(x) for x in (tmp_path / "out" / "b.samples.jsonl").read_text()
            .splitlines()]
    assert len(rows) == 1
    r = rows[0]
    assert r["task"] == "tsk" and r["doc_id"] == 3 and r["filtered_resps"] == ["a b"]
    assert r["qa_f1_score"] == 0.5 and r["target"] == ["a"]
    assert r["doc"] == {"question": "q?", "answers": ["a"], "length": 12}
    assert not {"arguments", "resps", "doc_hash", "prompt_hash"} & set(r)
    # the document itself carries no samples
    assert "samples" not in json.loads((tmp_path / "out" / "b.json").read_text())


def test_sample_rows_keep_short_fields_only() -> None:
    rows = sample_rows(_raw()["samples"])
    assert "context" not in rows[0]["doc"] and "long_field" not in rows[0]["doc"]


def test_workload_of_an_old_document_is_unchanged() -> None:
    doc = {"_run_meta": {"model": "m", "tasks": ["t"], "limit": 2, "max_length": 9,
                         "softmax_dtype": "float32"}, "injector": {}, "results": {}}
    assert record_fields(doc)["workload"] == "m:t:limit=2:max_length=9:logprob=float32"
    doc["_run_meta"]["chat_template"] = True
    assert record_fields(doc)["workload"].endswith(":logprob=float32:chat")


def test_cli_flags_and_defaults() -> None:
    from torch_model_injector.cli import build_parser

    p = build_parser()
    a = p.parse_args(["eval", "-m", "m", "-t", "t"])
    assert a.include_path is None and a.chat_template is False and a.log_samples is False
    a = p.parse_args(["eval", "-m", "m", "-t", "t", "--include-path", "x", "--include-path",
                      "y", "--chat-template", "--log-samples"])
    assert a.include_path == ["x", "y"] and a.chat_template and a.log_samples


def test_out_of_tree_task_resolves_through_include_path(tmp_path) -> None:
    pytest.importorskip("lm_eval")
    from torch_model_injector.eval.tasks import check_tasks, task_manager

    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"q": "1+1?", "a": "2"}) + "\n")
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "oot.yaml").write_text(
        "task: oot_probe_task\ndataset_path: json\ndataset_kwargs:\n"
        f"  data_files:\n    test: {data}\ntest_split: test\noutput_type: generate_until\n"
        "doc_to_text: '{{q}}'\ndoc_to_target: '{{a}}'\nmetric_list:\n"
        "  - metric: exact_match\n")
    with pytest.raises(RuntimeError, match="unknown lm-eval task"):
        check_tasks(["oot_probe_task"])
    assert "oot_probe_task" in check_tasks(["oot_probe_task"], include_path=[str(tasks)])
    with pytest.raises(RuntimeError, match="not a directory"):
        task_manager({}, [str(tmp_path / "missing")])


# -- host identification is opt-in (docs/CLI.md, "Result document schema") ---------------


def _host_names() -> list[str]:
    import socket

    names = {socket.gethostname(), socket.getfqdn()}
    names |= {n.split(".")[0] for n in names}
    return [n for n in names if n and len(n) >= 3 and not n.startswith("localhost")]


def test_a_result_document_names_no_host_by_default(fake, tmp_path, monkeypatch) -> None:
    """Before: ``provenance`` stamped ``socket.gethostname()`` into every document."""
    monkeypatch.delenv("TMI_RECORD_HOST", raising=False)
    doc = _evaluator().run(["tsk"], None, output_path=tmp_path / "b.json")
    assert doc["_run_meta"]["host"] == "unrecorded"
    text = (tmp_path / "b.json").read_text()
    for name in _host_names():
        assert name not in text, name


def test_the_host_name_on_request(monkeypatch) -> None:
    import socket

    from torch_model_injector import provenance as prov

    for value, want in (("1", socket.gethostname()), ("true", socket.gethostname()),
                        ("0", "unrecorded"), ("", "unrecorded")):
        monkeypatch.setenv(prov.HOST_ENV, value)
        assert prov.provenance("cpu", ("abc1234", False))["host"] == want, value


# ------------------------------------------------ regression tests from an outside review
def test_a_run_stamps_the_framework_at_start_and_end_without_the_network(
        fake, tmp_path, monkeypatch) -> None:
    """The merge-tier form of ``test_a_run_records_the_checkout_it_
    started_from`` (which needs the Hub): the framework read at the start and again when
    the document is written, both in ``_run_meta``."""
    from torch_model_injector import provenance as prov

    monkeypatch.setattr(prov, "STARTUP_STATE", ("0000000", False))
    seen = iter(["0.2.0.dev0+aaaaaaa", "0.2.0.dev0+bbbbbbb.dirty"])  # moved mid-run
    monkeypatch.setattr(prov, "framework_version", lambda: next(seen))
    doc = _evaluator().run(["tsk"], None, output_path=tmp_path / "b.json")
    meta = doc["_run_meta"]
    assert meta["agentsparse"] == "0.2.0.dev0+aaaaaaa"
    assert meta["agentsparse_at_end"] == "0.2.0.dev0+bbbbbbb.dirty"
    assert meta["torch_model_injector_commit"] == "0000000"
    assert json.loads((tmp_path / "b.json").read_text())["_run_meta"]["agentsparse_at_end"] \
        == "0.2.0.dev0+bbbbbbb.dirty"


def test_a_document_names_the_policy_code_it_loaded(fake, tmp_path, monkeypatch) -> None:
    """The policy, the engine glue and the frame golden load through
    ``--policy-path``, which can name another checkout or a copy: the document names the
    code imported from each path (sha256 of its files, commit, dirty) and the record's
    tools carry it; a file changed during the run shows as ``sha256_at_end``."""
    import hashlib

    from torch_model_injector import policies

    tree = tmp_path / "plugin"
    tree.mkdir()
    src = ("from torch_model_injector.policy import Policy\n\n"
           "class Copied(Policy):\n    name = 'rpinj_copied_policy'\n")
    (tree / "copied.py").write_text(src)
    monkeypatch.setattr(policies, "_loaded_paths", {})
    monkeypatch.setattr(policies, "_path_states", {})
    monkeypatch.setattr(policies, "POLICIES", dict(policies.POLICIES))
    policies.load_policy_path(tree)
    want = hashlib.sha256(b"copied.py\0" + src.encode() + b"\0").hexdigest()
    (tree / "copied.py").write_text(src + "# edited during the run\n")
    doc = _evaluator().run(["tsk"], None, output_path=tmp_path / "b.json")
    (entry,) = doc["_run_meta"]["policy_paths"]
    assert entry["path"] == str(tree.resolve()) and entry["files"] == 1
    assert entry["sha256"] == want and entry["sha256_at_end"] != want
    assert entry["commit"] is None and entry["dirty"] is None  # not a git checkout
    tools = doc["record"]["tools"]
    assert tools["policy_path_sha256"] == want and tools["policy_path_commit"] == ""


def test_a_document_is_not_written_when_its_engine_counts_are_not_the_runs(
        fake, tmp_path, monkeypatch) -> None:
    """The engine totals every layer reports must be the sum
    of the frames the run's layers sent to it (an engine object kept from an earlier run
    counts that run too: 160 frames for 80 sent); such a document is never written."""
    from torch_model_injector.eval.evaluator import engine_count_errors

    def per(totals, sent=(40, 40), rid="e1"):
        return {f"l{i}": {"stats": {"engine_frames": totals, "engine_frames_sent": s,
                                    "engine_run_id": rid}} for i, s in enumerate(sent)}

    assert engine_count_errors(per(80)) == []
    assert engine_count_errors({**per(80), **{"x": {"stats": {}}}}) == []
    (why,) = engine_count_errors(per(160))
    assert "[160] frames counted, 80 sent by the 2 target(s)" in why
    two = {**per(80), **{f"m{k}": v for k, v in per(30, (10, 20), "e2").items()}}
    (why,) = engine_count_errors(two)  # each engine's sums hold, but there are two
    assert "2 engines in one run" in why and "one engine per document" in why
    monkeypatch.setattr(ev_mod, "collect_stats", lambda model: per(160))
    with pytest.raises(RuntimeError, match="not this run's frames"):
        _evaluator().run(["tsk"], None, output_path=tmp_path / "b.json")
    assert not (tmp_path / "b.json").exists()


def test_a_plugin_copied_untracked_into_another_repository_names_no_commit(tmp_path):
    """A plugin tree copied (untracked) into another git repository got
    that repository's HEAD and ``dirty`` false; it is marked untracked, with no commit."""
    import subprocess

    from torch_model_injector.provenance import code_state

    repo = tmp_path / "other"
    repo.mkdir()

    def git(*a):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c",
                        "user.email=t@example.invalid", *a], check=True, capture_output=True)

    git("init", "-q")
    (repo / "README").write_text("x\n")
    git("add", "README")
    git("commit", "-qm", "x")
    tree = repo / "copied_plugin"
    tree.mkdir()
    (tree / "p.py").write_text("X = 1\n")
    st = code_state(tree)
    assert (st["git"], st["commit"], st["dirty"], st["files"]) == ("untracked", None, None, 1)
    git("add", "copied_plugin/p.py")
    git("commit", "-qm", "plugin")
    st = code_state(tree)
    assert st["git"] == "tracked" and st["commit"] and st["dirty"] is False
    (tree / "q.py").write_text("Y = 2\n")  # code the commit does not hold
    assert code_state(tree)["dirty"] is True
    assert code_state(tmp_path / "other" / "README")["git"] == "tracked"
