"""``tmi sweep``: lanes, resume, a summary line per spec, a dead lane named."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from torch_model_injector import cli, sweep

# A stand-in lane: writes a complete document per --label and prints the result line,
# dying (exit 3) on a spec whose file contains "die".
FAKE_LANE = r"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index("--output-dir") + 1])
runs = [("baseline", None)] if "--baseline" in args else []
runs += [(args[i + 3], Path(args[i + 1][1:])) for i, a in enumerate(args) if a == "--spec"]
for label, spec in runs:
    if spec is not None and "die" in spec.read_text():
        print("Traceback: boom", flush=True)
        sys.exit(3)
    (out / f"{label}.json").write_text(json.dumps({"results": {"t": {}}, "record": {}}))
    print(f"result {label}: t/word_perplexity 1.5", flush=True)
"""


@pytest.fixture
def fake_lanes(monkeypatch, tmp_path):
    script = tmp_path / "fake_lane.py"
    script.write_text(FAKE_LANE)

    def command(lane, out, eval_args, policy_paths):
        cmd = [sys.executable, str(script), "--output-dir", str(out)]
        if lane.baseline:
            cmd.append("--baseline")
        for p in lane.specs:
            cmd += ["--spec", f"@{p}", "--label", p.stem]
        return cmd

    monkeypatch.setattr(sweep, "lane_command", command)
    return tmp_path


def _specs(d: Path, names: dict[str, str]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for n, body in names.items():
        (d / f"{n}.json").write_text(body)
    return d


SPEC = json.dumps({"policy": "identity_attention"})


def test_plan_deals_round_robin_and_skips_complete_documents(tmp_path) -> None:
    specs = _specs(tmp_path / "specs", {f"s{i}": SPEC for i in range(5)})
    out = tmp_path / "out"
    out.mkdir()
    (out / "s1.json").write_text(json.dumps({"results": {}, "record": {}}))
    (out / "s2.json").write_text('{"results": {')  # cut short: run again
    lanes, skipped = sweep.plan(specs, out, 2, baseline=True)
    assert skipped == ["s1"]
    assert [lane.names for lane in lanes] == [["baseline", "s0", "s3"], ["s2", "s4"]]
    with pytest.raises(ValueError):
        sweep.plan(specs, out, 0, baseline=False)


def test_lane_command_is_one_eval_per_lane(tmp_path) -> None:
    specs = _specs(tmp_path / "specs", {"a": SPEC, "b": SPEC})
    lanes, _ = sweep.plan(specs, tmp_path / "out", 1, baseline=True)
    cmd = sweep.lane_command(lanes[0], tmp_path / "out", ["-m", "M", "-t", "T"], ["pol/"])
    assert cmd[1:4] == ["-m", "torch_model_injector.cli", "eval"]
    assert cmd.count("eval") == 1 and "--baseline" in cmd
    assert cmd[cmd.index("--label") + 1] == "a" and cmd[-1] == "b"
    assert cmd[cmd.index("--policy-path"):][:2] == ["--policy-path", "pol/"]


def test_sweep_runs_lanes_resumes_and_names_a_dead_lane(fake_lanes, capsys) -> None:
    specs = _specs(fake_lanes / "specs", {"a": SPEC, "b": SPEC, "c": SPEC})
    out = fake_lanes / "out"
    rep = sweep.run(specs, out, lanes=2, eval_args=[], baseline=True)
    lines = capsys.readouterr().out.splitlines()
    assert rep["failed"] == [] and sorted(rep["finished"]) == ["a", "b", "baseline", "c"]
    assert sum(" finished " in x and "word_perplexity 1.5" in x for x in lines) == 4
    assert (out / "logs" / "lane0.log").is_file()
    # resume: nothing left
    rep = sweep.run(specs, out, lanes=2, eval_args=[], baseline=True)
    assert rep["finished"] == [] and len(rep["skipped"]) == 4
    # a lane that dies on its second spec: named, the other lane finishes, exit 1 from cli
    _specs(specs, {"d": SPEC, "e": json.dumps({"policy": "identity_attention", "x": "die"}),
                   "f": SPEC})
    rep = sweep.run(specs, out, lanes=2, eval_args=[])
    assert rep["failed"][0]["spec"] == "e" and rep["failed"][0]["returncode"] == 3
    assert "f" in rep["finished"] and complete_names(out) >= {"d", "f"}
    err = capsys.readouterr().out
    assert "error: sweep lane" in err and "while running e" in err


def complete_names(out: Path) -> set[str]:
    return {p.stem for p in out.glob("*.json") if sweep.complete(p)}


def test_cli_refuses_bad_specs_and_owned_flags_before_any_lane(tmp_path, capsys) -> None:
    specs = _specs(tmp_path / "specs", {"a": SPEC, "bad": '{"policy": "no_such_policy"}'})
    with pytest.raises(SystemExit) as e:
        cli.main(["sweep", str(specs), "--out", str(tmp_path / "o"), "--", "-m", "M",
                  "-t", "T"])
    assert e.value.code == 1 and "bad.json" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["sweep", str(specs), "--out", str(tmp_path / "o"), "--", "-m", "M",
                  "-t", "T", "--output-dir", "x"])
    assert "sets --output-dir itself" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


@pytest.mark.network
def test_two_lanes_on_the_tiny_model(tmp_path, capsys) -> None:
    pytest.importorskip("lm_eval")
    specs = _specs(tmp_path / "specs", {"ident": SPEC,
                                        "btk": json.dumps({"policy": "block_topk_attention",
                                                           "config": {"blocks": 2}})})
    out = tmp_path / "out"
    args = ["-m", "hf-internal-testing/tiny-random-LlamaForCausalLM", "-t", "lambada_openai",
            "--limit", "1", "--device", "cpu", "--dtype", "float32", "--batch-size", "1"]
    try:
        cli.main(["sweep", str(specs), "--out", str(out), "--lanes", "2", "--", *args])
    except SystemExit as e:
        log = "".join(p.read_text() for p in (out / "logs").glob("*.log"))
        if "Connection" in log or "offline" in log.lower():
            pytest.skip("cannot reach lm-eval task data")
        raise AssertionError(log[-3000:]) from e
    assert complete_names(out) == {"ident", "btk"}
    doc = json.loads((out / "btk.json").read_text())
    assert doc["label"] == "btk" and "transfer_ratio" in doc["record"]["metrics"]
    assert "2 finished, 0 skipped" in capsys.readouterr().out
