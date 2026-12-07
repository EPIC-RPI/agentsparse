"""``asp project request_pricing`` on stated inputs (a request list, or stated counts with
no record), recorded as ``behaviour`` at tier ``model`` naming ``tools.profile``; and the
memory-model convention accepting that profile in place of ``params.memory``."""

from __future__ import annotations

import json
import random

import pytest

from agentsparse import cli, results
from agentsparse.estimators import hbm_pricing
from agentsparse.project import stated
from agentsparse.results import conventions

STUDY_TOML = """[study]
name = "pages"
visibility = "open"
flavor = "rtl"
top = "op_pages"

[harness]
name = "operator"
baseline = "op_passthrough"
"""


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path / "pages"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY_TOML)
    (root / "model" / "config.py").write_text('PARAMS = {"T": 16}\n')
    monkeypatch.chdir(root)
    return root


def _pages(seed: int, n_pages: int = 24, stride: int = 1056) -> list[list[int]]:
    """A metadata pass and pages of 2 slices at a random choice of pages (the shape of a
    paged-attention fetch: unaligned page strides, so lengths vary)."""
    rng = random.Random(seed)
    reqs = [[(64 << 20) + a, 16] for a in range(0, 8 * 512, 512)]
    for pg in sorted(rng.sample(range(1, 127), n_pages)):
        a = pg * stride
        reqs.append([a - a % 32, -(-(a % 32 + 512) // 32)])
    return reqs


def test_price_list_is_price_port_on_the_list():
    reqs = [tuple(r) for r in _pages(0)]
    prof = hbm_pricing.PROFILES["axi3_hbm_pc_256_banks2"]
    mix: dict[int, int] = {}
    for _, b in reqs:
        mix[b] = mix.get(b, 0) + 1
    local, acts = hbm_pricing.locality_counts(reqs, prof)
    want = hbm_pricing.price_port(sorted((c, b) for b, c in mix.items()), prof,
                                  local_requests=local, bank_activations=acts,
                                  bank_busy=hbm_pricing.bank_busy_cycles(reqs, prof))
    got = stated.price_list(reqs, "axi3_hbm_pc_256_banks2")
    assert got["cycles"] == want["cycles"] and got["requests"] == len(reqs)
    # a profile without banks needs no locality
    assert stated.price_list(reqs, "axi3_hbm_pc_256")["cycles"] > 0


def test_requests_files_record_behaviour_at_model(study, capsys):
    files = []
    for seed in (0, 1, 2):
        f = study / "model" / f"req_s{seed}.json"
        f.write_text(json.dumps(_pages(seed)))
        files += ["--requests", str(f)]
    assert cli.main(["project", "request_pricing", *files, "--set",
                     "profile=axi3_hbm_pc_256_banks2", "--param", "T=16", "--param",
                     "BITS=4", "--variant", "page-read", "--workload", "seeds 0-2"]) == 0
    assert "behaviour at tier model" in capsys.readouterr().out
    rec = results.load(study)[-1]
    assert (rec["link"], rec["tier"], rec["estimated"], rec["role"]) == (
        "behaviour", "model", True, "candidate")
    assert rec["tools"] == {"estimator": "hbm_pricing", "profile": "axi3_hbm_pc_256_banks2"}
    assert "memory" not in rec["params"] and rec["params"] == {"T": 16, "BITS": 4}
    assert rec["artifacts"] == [f"model/req_s{s}.json" for s in (0, 1, 2)]
    got = [stated.price_list([tuple(r) for r in _pages(s)], "axi3_hbm_pc_256_banks2")
           for s in (0, 1, 2)]
    cyc = sum(g["cycles"] for g in got) / 3
    beats = sum(g["beats"] for g in got) / 3
    assert rec["metrics"]["cycles"]["value"] == cyc
    assert rec["metrics"]["port_efficiency"]["value"] == beats / cyc
    assert rec["metrics"]["bytes_read"]["value"] == beats * 32
    # the baseline's list at the candidate's params pairs with it
    base = study / "model" / "dense.json"
    base.write_text(json.dumps([[a * 512, 16] for a in range(260)]))
    assert cli.main(["project", "request_pricing", "--requests", str(base), "--set",
                     "profile=axi3_hbm_pc_256_banks2", "--param", "T=16", "--param",
                     "BITS=4", "--role", "baseline", "--workload", "seeds 0-2"]) == 0
    pair = results.vs_baseline(results.load(study), "cycles", tier="model")
    assert pair[0]["baseline"] is not None and pair[0]["ratio"] < 1


def test_stated_counts_with_no_record_are_priced_at_model(study, capsys):
    assert cli.main(["project", "request_pricing", "--set", "requests=3", "--set",
                     "beats_per_request=11", "--param", "T=16"]) == 0
    out = capsys.readouterr().out
    assert "skipped" not in out
    rec = results.load(study)[-1]
    assert (rec["link"], rec["tier"]) == ("behaviour", "model")
    assert rec["metrics"]["assumed_requests"]["value"] == 3.0
    assert rec["metrics"]["assumed_beats_per_request"]["value"] == 11.0
    assert rec["metrics"]["cycles"]["value"] > 0 and rec["tools"]["profile"] == "axi3_hbm_pc_256"


def test_bad_request_list_is_refused(study, capsys):
    bad = study / "bad.json"
    bad.write_text(json.dumps([[0, 0]]))
    assert cli.main(["project", "request_pricing", "--requests", str(bad)]) == 2
    assert "beats > 0" in capsys.readouterr().err
    assert not (study / "results" / "records.jsonl").exists()


def test_model_record_may_name_its_profile_instead_of_memory():
    rec = {"harness": "operator", "link": "behaviour", "tier": "model", "params": {"T": 16},
           "tools": {"estimator": "hbm_pricing", "profile": "axi3_hbm_pc_256_banks2"},
           "metrics": {}}
    assert conventions.on_memory_model(rec) and conventions.problems(rec) == []
    no_profile = {**rec, "tools": {"estimator": "hbm_pricing"}}
    assert any("tools.profile instead" in p for p in conventions.problems(no_profile))
    sim = {**rec, "tier": "sim_rtl"}  # a simulation still names its preset
    assert any("params.memory" in p for p in conventions.problems(sim))
