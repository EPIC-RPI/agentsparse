"""``--role baseline`` means one thing in every record-writing command (2026-11-29, a
fresh-user study): with ``study.toml [baseline] params`` the command runs the baseline's
point and records with the candidate point's parameters and the declared variant, as
``asp regress`` and ``asp asic`` do. Before, ``asp prove`` and ``asp mutate`` ran the
candidate's point and labelled it baseline."""

from __future__ import annotations

from test_flow import study  # noqa: F401  (fixture)

from agentsparse import cli
from agentsparse.flow import records

BASELINE = '\n[baseline]\nparams  = {N = 4}\nvariant = "small"\n'


def _with_baseline(root):
    (root / "study.toml").write_text((root / "study.toml").read_text() + BASELINE)


def test_role_point_runs_the_baseline_and_records_the_candidate(study, monkeypatch):  # noqa: F811
    _with_baseline(study)
    monkeypatch.delenv(records.ENV_ROLE, raising=False)
    monkeypatch.delenv(records.ENV_VARIANT, raising=False)
    p = records.role_point(study, {"W": 6})
    assert p.overrides == {"W": 6} and p.as_params is None  # candidate: as given
    monkeypatch.setenv(records.ENV_ROLE, "baseline")
    p = records.role_point(study, {"W": 6})
    assert p.overrides == {"W": 6, "N": 4}
    assert p.as_params == [{"N": 8, "W": 6, "IDX_W": 3}]
    assert p.variant == "small" and "[baseline]" in p.as_note
    assert records.recorder_kw(p)["as_params"] == p.as_params
    monkeypatch.setenv(records.ENV_VARIANT, "other")  # an explicit variant wins
    assert records.role_point(study, {}).variant == "other"


def _capture(monkeypatch, module, name):
    seen = {}

    def fake(*a, **kw):
        seen.update(kw)
        return {"ok": True}
    monkeypatch.setattr(module, name, fake)
    return seen


def test_prove_and_mutate_run_the_baseline_point(study, monkeypatch):  # noqa: F811
    from agentsparse.verify import mutate, prove

    _with_baseline(study)
    monkeypatch.chdir(study)
    monkeypatch.delenv(records.ENV_ROLE, raising=False)
    seen = _capture(monkeypatch, prove, "run")
    assert cli.main(["prove", "unit", "--role", "baseline", "--no-record"]) == 0
    assert seen["overrides"] == {"N": 4}
    seen = _capture(monkeypatch, prove, "run")
    assert cli.main(["prove", "unit", "--role", "baseline"]) == 0
    rec = seen["recorder"]
    assert rec.as_params == [{"N": 8, "W": 4, "IDX_W": 3}] and rec.variant == "small"
    assert rec.params["N"] == 4 and rec.role == "baseline"
    monkeypatch.delenv(records.ENV_ROLE, raising=False)
    seen = _capture(monkeypatch, mutate, "run")
    assert cli.main(["mutate", "--role", "baseline", "--no-record"]) == 0
    assert seen["overrides"] == {"N": 4}
    assert seen["as_point"].as_params == [{"N": 8, "W": 4, "IDX_W": 3}]
    monkeypatch.delenv(records.ENV_ROLE, raising=False)
    seen = _capture(monkeypatch, mutate, "run")
    assert cli.main(["mutate", "--no-record"]) == 0  # the candidate: the point as given
    assert seen["overrides"] == {} and seen["as_point"].as_params is None


def test_the_hint_for_an_unpaired_asic_record_is_the_plain_command(tmp_path):
    """asp next told the user to set the [baseline] values by hand for asp asic, saying
    --role only labelled; asp asic builds the baseline point itself."""
    from test_guide import BRIEF, CONTRACT, _git, make_study

    from agentsparse import guide, results

    root = make_study(tmp_path, brief=BRIEF)
    plan = ("- Q1: cost at `synth_asic`, metrics `area_um2`.\n"
            "- Q2: function at `sim_rtl`, metrics `bit_exact`.\n")
    (root / "contract.md").write_text(
        CONTRACT.split("## 8. Evidence plan")[0].format(status="approved")
        + "## 8. Evidence plan\n" + plan)
    toml = root / "study.toml"
    toml.write_text(toml.read_text() + "\n[baseline]\nparams = {N = 4}\n")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "plan")
    results.append(root, results.record(root, link="cost", tier="synth_asic", estimated=True,
                                        ok=True, metrics={"area_um2": 9.0},
                                        tools={"yosys": "1"}, params={"clk_mhz": 300}))
    cmds = [c for s in guide.steps(guide.read(root, lint=False)) for c in s.commands]
    asic = [c for c in cmds if c.startswith("asp asic --role baseline")]
    assert asic and "--set" not in asic[0] and "only labels" not in asic[0], cmds
