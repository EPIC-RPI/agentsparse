import json
import subprocess
import sys

import pytest

from agentsparse import cli, results


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # `asp -C` chdirs the process; monkeypatch restores it


def make_study(root, name="demo", visibility="open"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "study.toml").write_text(
        f'[study]\nname = "{name}"\ntop = "demo_top"\nvisibility = "{visibility}"\n'
    )
    return root


def add(root, **kw):
    kw.setdefault("link", "cost")
    kw.setdefault("tier", "synth_fpga")
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def populate(root):
    add(root, metrics={"lut": 120}, params={"K": 8}, variant="a")
    add(root, metrics={"lut": 100}, params={"K": 8}, variant="a", tier="route_fpga")
    add(root, metrics={"lut": 400}, params={"K": 32}, variant="a")
    add(root, metrics={"lut": 50}, params={"K": 8}, role="baseline", unit="pass_through")


def test_help_lists_subcommands():
    out = subprocess.run(
        [sys.executable, "-m", "agentsparse.cli", "results", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for name in ("table", "vs-baseline", "fidelity", "validate", "export"):
        assert name in out


def test_table_filters(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    populate(root)
    assert (
        cli.main(
            [
                "-C",
                str(root),
                "results",
                "table",
                "--tier",
                "synth_fpga",
                "--where",
                "K=8",
                "--columns",
                "unit,variant,K,lut",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "| unit | variant | K | lut |"
    assert sorted(lines[2:]) == ["| demo_top | a | 8 | 120 |", "| pass_through |  | 8 | 50 |"]
    assert (
        cli.main(["results", "table", "--records", str(root), "--json", "--role", "baseline"]) == 0
    )
    assert len(json.loads(capsys.readouterr().out)) == 1


def test_vs_baseline_cli(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    populate(root)
    assert (
        cli.main(
            [
                "results",
                "vs-baseline",
                "--records",
                str(root),
                "--metric",
                "lut",
                "--tier",
                "synth_fpga",
                "--json",
            ]
        )
        == 0
    )
    rows = {r["params"]["K"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows[8]["ratio"] == 2.4 and rows[32]["baseline"] is None


def test_fidelity_across_skips_private(tmp_path, capsys):
    a = make_study(tmp_path / "a", name="a")
    b = make_study(tmp_path / "b", name="b")
    p = make_study(tmp_path / "p", name="p", visibility="private")
    populate(a)
    add(b, metrics={"lut": 90}, params={"K": 4})
    add(b, metrics={"lut": 100}, params={"K": 4}, tier="route_fpga")
    add(p, metrics={"lut": 300}, params={"K": 4})
    add(p, metrics={"lut": 100}, params={"K": 4}, tier="route_fpga")
    argv = [
        "-C",
        str(a),
        "results",
        "fidelity",
        "--metric",
        "lut",
        "--low",
        "synth_fpga",
        "--high",
        "route_fpga",
        "--across",
        str(b),
        "--across",
        str(p),
        "--json",
    ]
    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert sorted(r["study"] for r in out["rows"]) == ["a", "b"]
    assert out["n"] == 2 and "skipped private study" in captured.err
    assert cli.main([*argv, "--allow-private"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 3


def test_validate_cli(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    populate(root)
    assert cli.main(["-C", str(root), "results", "validate"]) == 0
    assert "4/4 records valid" in capsys.readouterr().out
    path = results.records_path(root)
    rec = json.loads(path.read_text().splitlines()[0])
    rec["tier"] = "guess"
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n" + '{"truncated"\n')
    assert cli.main(["-C", str(root), "results", "validate"]) == 1
    out = capsys.readouterr().out
    assert "records.jsonl:5: tier must be one of" in out and ":6: not JSON" in out
    assert "4/6 records valid" in out


def test_export_refuses_private(tmp_path, capsys):
    p = make_study(tmp_path / "p", name="p", visibility="private")
    add(p, metrics={"lut": 1})
    out = tmp_path / "export.jsonl"
    assert cli.main(["-C", str(p), "results", "export", "--out", str(out)]) == 1
    assert "refusing" in capsys.readouterr().err and not out.exists()
    assert cli.main(["-C", str(p), "results", "export", "--out", str(out), "--allow-private"]) == 0
    assert len(results.load(out)) == 1
    o = make_study(tmp_path / "o", name="o")
    populate(o)
    assert cli.main(["-C", str(o), "results", "export", "--out", str(out),
                     "--overwrite"]) == 0  # out exists
    assert len(results.load(out)) == 4


def test_outside_a_study_is_a_usage_error(tmp_path, capsys):
    assert cli.main(["-C", str(tmp_path), "results", "table"]) == 2
    assert "no study.toml" in capsys.readouterr().err
