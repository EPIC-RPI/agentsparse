"""What a newcomer meets in the first hour (checked 2026-11-28 on a fresh clone):
``asp check`` on an account with no site config says what to do next; ``asp new`` without
a template names the repository it comes from; and the ``asp`` commands load without
PyTorch or the model injector, which is installed from its own directory when wanted."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from agentsparse.flow import check, new

ROOT = Path(__file__).resolve().parents[1]


def test_check_on_a_clean_account_says_what_to_do_next(monkeypatch):
    monkeypatch.setattr(check, "_resolve", lambda name: None)
    report = check.run()
    report.update(site_config=None, template=None, template_beside=None)
    text = check.render(report)
    nxt = [ln for ln in text.splitlines() if ln.startswith("next: ")]
    assert any("site.json" in ln and "docs/site-setup.md" in ln for ln in nxt), text
    assert any("agentsparse-hw-template" in ln and "--template" in ln for ln in nxt), text
    assert "separate repository" not in text
    assert any("tool(s) not found" in ln and "verilator" in ln for ln in nxt), text
    # a host that is set up gets no such lines
    ok = {**report, "site_config": "/x/site.json", "template": "/x/template",
          "steps": {"sim_rtl": {"verilator": {"ok": True, "version": "5.0"}}}}
    assert check.next_steps(ok) == []


def test_new_without_a_template_names_where_it_comes_from(monkeypatch, tmp_path):
    monkeypatch.setattr(new, "load_site", lambda: {})
    monkeypatch.setattr(new, "beside", lambda: tmp_path / "agentsparse-hw-template")
    with pytest.raises(new.NewError, match="agentsparse-hw-template") as e:
        new.template_dir(None)
    assert "--template DIR" in str(e.value) and "docs/site-setup.md" in str(e.value)
    # in the public repository the template is a directory of it, not one to clone apart
    assert "separate repository" not in str(e.value)



def test_new_finds_the_template_beside_the_framework_after_the_flag_and_the_site(
        monkeypatch, tmp_path):
    """A stranger who cloned the template beside the framework (or the one repository that
    holds both) still had to write a site file or type --template."""
    assert new.beside() == check.package_dir().parent / "agentsparse-hw-template"
    near, site, flag = (tmp_path / n / "agentsparse-hw-template" for n in ("a", "b", "c"))
    for t in (near, site, flag):
        t.mkdir(parents=True)
        (t / "template.toml").write_text("")
    monkeypatch.setattr(new, "beside", lambda: near)
    monkeypatch.setattr(new, "load_site", lambda: {})
    assert new.template_source(None) == (near, "the checkout beside the framework")
    monkeypatch.setattr(new, "load_site", lambda: {"template": str(site)})
    assert new.template_source(None) == (site, "the site config's template")
    assert new.template_source(flag) == (flag, "--template")
    # asp check names it and asks for nothing more
    monkeypatch.setattr(check, "load_site", lambda: {})
    monkeypatch.setattr(check, "_resolve", lambda name: None)
    report = check.run()
    assert report["template_beside"] == str(near)
    text = check.render(report)
    assert f"template: {near} (beside the framework" in text
    assert not any("asp new needs the study template" in n for n in check.next_steps(report))


BLOCK = textwrap.dedent("""
    import importlib.abc, sys
    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("torch", "torch_model_injector", "tmi"):
                raise ImportError(f"blocked for the test: {name}")
            return None
    sys.meta_path.insert(0, Block())
    from agentsparse import cli
    names = sorted(cli.build_parser()._subparsers._group_actions[0].choices)
    for n in names:
        try:
            cli.main([n, "--help"])
        except SystemExit:
            pass
    print("COMMANDS", len(names))
""")


def test_every_asp_command_loads_without_torch_or_the_injector(tmp_path):
    """torch-model-injector (and with it PyTorch) is only for model evaluation and the
    injector's golden tests: every command's --help, which imports what the command
    registers, runs with both blocked."""
    r = subprocess.run([sys.executable, "-c", BLOCK], capture_output=True, text=True,
                       cwd=tmp_path, timeout=300,
                       env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin",
                            "HOME": str(tmp_path)})
    assert r.returncode == 0 and "blocked for the test" not in r.stderr, r.stderr[-2000:]
    assert "COMMANDS" in r.stdout
    text = (ROOT / "pyproject.toml").read_text()
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert "torch-model-injector" not in deps
    # nor an extra: no package index serves that name, and anyone could register it
    import tomllib

    extras = tomllib.loads(text)["project"].get("optional-dependencies", {})
    assert not any("torch-model-injector" in r or "torch_model_injector" in r
                   for reqs in extras.values() for r in reqs), extras


def test_floorplan_messages_name_no_private_link():
    """The solve's warnings named links a reader cannot see ("link 4", "the toy link"); they
    now describe them (since 2026-11-28)."""
    from agentsparse.floorplan import solve

    fp = {"bundles": {"1-2": [["comp_0", 1024]]},
          "half_boundary_wires": {"0-1L": 8000}, "half_boundary_capacity": {"0-1L": 8640}}
    text = " ".join(solve.bundle_warnings(fp) + solve.sll_warnings(fp))
    assert "comp_0 1,024" in text and "one that missed it" in text
    for word in ("link 4", "toy", "note 6", "note 7"):
        assert word not in text


def test_check_names_the_imported_checkout_and_a_template_not_beside_it(tmp_path):
    """2026-11-29 (a fresh-user study): asp ran another checkout than the one cloned, and
    asp check printed the site's template with no word that it was not beside it."""
    pkg = tmp_path / "mine" / "agentsparse"
    (tmp_path / "mine" / "agentsparse-hw-template").mkdir(parents=True)
    (tmp_path / "mine" / "agentsparse-hw-template" / "template.toml").write_text("")
    pkg.mkdir()
    assert check.template_apart(str(tmp_path / "mine" / "agentsparse-hw-template"), pkg) == ""
    why = check.template_apart(str(tmp_path / "site" / "agentsparse-hw-template"), pkg)
    assert "not beside" in why and "asp new --template" in why
    assert check.template_apart(None, pkg) == ""
    text = check.render(check.run())
    assert text.startswith("agentsparse: ") and str(check.package_dir()) in text


NO_INJECTOR = textwrap.dedent("""
    import sys
    sys.meta_path[:] = [f for f in sys.meta_path
                        if "torch_model_injector" not in repr(f)]  # an editable install's
    import importlib.util
    from agentsparse.bridge import injector
    injector.candidates = lambda: []  # no checkout beside this one either
    assert importlib.util.find_spec("torch_model_injector") is None
    from agentsparse import cli
    sys.exit(cli.main(["replay", "eval", "--cell", "add_exact", "-m", "tiny", "--dry-run"]))
""")


def test_replay_eval_without_the_injector_says_so_in_one_line(tmp_path):
    """The injector is optional; asp replay eval without it printed a 20-line traceback
    before its message. Now the message alone, exit 2."""
    r = subprocess.run([sys.executable, "-c", NO_INJECTOR], capture_output=True, text=True,
                       cwd=tmp_path, timeout=300,
                       env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin",
                            "HOME": str(tmp_path)})
    assert r.returncode == 2, (r.stdout, r.stderr[-2000:])
    assert "Traceback" not in r.stderr and "Traceback" not in r.stdout
    assert "the injector (torch_model_injector) is not importable" in r.stdout


def test_asp_version_prints_the_package_version(capsys):
    from agentsparse import __version__, cli

    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f"asp {__version__}"
