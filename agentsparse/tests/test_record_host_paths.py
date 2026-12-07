"""A record names files, not whose machine they are on (``docs/contracts/results.md``,
"Host paths"): artifact paths inside the study are relative to it, paths under the home
directory start ``~``, the login name in any other path is ``<user>``, and the machine's
host names are ``<host>``, in the artifacts, the note and every tool string.

Before: ``results.record`` wrote ``artifacts`` as given (``str(a)``), so every harness that
passed an absolute build or capture path stamped the host's directories, user name
included, into a tracked ``records.jsonl``.
"""

from __future__ import annotations

import getpass
import json
from pathlib import Path

import pytest

from agentsparse.results import records as rec_mod


def _study(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "hp"\nvisibility = "open"\n'
                                     'flavor = "rtl"\ntop = "hp_top"\n')
    return root


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home" / "someone"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    assert Path.home() == home
    return home


def _hosts() -> list[str]:
    import socket

    names = {socket.getfqdn(), socket.gethostname()}
    names |= {n.split(".")[0] for n in names}
    return sorted((n for n in names if n and len(n) >= 3 and not n.startswith("localhost")),
                  key=len, reverse=True)


def test_a_record_made_in_a_temp_study_carries_no_host_path(tmp_path, fake_home):
    study = _study(tmp_path / "study")
    login = getpass.getuser()
    host = (_hosts() or ["no-host-name"])[0]
    outside = f"/data/{login}/AgentSparse/caps/u8/L31_c001.npz"
    rec = rec_mod.record(
        study, link="function", tier="sim_rtl", metrics={"bit_exact": True},
        tools={"yosys": f"Yosys 0.40 (built in {fake_home}/conda/envs/eda)",
               "simulator": f"verilator on {host}"},
        artifacts=[study / "build" / "sim" / "results.xml",
                   f"{study}/tb/test_x.py::test_one", str(study),
                   fake_home / "caps" / "a.npz", outside, "record:20261124T000000-abcdef"],
        note=f"imported from {study / 'eval.json'} (copy of {fake_home}/x.json) on {host}")
    assert rec["artifacts"] == [
        "build/sim/results.xml", "tb/test_x.py::test_one", ".", "~/caps/a.npz",
        "/data/<user>/AgentSparse/caps/u8/L31_c001.npz", "record:20261124T000000-abcdef"]
    assert rec["tools"]["yosys"] == "Yosys 0.40 (built in ~/conda/envs/eda)"
    rec_mod.append(study, rec)
    text = (study / "results" / "records.jsonl").read_text()
    assert str(tmp_path) not in text and str(tmp_path.resolve()) not in text
    assert str(fake_home) not in text
    if len(login) >= 3:
        assert login not in text
    for name in _hosts():
        assert name not in text
    (back,) = rec_mod.load(study / "results" / "records.jsonl")
    assert back["note"].startswith("imported from eval.json (copy of ~/x.json)")


def test_the_build_directory_elsewhere_is_build(tmp_path, fake_home, monkeypatch):
    """A study whose ``[build] dir`` is on another disk: its build outputs are cited as
    ``build/...``, the name every reader of a record uses for them."""
    study = _study(tmp_path / "study")
    builds = tmp_path / "disk" / "builds"
    with (study / "study.toml").open("a") as f:
        f.write(f'\n[build]\ndir = "{builds}"\n')
    rec = rec_mod.record(study, link="function", tier="sim_rtl",
                         metrics={"bit_exact": True},
                         artifacts=[builds / "sim" / "results.xml"])
    assert rec["artifacts"] == ["build/sim/results.xml"]


def test_paths_outside_a_study_keep_their_place_without_the_login():
    login = getpass.getuser()
    p = f"/data/{login}/runs/{login}-a/x.json"
    assert rec_mod.neutral_path(p) == "/data/<user>/runs/<user>-a/x.json"
    # a longer word that contains the login is not the login
    assert rec_mod.neutral_path(f"/data/{login}x/y") == f"/data/{login}x/y"
    assert rec_mod.neutral_path("results/x.json") == "results/x.json"  # relative: as is
    assert rec_mod.neutral_text("see https://example.org/data/x and a/data/b") == \
        "see https://example.org/data/x and a/data/b"


def test_a_home_path_artifact_still_finds_its_tracked_file(tmp_path, fake_home):
    """Staleness reads a cited file by its tracked path; a ``~/`` artifact (a copy of the
    study under the home directory) is matched by its longest tracked suffix, as the
    absolute path was."""
    from agentsparse.dossier import staleness

    class Tree:
        files = {"hw/rtl/a.sv"}

    art = rec_mod.neutral_path(str(fake_home / "elsewhere" / "hw" / "rtl" / "a.sv"))
    assert art == "~/elsewhere/hw/rtl/a.sv"
    assert staleness._artifact_path(Tree(), tmp_path / "study", art) == "hw/rtl/a.sv"


def test_records_written_by_the_harness_helpers_are_relative(tmp_path, fake_home):
    """The record a foreign run makes inside a study cites its run.json relative to the
    study (unchanged), and one outside any study cites it without the home directory."""
    from agentsparse.results.records import record

    out = fake_home / "runs" / "job"
    rec = record(None, link="behaviour", tier="fpga", metrics={}, study="foreign",
                 visibility="private", unit="k", harness="foreign",
                 artifacts=[out / "run.json"])
    assert rec["artifacts"] == ["~/runs/job/run.json"]
    assert json.dumps(rec).count(str(fake_home)) == 0


# -- generated reports: the dossier's and the audit pack's scrubbers ----------------------


def test_the_report_scrubbers_take_out_the_host_names(tmp_path):
    """Records made before the amendment may carry a host name in a tool string or a note;
    the dossier pages (``scrub_paths``) and the audit pack (``_scrub``) do not repeat it."""
    from agentsparse.dossier import declared
    from agentsparse.results import cli as rcli

    hosts = _hosts()
    if not hosts:
        pytest.skip("this machine has no host name to find")
    text = "ran on " + " and ".join(hosts) + f" in {tmp_path}/study/build"
    for out in (declared.scrub_paths(text, tmp_path / "study"),
                rcli._scrub({"note": text}, tmp_path / "study")["note"]):
        assert all(h not in out for h in hosts) and "<host>" in out, out
    # a longer name that merely contains the host name is another name
    assert rec_mod.without_host_names(f"x{hosts[0]}y") == f"x{hosts[0]}y"


def test_local_path_finds_the_file_again(tmp_path, fake_home):
    study = _study(tmp_path / "study")
    login = getpass.getuser()
    for p in (study / "hw" / "a.sv", fake_home / "caps" / "a.npz",
              Path(f"/data/{login}/runs/x.json")):
        assert rec_mod.local_path(rec_mod.neutral_path(str(p), study), study) == p


# -- review of 2026-11-25: cost, staleness, build directory, more path forms ----------------


def _clear_caches() -> None:
    for name in ("_login", "_host_lookup", "_host_patterns"):
        getattr(getattr(rec_mod, name, None), "cache_clear", lambda: None)()


def test_a_record_looks_the_machine_up_once(tmp_path, fake_home, monkeypatch):
    """The login and host names are read once per process and the study's build directory
    once per record, however many paths the record carries (before: every path and every
    tool string looked all of them up again, ten times slower)."""
    import socket

    from agentsparse import study as study_mod

    study = _study(tmp_path / "study")
    calls = {"fqdn": 0, "user": 0, "build_root": 0}
    real_fqdn, real_build = socket.getfqdn, study_mod.build_root

    def fqdn(*a):
        calls["fqdn"] += 1
        return real_fqdn(*a)

    def build_root(root):
        calls["build_root"] += 1
        return real_build(root)

    def user():
        calls["user"] += 1
        return "someone"

    monkeypatch.setattr(socket, "getfqdn", fqdn)
    monkeypatch.setattr(getpass, "getuser", user)
    monkeypatch.setattr(study_mod, "build_root", build_root)
    _clear_caches()
    try:
        for _ in range(3):
            rec_mod.record(study, link="function", tier="sim_rtl", metrics={"bit_exact": True},
                           tools={f"t{i}": f"/data/someone/t{i}" for i in range(20)},
                           artifacts=[study / f"a{i}.log" for i in range(20)], note="/x/y")
    finally:
        _clear_caches()
    assert calls == {"fqdn": 1, "user": 1, "build_root": 3}


def _git_study(root: Path) -> tuple[Path, str]:
    import subprocess

    _study(root)
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "start"]):
        subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t",
                        *args], check=True, capture_output=True)
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    return root, head


def test_staleness_reads_an_untracked_cited_document_by_its_neutral_path(tmp_path, fake_home):
    """A cited injector document outside the study (under the home directory, or in the
    study's build directory on another disk): its record stores ``~/...`` or
    ``build/...``, and the staleness check still reads the document's law (before: it
    read only an absolute path, so the neutral one was never opened)."""
    from agentsparse.dossier import staleness

    study, head = _git_study(tmp_path / "study")
    builds = tmp_path / "disk" / "builds"
    with (study / "study.toml").open("a") as f:
        f.write(f'\n[build]\ndir = "{builds}"\n')
    doc = {"injector": {"shared_spec": {"law": "div", "content": {
        "quant": {"input": {}, "weight": {}, "law": "div"}}}}}
    for where in (fake_home / "runs" / "doc.json", builds / "eval" / "doc.json"):
        where.parent.mkdir(parents=True)
        where.write_text(json.dumps(doc))
    check = staleness.Checker(study, [])
    rec = {"id": "x", "tier": "eval", "link": "accuracy", "ts": "2026-11-25T00:00:00-05:00"}
    for absolute, stored in ((fake_home / "runs" / "doc.json", "~/runs/doc.json"),
                             (builds / "eval" / "doc.json", "build/eval/doc.json")):
        assert rec_mod.neutral_path(str(absolute), study) == stored
        shared = check._doc(rec, stored, head)
        assert shared is not None and shared["law"] == "div", stored
    check.close()


def test_local_path_undoes_a_build_directory_outside_the_study(tmp_path, fake_home):
    study = _study(tmp_path / "study")
    builds = tmp_path / "disk" / "builds"
    with (study / "study.toml").open("a") as f:
        f.write(f'\n[build]\ndir = "{builds}"\n')
    art = rec_mod.neutral_path(str(builds / "sim" / "results.xml"), study)
    assert art == "build/sim/results.xml"
    assert rec_mod.local_path(art, study) == builds / "sim" / "results.xml"
    # a study whose build directory is its own build/: the same name, inside it
    plain = _study(tmp_path / "plain")
    assert rec_mod.local_path("build/x.log", plain) == plain / "build" / "x.log"


def test_paths_after_a_colon_a_symlinked_home_and_the_hosts_of_the_domain(
        tmp_path, monkeypatch):
    """``PATH=/a:/b`` and ``host:/path`` forms, the resolved form of a home directory that
    is a symlink, and any host of this machine's domain (names made up here)."""
    real = tmp_path / "disk" / "users" / "someone"
    real.mkdir(parents=True)
    link = tmp_path / "home" / "someone"
    link.parent.mkdir()
    link.symlink_to(real)
    monkeypatch.setenv("HOME", str(link))
    ws = "w" + "s"  # built at run time: no site host pattern finds it in this file
    monkeypatch.setattr(rec_mod, "_host_lookup",
                        lambda: ((f"{ws}1.lab.example.org", f"{ws}1"), "lab.example.org"),
                        raising=False)
    _clear_caches()
    try:
        text = (f"PATH=/usr/bin:{link}/env/bin:{real}/tools scp {ws}7.lab.example.org:{real}/f"
                f" . https://{ws}1.lab.example.org/x {ws}1-old and www.example.org stay apart")
        assert rec_mod.neutral_text(text) == (
            "PATH=/usr/bin:~/env/bin:~/tools scp <host>:~/f . https://<host>/x <host>-old "
            "and www.example.org stay apart")
        assert rec_mod.neutral_path(str(real / "a.json")) == "~/a.json"
        assert rec_mod.neutral_text("see https://example.org/data/x and a/data/b") == \
            "see https://example.org/data/x and a/data/b"  # URLs and relative paths: as is
    finally:
        _clear_caches()


def test_the_bridge_identifies_a_document_by_its_home_path(tmp_path, fake_home):
    """``_doc_ids`` expands a record's ``~/`` artifact, so a document imported again from
    under the home directory is the one an earlier record cites (the same file)."""
    from agentsparse.bridge import evidence

    doc = fake_home / "runs" / "eval.json"
    ids = evidence._doc_ids(tmp_path / "study", {"artifacts": ["~/runs/eval.json"]})
    assert str(doc.resolve()) in ids


def test_a_short_login_and_a_word_like_host_are_replaced_only_where_they_name_one(
        monkeypatch, tmp_path):
    """Another user's machine (made up): login ``li``, host ``sim.example.org``. Such
    names are ordinary words too: they are replaced only in a user or host position."""
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    monkeypatch.setattr(rec_mod, "_login", lambda: "li")
    monkeypatch.setattr(rec_mod, "_host_lookup",
                        lambda: (("sim.example.org", "sim"), ""), raising=False)
    _clear_caches()
    try:
        for same in ("</li>", "*.sv", "asparse-hw", "sim seed 1", "a list of li items",
                     "/data/lib/x", "/opt/li/x", "build on sim", "www.example.org"):
            assert rec_mod.neutral_text(same) == same, same
        for given, want in (("/home/li/x", "/home/<user>/x"), ("sim.example.org", "<host>"),
                            ("li@sim:/data/li/x", "<user>@<host>:/data/<user>/x"),
                            ("file:///data/li/x", "file:///data/<user>/x"),
                            ("/tmp/pytest-of-li/pytest-3/x", "/tmp/pytest-of-<user>/pytest-3/x"),
                            ("scp sim:/home/li/f .", "scp <host>:/home/<user>/f .")):
            assert rec_mod.neutral_text(given) == want, given
    finally:
        _clear_caches()


def test_a_file_url_and_user_at_host_with_this_machines_login(fake_home):
    login = getpass.getuser()
    assert rec_mod.neutral_text(f"file:///data/{login}/x and {login}@ws:/tmp/y") == \
        "file:///data/<user>/x and <user>@ws:/tmp/y"
