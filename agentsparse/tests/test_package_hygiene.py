"""The repository names no machine.

Every tracked file, the whole tree (code, the data the package ships, its records and
reports, docs, tests, fixtures, scripts): no absolute home or ``/data`` path, no login
name, no host name of the machine the tests run on, no other host of its DNS domain
(:func:`test_the_tree_names_no_machine`). The only exceptions are :data:`ALLOWED`: made-up
paths that a test or a doc example is about, each listed by file and exact string with
its reason; any other hit in those files still fails.

2026-11-28 (checked on a fresh clone): the package's records, card logs and reports kept home
paths and a host name, exempted until then as run logs; they were neutralised and the
exemption removed, so the check covers the whole tree.

The login and machine names are read from the machine at test time (``getpass``,
``socket``), so the test names none itself.
"""

from __future__ import annotations

import getpass
import importlib.util
import io
import re
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "agentsparse"

# The machinery lives in scripts/release_hygiene.py (one function over a directory, which
# the export runs over the assembled public tree); these are its names, tested here.
_spec = importlib.util.spec_from_file_location("release_hygiene",
                                               ROOT / "scripts" / "release_hygiene.py")
rh = importlib.util.module_from_spec(_spec)
sys.modules["release_hygiene"] = rh
_spec.loader.exec_module(rh)
HOST_DIR, FLAG_DIR, dir_hits, BUILD_FARM = rh.HOST_DIR, rh.FLAG_DIR, rh.dir_hits, rh.BUILD_FARM
ALLOWED, SELF_EXAMPLES, HOSTS_ENV = rh.ALLOWED, rh.SELF_EXAMPLES, rh.HOSTS_ENV
_identity_patterns, site_host_patterns, _texts = (rh._identity_patterns, rh.site_host_patterns,
                                                  rh._texts)


def problems(paths: list[str], root: Path = ROOT, **kw) -> list[str]:
    """:func:`release_hygiene.problems` (the machine and path check)."""
    return rh.problems(paths, root, **kw)


def _tracked(*where: str) -> list[str]:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", *where],
                             capture_output=True, check=True, timeout=60).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode().split("\0") if p]


# The self-tests' made-up machine: its names are built at run time, so no site pattern
# (``ASP_HYGIENE_HOSTS``, the site file's ``hygiene_hosts``) finds them in this file, and
# the self-tests clear both, so the site's patterns never change what they expect
# (2026-11-29).
WS = "w" + "s"
FARM = "fa" + "rm"
FQDN = f"{WS}1.lab.example.net"


def _made_up_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentsparse.hwtools import site as site_mod

    monkeypatch.setattr(getpass, "getuser", lambda: "qzuser")
    monkeypatch.setattr(socket, "getfqdn", lambda *a: FQDN)
    monkeypatch.setattr(socket, "gethostname", lambda: FQDN)
    monkeypatch.delenv(HOSTS_ENV, raising=False)
    monkeypatch.setattr(site_mod, "load_site", lambda: {})


def test_the_tree_names_no_machine():
    """Every tracked file, the package's records and reports included."""
    found = problems(_tracked("."), allowed=ALLOWED)
    assert not found, "\n".join(found[:40])


def test_the_allowlist_is_exact():
    """Each allowed string is still in its file (an exemption never outlives its use), and
    each has a reason."""
    tracked = set(_tracked("."))
    for path, (strings, why) in ALLOWED.items():
        assert path in tracked and why, path
        text = (ROOT / path).read_text()
        assert [s for s in strings if s not in text] == [], path


def test_the_check_finds_what_it_looks_for(tmp_path, monkeypatch):
    """Each form, on a made-up machine (the check reads names at run time)."""
    _made_up_machine(monkeypatch)
    home = "/" + "home"
    lines = ['src = "/data/qzuser/x/probe"',               # 1 login, /data path
             f"p = Path('{home}/someone/env/bin/tmi')",    # 2 a home path
             "fine: /data/<user>/x, ~/data/x, a/data/b, https://example.org/home/x",
             "yosys (GNU /home/conda/feedstock_root/build/bin/c++)",
             f"on {FQDN}",                                # 5 the host
             f"copied from {WS}7.lab.example.net:/x",     # 6 another host of the domain
             f"ran on {WS}1 last night",                  # 7 the short name
             "basetemp /tmp/pytest-of-qzuser/pytest-3",   # 8 the login not as a directory
             f"{WS}10 and x{WS}1 and qzusers are other words"]
    (tmp_path / "f.py").write_text("\n".join(lines) + "\n")
    got = [g.split(":")[1] for g in problems(["f.py"], tmp_path)]
    assert got == ["1", "2", "5", "6", "7", "8"]
    # the tree check: machine names only, a made-up absolute path is fine
    assert [g.split(":")[1] for g in problems(["f.py"], tmp_path, host_dirs=False)] == [
        "1", "5", "6", "7", "8"]


def test_the_injector_cli_is_found_without_a_home_path(tmp_path, monkeypatch):
    """``tmi_command``'s lookup order, each step taken away in turn: ``ASP_TMI``, the
    site's ``tmi``, ``tmi`` beside ``ASP_INJECTOR_PYTHON``, beside the site's
    ``injector_python``, on PATH, in a ``tmi`` environment beside the running one, else the
    bare name; never a path spelled into the code (before: a home-relative conda prefix,
    and ``ASP_INJECTOR_PYTHON`` was not looked at)."""
    import sys

    from agentsparse.harness.replay import accuracy
    from agentsparse.hwtools import site as site_mod

    def tool(*parts: str) -> Path:
        p = tmp_path.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)
        return p

    env_py = tool("envpy", "bin", "python").parent
    site_py = tool("sitepy", "bin", "python").parent
    on_path = tool("onpath", "tmi")
    sibling = tool("envs", "tmi", "bin", "tmi")
    for d in (env_py, site_py):
        tool(d.parent.name, "bin", "tmi")
    (tmp_path / "envs" / "cur").mkdir()
    site = {"tmi": "site-tmi --flag", "injector_python": str(site_py / "python")}
    monkeypatch.setattr(accuracy, "load_site", lambda: site)
    monkeypatch.setattr(site_mod, "load_site", lambda: site)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "envs" / "cur"))
    monkeypatch.setenv("ASP_TMI", "env-tmi -x")
    monkeypatch.setenv("ASP_INJECTOR_PYTHON", str(env_py / "python"))
    monkeypatch.setenv("PATH", str(on_path.parent))
    steps = [(["env-tmi", "-x"], lambda: monkeypatch.delenv("ASP_TMI")),
             (["site-tmi", "--flag"], lambda: site.pop("tmi")),
             ([str(env_py / "tmi")], lambda: monkeypatch.delenv("ASP_INJECTOR_PYTHON")),
             ([str(site_py / "tmi")], lambda: site.pop("injector_python")),
             ([str(on_path)], lambda: monkeypatch.setenv("PATH", str(tmp_path / "none"))),
             ([str(sibling)], lambda: sibling.unlink()),
             (["tmi"], lambda: None)]
    for want, take_away in steps:
        assert accuracy.tmi_command() == want
        take_away()


def test_the_forms_a_review_found_passing_are_caught(tmp_path, monkeypatch):
    """2026-11-28: a path glued to a compiler flag, JSON-escaped, after
    ``file://``, under /root, /scratch, /mnt or /home2; the login in capitals; a binary
    file and a zip member holding the login; another machine of the site by its short
    name. Each was passing; each is found now, and the ordinary forms still pass."""
    _made_up_machine(monkeypatch)
    monkeypatch.setenv(HOSTS_ENV, FARM + r"\d+")
    home = "/" + "home"
    bad = [f"cc -I{home}/collab/include -L/data/x/lib",     # 1 flags
           '{"artifacts": ["\\/home\\/x\\/run.log"]}',    # 2 escaped
           f"see file://{home}/collab/env",                  # 3 file URL
           "HOME=/root/ and /scratch/u/out",                 # 4 /root, /scratch
           "mount /mnt/u and /home2/u",                      # 5 /mnt, /home2
           "built by QZUSER on Monday",                      # 6 the login, capitals
           f"ssh {FARM}12 to read it"]                       # 7 a site host's short name
    fine = ["agentsparse/flow/data/x.json and ~/data/x and a/home/b",
            "https://example.org/home/x and /data/<user>/x",
            f"the {FARM}er and {FARM}s"]
    (tmp_path / "f.txt").write_text("\n".join(bad + fine) + "\n")
    got = [g.split(":")[1] for g in problems(["f.txt"], tmp_path)]
    assert got == ["1", "2", "3", "4", "5", "6", "7"], got
    (tmp_path / "b.bin").write_bytes(b"\x00\x01 built by qzuser \x00")
    assert problems(["b.bin"], tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta.txt", f"from {home}/collab/env\n")
    (tmp_path / "a.npz").write_bytes(buf.getvalue())
    assert any("/home/collab" in g for g in problems(["a.npz"], tmp_path))


def test_the_forms_a_second_review_found_passing_are_caught(tmp_path, monkeypatch):
    """2026-11-28 (found later): a path after ``>``, ``|``, ``@``, ``!`` or ``*``, glued
    to a multi-letter flag, and a gzip file holding the login."""
    import gzip as gz

    _made_up_machine(monkeypatch)
    home = "/" + "home"
    bad = [f"cat>{home}/u/x", f"a|{home}/u", f"mail @{home}/u", f"!{home}/u", f"ls *{home}/u",
           f"cc -isystem{home}/u/inc"]
    (tmp_path / "f.txt").write_text("\n".join(bad) + "\n")
    assert [g.split(":")[1] for g in problems(["f.txt"], tmp_path)] == [
        str(i) for i in range(1, len(bad) + 1)]
    (tmp_path / "l.gz").write_bytes(gz.compress(b"made by qzuser\n"))
    assert problems(["l.gz"], tmp_path)


def test_the_sites_other_machines_are_checked():
    """The other machines of the site are named to the test by the host (``$ASP_HYGIENE_HOSTS``
    or the site file's ``hygiene_hosts``), never by the tree. Without either, the release
    check's stored digests of the site's machine names (scripts/release_hygiene.py,
    ``HASHED["host"]``, tests/test_release_hygiene.py) still cover them, so nothing skips."""
    pats = site_host_patterns()
    assert pats or rh.HASHED["host"]
    for p in pats:
        re.compile(p)  # each is a valid pattern (a comma inside {m,n} does not split it)
    assert all(pat.pattern.endswith("(?![A-Za-z0-9])") for pat, what in _identity_patterns()
               if what == "a host of this site")


def test_a_dot_step_after_the_root_is_caught(tmp_path, monkeypatch):
    """``/home/./u`` names the same directory as ``/home/u``;
    a relative ``./`` path and a dotted file name stay fine."""
    _made_up_machine(monkeypatch)
    home = "/" + "home"
    bad = [f"cd {home}/./u/x", f"cc -I{home}/./u/inc", f"cd {home}/.//./u"]
    fine = ["run ./home/u and a/home/./u", "see .home/x"]
    (tmp_path / "f.txt").write_text("\n".join(bad + fine) + "\n")
    assert [g.split(":")[1] for g in problems(["f.txt"], tmp_path)] == ["1", "2", "3"]


def test_the_forms_a_third_review_found_passing_are_caught(tmp_path, monkeypatch):
    """2026-11-29: a doubled slash, a root in capitals, a URL-encoded
    path, a path after ``#``, ``&`` or ``+``, and a /home/conda path that is not the
    conda-forge build prefix; the self-tests ignore the site's own host patterns."""
    _made_up_machine(monkeypatch)
    assert site_host_patterns() == []
    home = "/" + "home"
    bad = [f"cd {home}//u/x", f"cd {home.upper()}/u", f"url ?p=%2F{home[1:]}%2Fu",
           f"#{home}/u", f"a&{home}/u", f"a+{home}/u", f"{home}/conda/secrets"]
    fine = [f"yosys (GNU {home}/conda/feedstock_root/build/bin/c++)", "%2Fetc%2Fx"]
    (tmp_path / "f.txt").write_text("\n".join(bad + fine) + "\n")
    assert [g.split(":")[1] for g in problems(["f.txt"], tmp_path)] == [
        str(i) for i in range(1, len(bad) + 1)]
