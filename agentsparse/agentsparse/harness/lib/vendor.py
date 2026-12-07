"""The vendored third-party RTL under ``harness/lib/third_party/``: its pin and its check.

``third_party/pin.json`` names, per upstream repository, the URL, the release tag (when
upstream has one), the commit, the licence and every file taken with its SHA-256. A
repository without a release tag is pinned by its bare commit (``"tag": null``): the
commit alone is then the pin, fetched by its hash. The files are copied byte for byte;
nothing in ``third_party/<repo>/`` is edited here (a licence may ask that a modified file
say so, and a cell we change is no longer the cell others have checked).

``python -m agentsparse.harness.lib.vendor verify`` (also ``asp lib verify``) checks the
files on disk against the pin without the network. ``... verify --fetch`` fetches each
repository at its tag (or its commit) into a temporary directory, checks that the tag
still resolves to the pinned commit and that every pinned file is byte-identical
upstream. ``... fetch`` writes the pinned files from upstream into ``third_party/`` (it
refuses when the tag has moved). ``... add <repo> <path>...`` adds files of a pinned
repository; ``... add-repo <repo> --url URL --commit SHA --license SPDX [--tag T]
<path>...`` pins a new one. Both take ``--from CLONE``, a local clone holding the pinned
commit, read through git at that commit (never its working tree), so nothing is fetched.
Nothing of a vendored repository is run: its files are read as data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch

THIRD_PARTY = Path(__file__).parent / "third_party"
PIN = THIRD_PARTY / "pin.json"


def load_pin() -> dict[str, Any]:
    return json.loads(PIN.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_local(pin: dict[str, Any] | None = None) -> list[str]:
    """Problems with the files on disk (missing, changed, or present but unpinned)."""
    pin = pin or load_pin()
    problems: list[str] = []
    for name, repo in pin["repos"].items():
        base = THIRD_PARTY / name
        pinned = set(repo["files"])
        for rel, digest in repo["files"].items():
            path = base / rel
            if not path.is_file():
                problems.append(f"{name}/{rel}: missing")
            elif sha256(path) != digest:
                problems.append(f"{name}/{rel}: differs from the pinned upstream file")
        if base.is_dir():
            for path in sorted(p for p in base.rglob("*") if p.is_file()):
                rel = path.relative_to(base).as_posix()
                if rel not in pinned:
                    problems.append(f"{name}/{rel}: not in the pin (vendored files are "
                                    "upstream copies only)")
    return problems


def _checkout(repo: dict[str, Any], dest: Path, source: str | Path | None = None) -> str:
    """The pinned state of ``repo`` in ``dest``: a shallow clone at its tag, or (no tag)
    the bare commit fetched by its hash. ``source`` (a local clone or another URL) is
    read instead of ``repo["url"]``. Returns the commit checked out."""
    url = str(source or repo["url"])
    if repo.get("tag"):
        launch.git(["-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1",
                    "--branch", repo["tag"], url, str(dest)], timeout=600).check()
    else:
        launch.git(["init", "-q", str(dest)]).check()
        launch.git(["-C", str(dest), "fetch", "-q", "--depth", "1", url, repo["commit"]],
                   timeout=600).check()
        launch.git(["-C", str(dest), "-c", "advice.detachedHead=false", "checkout", "-q",
                    "FETCH_HEAD"]).check()
    return launch.git(["-C", str(dest), "rev-parse", "HEAD"]).check().stdout.strip()


def _pin_name(repo: dict[str, Any]) -> str:
    return f"tag {repo['tag']}" if repo.get("tag") else f"commit {repo['commit']}"


def verify_upstream(pin: dict[str, Any] | None = None, *, write: bool = False,
                    sources: dict[str, str | Path] | None = None) -> list[str]:
    """Problems found against upstream (network). With ``write`` the pinned files are
    copied from upstream into ``third_party/`` when the commit matches. ``sources`` maps
    a repository name to another place to fetch it from (a local clone, in tests)."""
    pin = pin or load_pin()
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, repo in pin["repos"].items():
            dest = Path(tmp) / name
            try:
                commit = _checkout(repo, dest, (sources or {}).get(name))
            except launch.ToolError as exc:
                problems.append(f"{name}: cannot fetch {_pin_name(repo)}: {exc}")
                continue
            if commit != repo["commit"]:
                problems.append(f"{name}: {_pin_name(repo)} now resolves to {commit}, "
                                f"pinned {repo['commit']}")
                continue
            for rel, digest in repo["files"].items():
                src = dest / rel
                if not src.is_file():
                    problems.append(f"{name}/{rel}: not in upstream at {_pin_name(repo)}")
                elif sha256(src) != digest:
                    problems.append(f"{name}/{rel}: upstream differs from the pin")
                elif write:
                    out = THIRD_PARTY / name / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, out)
    return problems


def add_files(name: str, rels: list[str], *, source: str | Path | None = None,
              new: dict[str, Any] | None = None) -> None:
    """Add upstream files of repository ``name`` (at its pinned tag or commit) to the pin.
    ``new``: pin a repository not yet in the pin (``url``, ``commit``, ``license``, and
    ``tag`` or None). ``source``: read the files from this local clone (or URL) instead of
    ``url``; the clone must hold the pinned commit, and files are taken as committed."""
    pin = load_pin()
    if new is not None:
        if name in pin["repos"]:
            raise SystemExit(f"{name}: already pinned (use add)")
        if not re.fullmatch(r"[0-9a-f]{40}", new.get("commit") or ""):
            raise SystemExit(f"{name}: --commit must be a full 40-digit hash")
        pin["repos"][name] = {"url": new["url"], "tag": new.get("tag"),
                              "commit": new["commit"], "license": new["license"],
                              "files": {}}
    if name not in pin["repos"]:
        raise SystemExit(f"{name}: not pinned (use add-repo)")
    repo = pin["repos"][name]
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / name
        try:
            commit = _checkout(repo, dest, source)
        except launch.ToolError as exc:
            raise SystemExit(f"{name}: cannot fetch {_pin_name(repo)} from "
                             f"{source or repo['url']}: {exc}") from exc
        if commit != repo["commit"]:
            raise SystemExit(f"{name}: {_pin_name(repo)} resolves to {commit}, "
                             f"not {repo['commit']}")
        for rel in rels:
            src = dest / rel
            if not src.is_file():
                raise SystemExit(f"{name}/{rel}: not in the repository at {commit}")
            out = THIRD_PARTY / name / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)
            repo["files"][rel] = sha256(src)
    repo["files"] = dict(sorted(repo["files"].items()))
    PIN.write_text(json.dumps(pin, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentsparse.harness.lib.vendor",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="check vendored files against the pin")
    v.add_argument("--fetch", action="store_true", help="also check against upstream "
                   "(network: clones each repository at its tag)")
    sub.add_parser("fetch", help="rewrite the pinned files from upstream")
    a = sub.add_parser("add", help="add upstream files of a pinned repository")
    a.add_argument("repo")
    a.add_argument("paths", nargs="+")
    a.add_argument("--from", dest="source", metavar="CLONE",
                   help="a local clone holding the pinned commit (no fetch)")
    n = sub.add_parser("add-repo", help="pin a new repository (by tag, or by bare commit)")
    n.add_argument("repo", help="directory name under third_party/")
    n.add_argument("paths", nargs="+")
    n.add_argument("--url", required=True, help="upstream URL recorded in the pin")
    n.add_argument("--commit", required=True, help="full commit hash")
    n.add_argument("--tag", help="release tag (omit when upstream has none)")
    n.add_argument("--license", required=True, help="SPDX identifier")
    n.add_argument("--from", dest="source", metavar="CLONE",
                   help="a local clone holding the commit (no fetch)")
    args = ap.parse_args(argv)
    if args.cmd == "add":
        add_files(args.repo, args.paths, source=args.source)
        return 0
    if args.cmd == "add-repo":
        add_files(args.repo, args.paths, source=args.source,
                  new={"url": args.url, "commit": args.commit, "tag": args.tag,
                       "license": args.license})
        return 0
    if args.cmd == "fetch":
        problems = verify_upstream(write=True)
    else:
        problems = verify_local() + (verify_upstream() if args.fetch else [])
    for p in problems:
        print(f"  {p}")
    n = sum(len(r["files"]) for r in load_pin()["repos"].values())
    print(f"{'FAIL' if problems else 'OK'}: {n} pinned files"
          + (f", {len(problems)} problem(s)" if problems else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
