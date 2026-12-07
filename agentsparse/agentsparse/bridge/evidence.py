"""``asp results import``: injector result documents into study records.

Each document from ``tmi eval`` carries a ``record`` block (``link: accuracy``,
``tier: eval``, metrics, params, workload, tools, artifacts, note). Importing fills the
study fields (study, visibility, unit, harness), a fresh id and timestamp, and the study's
source commit, then validates and appends it, so the accuracy of a design sits next to
its cost in one table. Names are aligned with the study's: a block parameter that matches
a ``config.PARAMS`` name case-insensitively takes the study's spelling (the policy's ``k``
becomes ``K``), and a metric name is lowered to the contract's snake case.

A document without a ``record`` block is refused, never guessed from. Importing the same
document twice appends nothing the second time (same variant, workload, params, metric
values and document: its copy, its path or its SHA-256); the entry names the active
record(s) it matches (``matches``), so a record that should be replaced can be retracted
first (``asp results retract``). A directory imports every ``*.json`` under it that has a
record block (others are listed as ``skipped``), so ``asp results import DIR`` after a
sweep is safe to repeat.

Provenance of the producing code: the record's ``source`` is the study's commit **the
document names** (``_run_meta.study_commit``, with ``_run_meta.study_dirty`` or a
``+dirty`` suffix: the commit the evaluation ran against), never the commit the study is
at when the import runs (amended 2026-11-25: a document from 2020
imported after a later model commit read as fresh evidence of that commit). A document
that names no study commit is recorded with ``source.commit`` and ``source.dirty``
``null`` (staleness reads it as unknown, not fresh) and ``tools.study_source =
unknown``; so is one whose commit cannot be shown to be this study's
(:func:`foreign_source`: not a commit of this repository, or another study's directory
of it by ``_run_meta.study_path``), with ``tools.study_commit_refused`` and the note
saying why; the study's commit and dirtiness at the import are in
``tools.imported_at_commit`` / ``tools.imported_at_dirty`` either way. An engine record
whose unit study matched the bitstream takes the unit study's commit (below).
``tools.injector_commit`` is the injector's commit as the document's
``_run_meta.torch_model_injector_commit`` gives it, and ``tools.injector_dirty`` (``true``
/ ``false``) its dirty flag when the document has one (``_run_meta
.torch_model_injector_dirty``, or a ``+dirty`` suffix on the commit). ``asp next`` lists a
record whose injector tree was dirty with the dirty records.

Artifacts: a document outside the study is **copied** into
``results/imported/<stem>-<sha8>.json`` (byte for byte; the name carries the first eight
hex digits of its SHA-256, so two documents of one name never collide and a re-import
writes the same file) and the record cites the copy, relative to the study root, with
``tools.document_sha256``. A document inside the study is cited where it is. Paths the
injector's block names outside the study are kept in the note, never as artifacts.

Engine runs: a document whose policy ran its frames on a unit through the operator
runtime (``engine={"backend": "card" | "fastsim" | "sim"}``) also yields the records of
:mod:`agentsparse.bridge.engine_run` (the run at the backend's tier with the engine's
counters and the identity of what ran, and the dense-mode pairing of ``dense_layers``),
unless it carries them itself (blocks with ``tools.engine_run``). A baseline record among
them takes the study's ``[baseline] variant`` when it declares one, else no variant. Their
``source.commit`` is the commit of the unit study that ran when this study's repository has
it (and, on the card, the unit study matched the bitstream), so their staleness follows the
RTL that ran; ``tools.unit_matches_study`` says whether this study holds that unit.

Pairing an accuracy baseline: a baseline document with ``params: {}`` (the dense model)
pairs with nothing, since ``vs_baseline`` pairs on params. With ``pair_on="workload"``
(``--pair-on workload``) it is recorded once per candidate point of the same link, tier
and workload (in the study or in the same import), with that candidate's params, as the
results contract asks of a baseline ("the same job through the reference unit").
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import shutil
from pathlib import Path
from typing import Any

from .errors import BridgeError

BLOCK_FIELDS = ("link", "tier", "metrics")
IMPORTED = "results/imported"  # where documents from outside the study are copied
PAIR_ON = ("workload",)


def _study_params(root: Path) -> list[str]:
    try:
        from agentsparse.flow import params as flow_params

        return list(flow_params.base(root))
    except (ImportError, OSError, ValueError, SyntaxError):
        return []


def _metric_name(name: str) -> str:
    out = re.sub(r"[^a-z0-9_]", "_", name.lower()).strip("_")
    return out if re.match(r"^[a-z]", out) else f"m_{out}"


def _rel(root: Path, p: str | Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(Path(p).resolve())


def _metric_num(metrics: dict[str, Any], name: str) -> float | int | None:
    v = metrics.get(name)
    if isinstance(v, dict):
        v = v.get("value")
    elif isinstance(v, list | tuple) and len(v) == 2:
        v = v[0]
    if isinstance(v, int | float) and not isinstance(v, bool):
        return v
    return None


def _block_has_mismatch(block: dict[str, Any]) -> bool:
    if block.get("ok") is False:
        return True
    m = block.get("metrics") or {}
    if any((_metric_num(m, k) or 0) > 0
           for k in ("mismatches", "words_mismatched", "check_mismatches")):
        return True
    be = m.get("bit_exact")
    if isinstance(be, dict):
        be = be.get("value")
    return be is False


def _doc_has_mismatch(doc: dict[str, Any], blocks: list[dict[str, Any]]) -> bool:
    if any(_block_has_mismatch(b) for b in blocks):
        return True
    from . import engine_run

    if engine_run.engine_spec(doc) is not None and any(
            (engine_run.counters(doc).get(k) or 0) > 0
            for k in ("mismatches", "dense_mismatches")):
        return True
    totals = (
        ((doc.get("injector") or {}).get("shared_spec") or {}).get("backend") or {}
    ).get("totals") or {}
    return bool((totals.get("mismatches") or 0) > 0 or (totals.get("words_mismatched") or 0) > 0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_path(root: Path, path: Path, sha: str) -> Path:
    """Where a document is cited from: itself when it lies inside the study, else its copy
    ``results/imported/<stem>-<sha8>.json``."""
    try:
        path.resolve().relative_to(root.resolve())
        return path.resolve()
    except ValueError:
        return root.resolve() / IMPORTED / f"{path.stem}-{sha[:8]}{path.suffix or '.json'}"


def injector_provenance(doc: dict[str, Any]) -> dict[str, str]:
    """``tools`` entries naming the injector checkout that produced a result document:
    ``injector_commit`` and, when the document says, ``injector_dirty``."""
    meta = doc.get("_run_meta") if isinstance(doc, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    commit = meta.get("torch_model_injector_commit")
    out: dict[str, str] = {}
    dirty: bool | None = None
    if isinstance(commit, str) and commit:
        if commit.endswith("+dirty"):
            commit, dirty = commit[: -len("+dirty")], True
        out["injector_commit"] = commit
    flag = meta.get("torch_model_injector_dirty")
    if isinstance(flag, bool):
        dirty = flag or bool(dirty)
    end = meta.get("torch_model_injector_commit_at_end")
    if isinstance(end, str) and end and commit and end.split("+")[0] != commit:
        out["injector_commit_at_end"] = end
    if dirty is not None:
        out["injector_dirty"] = "true" if dirty else "false"
    # the hardware framework of the run (its runtime, the engine's card session): a pin
    # judges the record by it, not by the framework importing it (results.records.ran_on)
    fw, fw_end = meta.get("agentsparse"), meta.get("agentsparse_at_end")
    if isinstance(fw, str) and fw:
        out["framework_ran"] = fw
        if isinstance(fw_end, str) and fw_end and fw_end != fw:
            out["framework_ran_at_end"] = fw_end
    return out


def study_source(doc: dict[str, Any]) -> dict[str, Any] | None:
    """The study commit a result document names as the one its evaluation ran against
    (module docstring, "Provenance"): ``{"commit", "dirty"}`` (``dirty`` ``None`` when the
    document does not say), or ``None`` when it names none."""
    meta = doc.get("_run_meta") if isinstance(doc, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    commit = meta.get("study_commit")
    if not isinstance(commit, str) or not commit.strip():
        return None
    commit = commit.strip()
    dirty: bool | None = None
    if commit.endswith("+dirty"):
        commit, dirty = commit[: -len("+dirty")], True
    flag = meta.get("study_dirty")
    if isinstance(flag, bool):  # a "+dirty" suffix and a false flag: dirty wins
        dirty = flag or bool(dirty)
    where = meta.get("study_path")
    return {"commit": commit, "dirty": dirty,
            "path": where.strip() if isinstance(where, str) and where.strip() else None}


def foreign_source(root: Path, ran_at: dict[str, Any] | None) -> str:
    """Why the study commit a document names cannot be shown to be this study's (``""``
    when it can): not a commit of this study's repository (a run of another study, its
    spec taken from there), or, in a repository holding several studies, a commit of this
    repository whose run evaluated another study's directory (``_run_meta.study_path``,
    the injector since 2026-12-02). The record's source then reads unknown, never another
    study's commit as checkable and current (module docstring, "Provenance")."""
    if not ran_at:
        return ""
    from agentsparse.hwtools import launch

    commit = ran_at["commit"]
    p = launch.git(["-C", str(root), "cat-file", "-e", f"{commit}^{{commit}}"], timeout=30)
    if not (p.ran and p.returncode == 0):
        return (f"the document's study commit {commit} is not a commit of this study's "
                "repository (a run of another study, or of a repository this one does not "
                "hold)")
    named = ran_at.get("path")
    if named is None:  # a document before study_path: the repository check only
        return ""
    pre = launch.git(["-C", str(root), "rev-parse", "--show-prefix"], timeout=30)
    if not (pre.ran and pre.returncode == 0):
        return ""
    own = str(pre.stdout).strip().rstrip("/") or "."
    if posixpath.normpath(named) != posixpath.normpath(own):
        return (f"the document's run evaluated the study at {named} of this repository, "
                f"not this one ({own})")
    return ""


def _from_block(root: Path, path: Path, block: dict[str, Any], names: list[str], *,
                force_fail: bool = False, provenance: dict[str, str] | None = None,
                sha: str = "", ran_at: dict[str, Any] | None = None,
                refused: str = "") -> dict[str, Any]:
    from agentsparse import results
    from agentsparse.results.card_identity import simulator_refusal

    missing = [f for f in BLOCK_FIELDS if f not in block]
    if missing:
        raise BridgeError(f"{path}: record block lacks {missing}")
    why = simulator_refusal(str(block["tier"]), block.get("tools") or {})
    if why:
        raise BridgeError(f"{path}: {why}")
    params: dict[str, Any] = {}
    for k, v in (block.get("params") or {}).items():
        key = next((n for n in names if n.lower() == str(k).lower()), str(k))
        params[key] = v
    metrics = {_metric_name(k): (dict(v) if isinstance(v, dict) else v)
               for k, v in block["metrics"].items()
               if not isinstance(v, dict) or v.get("value") is not None}
    has_mm = any((_metric_num(metrics, k) or 0) > 0
                 for k in ("mismatches", "words_mismatched", "check_mismatches"))
    if has_mm and "bit_exact" in metrics:
        metrics["bit_exact"] = {"value": False, "unit": "bool"}
    sha = sha or _sha256(path)
    cited = copy_path(root, path, sha)
    artifacts = [_rel(root, cited)]
    elsewhere: list[str] = []
    for a in (str(a) for a in block.get("artifacts") or []):
        if a.startswith(("record:", "retracts:", "migrates:")):
            artifacts.append(a)
            continue
        ap = Path(a)
        if ap.resolve() == path.resolve() or (not ap.is_absolute()
                                              and path.as_posix().endswith(ap.as_posix())):
            continue  # the document itself: cited as its copy
        inside = (root / a) if not ap.is_absolute() else ap
        if ap.name == "spec.json" and (root / "spec.json").is_file():
            # the shared specification the evaluation ran with: the study's spec.json
            # (results.md, Staleness: an evaluation citing spec.json goes stale with it)
            artifacts.append("spec.json")
            if str(inside.resolve()) != str((root / "spec.json").resolve()):
                elsewhere.append(a)
            continue
        try:
            artifacts.append(str(inside.resolve().relative_to(root.resolve())))
        except ValueError:
            elsewhere.append(a)
        else:
            if not inside.exists():  # a path of the injector's repository, not the study's
                artifacts.pop()
                elsewhere.append(a)
    note = "; ".join(s for s in (block.get("note"), ("injector artifacts: " + ", ".join(
        elsewhere)) if elsewhere else "", f"imported from {path.resolve()}",
        f"study commit not taken: {refused}" if refused else "") if s)
    kw: dict[str, Any] = {k: block[k] for k in ("variant", "role", "estimated", "ok",
                                                "workload", "unit")
                          if block.get(k) is not None}
    if force_fail or _block_has_mismatch(block) or has_mm:
        kw["ok"] = False
    tools = {k: str(v) for k, v in (block.get("tools") or {}).items()}
    tools.update(provenance or {})
    tools["document_sha256"] = sha
    rec = results.record(root, link=block["link"], tier=block["tier"], metrics=metrics,
                         tools=tools, params=params, artifacts=artifacts, note=note, **kw)
    # the study's state now is the import's, not the evaluation's: kept beside, and the
    # source is the commit the document names, else unknown (module docstring)
    now = dict(rec["source"])
    t = rec["tools"]
    t["imported_at_commit"] = str(now.get("commit"))
    t["imported_at_dirty"] = "true" if now.get("dirty") else "false"
    if ran_at is not None:
        rec["source"].update(commit=ran_at["commit"], dirty=ran_at["dirty"])
        t["study_source"] = "document"
        if ran_at["dirty"] is None:  # the document names the commit, not its tree's state
            t["study_dirty"] = "unknown"
    else:
        rec["source"].update(commit=None, dirty=None)
        t["study_source"] = "unknown"
        if refused:
            t["study_commit_refused"] = refused
    _ran_at(root, rec)
    return results.validate(rec)


#: ``unit_matches_bitstream`` when only a library file of the package differs now
PACKAGE_ONLY = "false: package "


def _ran_at(root: Path, rec: dict[str, Any]) -> None:
    """An engine record's ``source`` is the commit of the unit that ran, not the importing
    study's (staleness then follows the RTL that ran): when its unit study's commit is a
    commit of this study's repository and, on the card, the unit study matched the
    bitstream (its files and parameters; a library file that differs in the package now
    does not count). The import commit stays in ``tools.imported_at_commit``."""
    t = rec.get("tools") or {}
    commit = t.get("unit_study_commit")
    if not t.get("engine_run") or not commit:
        return
    # the unit study must be what the bitstream was built from; a library file of the
    # package that differs NOW (``false: package ...``, engine_run.files_match: compared
    # last) is not the unit study's: an import after the library moved on still knows
    # which commit of the study ran
    match = str(t.get("unit_matches_bitstream", "true"))
    if match != "true" and not match.startswith(PACKAGE_ONLY):
        return
    from agentsparse.hwtools import launch

    p = launch.git(["-C", str(root), "cat-file", "-e", f"{commit}^{{commit}}"], timeout=30)
    if not (p.ran and p.returncode == 0):
        return
    src = rec.setdefault("source", {})
    t.setdefault("imported_at_commit", str(src.get("commit")))
    src["commit"] = commit
    src["dirty"] = t.get("unit_study_dirty") == "true"
    t["study_source"] = "unit study"


def records_from_document(root: Path, doc_path: str | Path,
                          names: list[str] | None = None,
                          warnings: list[str] | None = None) -> list[dict[str, Any]]:
    """All study records for one injector result document (not yet appended).
    ``warnings``: receives what the import should say (engine blocks of a document that
    disagree on the unit identity, so the other records carry none)."""
    path = Path(doc_path)
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BridgeError(f"{path}: not a readable JSON document ({exc})") from exc
    raw_blocks: list[dict[str, Any]] = []
    if isinstance(doc, dict):
        recs = doc.get("records")
        if isinstance(recs, list) and recs and all(isinstance(b, dict) for b in recs):
            raw_blocks.extend(recs)
        single = doc.get("record")
        if isinstance(single, dict):
            if not raw_blocks:
                raw_blocks.append(single)
            else:
                raw_blocks.insert(0, single)
    if not raw_blocks:
        raise BridgeError(f"{path}: no 'record' block; only result documents written by "
                          "torch-model-injector with evidence records (bridge.md) "
                          "can be imported; rerun the evaluation with it")
    from . import engine_run

    carried = [b for b in raw_blocks if engine_run.MARK in (b.get("tools") or {})]
    if not carried:
        # the unit identity is read once per document and carried by every record of it
        # (the accuracy record and any other block too: which unit ran, whether it is
        # this study's), not by the engine blocks alone
        ident = engine_run.document_identity(doc, root)
        extra = engine_run.blocks(doc, raw_blocks[0], root, ident=ident)
        base_variant = _baseline_variant(root)
        for b in extra:
            if b.get("role") == "baseline":
                b.pop("variant", None)
                if base_variant:
                    b["variant"] = base_variant
        raw_blocks.extend(extra)
    else:
        # the document carries its engine blocks: each keeps its own identity and gets the
        # match against this study from it; the other blocks take that identity only when
        # every engine block states the same one (two runs in one document do not)
        eng = engine_run.engine_spec(doc) or {}
        for b in carried:
            tools = b.setdefault("tools", {})
            if "unit_matches_study" not in tools:
                own = engine_run.identity_of(b)
                unit = str(own.get("engine_unit") or eng.get("unit") or "op_spa")
                tools["unit_matches_study"], n = engine_run.study_match(root, own, unit)
                tools["unit_study_files_compared"] = str(n)
        seen = {json.dumps({k: v for k, v in engine_run.identity_of(b).items()
                            if k not in engine_run.STUDY_KEYS}, sort_keys=True)
                for b in carried}
        ident = engine_run.identity_of(carried[0]) if len(seen) == 1 else None
        if ident is None and warnings is not None:
            warnings.append(f"{path}: the document's engine blocks name {len(seen)} different "
                            "unit identities (runs of more than one unit or bitstream): its "
                            "other records are given none of them")
    if ident:
        engine_run.carry(raw_blocks, ident)
    names = _study_params(root) if names is None else names
    force_fail = _doc_has_mismatch(doc, raw_blocks)
    prov = injector_provenance(doc)
    sha = _sha256(path)
    ran_at = study_source(doc)
    refused = foreign_source(root, ran_at)
    if refused:
        ran_at = None
    out: list[dict[str, Any]] = []
    for block in raw_blocks:
        rec = _from_block(root, path, block, names, force_fail=force_fail, provenance=prov,
                          sha=sha, ran_at=ran_at, refused=refused)
        if not any(_same(rec, prev) for prev in out):
            out.append(rec)
    why = engine_run.zero_count(doc, raw_blocks)  # also for blocks the document carries
    if why:
        raise BridgeError(f"{path}: {why}")
    return out


def _baseline_variant(root: Path) -> str | None:
    """The study's ``[baseline] variant`` (results.md: a baseline takes it), if any."""
    try:
        from agentsparse import study as study_mod

        v = (study_mod.load(root).baseline or {}).get("variant")
    except Exception:  # noqa: BLE001 - no study.toml or another form: no label
        return None
    return str(v) if v else None


def from_document(root: Path, doc_path: str | Path,
                  names: list[str] | None = None) -> dict[str, Any]:
    """The primary study record for one injector result document (not yet appended)."""
    return records_from_document(root, doc_path, names)[0]


def _doc_ids(root: Path, rec: dict[str, Any]) -> set[str]:
    """What identifies the document a record came from: its cited paths (resolved against
    the study root) and its SHA-256."""
    out = set()
    for a in rec.get("artifacts") or []:
        a = str(a)
        if a.startswith(("record:", "retracts:", "migrates:")):
            continue
        p = Path(a).expanduser()  # ~/...: a record's home-directory path
        out.add(str((p if p.is_absolute() else root / p).resolve()))
    sha = (rec.get("tools") or {}).get("document_sha256")
    if sha:
        out.add("sha256:" + str(sha))
    return out


def _same(a: dict[str, Any], b: dict[str, Any], root: Path | None = None,
          source: Path | None = None) -> bool:
    """``a`` repeats ``b``: same link, tier, role, variant, workload, params and metric
    values, from the same document (a cited path, the SHA-256, or ``b`` citing
    ``source``, the file being imported, as records imported before the copy did). A
    candidate and its baseline with equal numbers are two records."""
    keys = ("link", "tier", "role", "variant", "workload", "params")
    if any(a.get(k) != b.get(k) for k in keys):
        return False
    if {k: v["value"] for k, v in a["metrics"].items()} != \
            {k: v["value"] for k, v in b["metrics"].items()}:
        return False
    if root is None:
        return bool(set(a.get("artifacts", [])) & set(b.get("artifacts", [])))
    ids_b = _doc_ids(root, b)
    if source is not None and str(source.resolve()) in ids_b:
        return True
    return bool(_doc_ids(root, a) & ids_b)


def expand(paths: list[str | Path]) -> list[tuple[Path, bool]]:
    """``(file, given)`` for each argument: a file as given, a directory as every ``*.json``
    under it, sorted (``given`` False: a file without a record block is skipped, not
    refused)."""
    out: list[tuple[Path, bool]] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += [(f, False) for f in sorted(p.rglob("*.json")) if f.is_file()]
        else:
            out.append((p, True))
    return out


def _stands_for(rec: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The params of every candidate point ``rec`` (a baseline without params) stands for:
    ok candidates of the same study, link, tier and workload, one per distinct params."""
    seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        if (r.get("role") == "candidate" and r.get("ok") and r.get("params")
                and all(r.get(k) == rec.get(k) for k in ("study", "link", "tier", "workload"))):
            seen.setdefault(json.dumps(r["params"], sort_keys=True), r["params"])
    return [dict(p) for _, p in sorted(seen.items())]


def import_documents(root: str | Path, paths: list[str | Path], *,
                     dry_run: bool = False, pair_on: str | None = None
                     ) -> list[dict[str, Any]]:
    """Import each document (a directory: every ``*.json`` under it); returns one entry per
    record block: ``{"path", "status": "imported"|"duplicate"|"refused"|"skipped",
    "record"|"error"}``; a duplicate also carries ``matches``, the ids of the active records
    it repeats. Refused documents do not stop the others; nothing is appended (and nothing
    copied) under ``dry_run``. ``pair_on="workload"``: a baseline block without params is
    recorded once per candidate point at its workload (module docstring); baseline
    documents are then imported after the candidates of the same call."""
    from agentsparse import results

    if pair_on is not None and pair_on not in PAIR_ON:
        raise BridgeError(f"--pair-on {pair_on!r}: one of {PAIR_ON}")
    root = Path(root)
    # a retracted record may be re-imported; a superseded one is still recorded (it is kept
    # as a comparison): importing its document again must not bring back an active copy
    existing = results.active(results.load(root), include_superseded=True)
    names = _study_params(root)
    out: list[dict[str, Any]] = []
    loaded: list[tuple[Path, list[dict[str, Any]]]] = []
    said: dict[str, list[str]] = {}
    for p, given in expand(paths):
        try:
            recs = records_from_document(root, p, names, said.setdefault(str(p), []))
        except (BridgeError, ValueError) as exc:
            if not given and ("no 'record' block" in str(exc) or "not a readable" in str(exc)):
                out.append({"path": str(p), "status": "skipped", "error": str(exc)})
            else:
                out.append({"path": str(p), "status": "refused", "error": str(exc)})
            continue
        loaded.append((p, recs))
    if pair_on:
        # candidates first, so a baseline finds the points of the same import
        loaded.sort(key=lambda pr: any(r["role"] == "baseline" and not r.get("params")
                                       for r in pr[1]))
    for p, recs in loaded:
        expanded: list[dict[str, Any]] = []
        for rec in recs:
            if pair_on and rec["role"] == "baseline" and not rec.get("params"):
                points = _stands_for(rec, existing)
                for params in points:
                    expanded.append({**rec, "id": _fresh_id(rec["id"]), "params": params,
                                     "note": rec["note"] + "; a baseline without params, "
                                     "recorded with the params of the candidate point it "
                                     "stands for (--pair-on workload)"})
                if not points:
                    expanded.append(rec)
            else:
                expanded.append(rec)
        for rec in expanded:
            matches = [r["id"] for r in existing if _same(rec, r, root, p)]
            if matches:
                out.append({"path": str(p), "status": "duplicate", "record": rec,
                            "matches": matches})
                continue
            existing.append(rec)
            w = said.pop(str(p), None)  # said once per document, on its first record
            out.append({"path": str(p), "status": "imported", "record": rec,
                        **({"warning": "; ".join(w)} if w else {})})
    # every record append would refuse is refused before anything is copied or appended,
    # by the dry run too (results.records.check: schema, conventions, framework pin)
    todo = [d for d in out if d["status"] == "imported"]
    for d in todo:
        results.records.check(root, d["record"])
    if not dry_run:
        copied: set[str] = set()
        for d in todo:
            if d["path"] not in copied:
                _copy(root, Path(d["path"]), d["record"])
                copied.add(d["path"])
            results.append(root, d["record"])
    return out


def _fresh_id(like: str) -> str:
    """A new record id with the timestamp part of ``like`` (results.records ids)."""
    import secrets

    return f"{like.split('-', 1)[0]}-{secrets.token_hex(3)}"


def _copy(root: Path, path: Path, rec: dict[str, Any]) -> None:
    """Copy the document to the path its record cites (unless it is inside the study)."""
    dest = copy_path(root, path, str(rec["tools"]["document_sha256"]))
    if dest == path.resolve() or dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
