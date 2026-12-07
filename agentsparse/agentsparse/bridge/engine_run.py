"""A model run with the engine in the loop, as records at the backend's tier.

``tmi eval`` with an attention policy whose frames are computed by a study unit through
the operator runtime (``scaled_page_attention`` with ``engine={"backend": "card" |
"fastsim" | "sim", ...}``) writes one result document. Its ``record`` block is the
model's accuracy (``link: accuracy``, ``tier: eval``); the engine's counters are in the
policy's statistics (``injector.summary``: ``max_engine_frames``, ``max_engine_cycles``,
... : one engine serves every layer, so each target reports the run's totals). This module
turns those counters into records at the backend's tier, with the identity of what ran,
so ``asp results import`` gives (contract bridge.md, "Engine runs"):

- **the run** (``link: function``, ``role: candidate``): frames sent, frames compared with
  the policy's integers, mismatches, ``bit_exact``, busy cycles, bytes and requests the
  engine's port delivered (per frame, with ``*_total`` the run's sums), KV image bytes,
  kernel time (the runtime's ``kernel_s``; a card
  run is not a single-call speed measurement, AGENTS.md rule 7), and the model-quality
  metrics of the same document beside them; no whole-model dense run exists, so it has no
  baseline and ``tools.no_baseline`` says so (``vs_baseline`` lists the reason);
- **the dense pairing** (``link: behaviour``), when the run named ``dense_layers``: the
  frames of those layers once more in the unit's dense mode (``DENSE = 1``, the study's
  ``[baseline]``) as the **baseline** record, and the sparse run's counters on the same
  frames as the **candidate** record, with the same params and workload (``<workload>:
  layers=<list>``), so ``vs_baseline`` and the dossier pair them. A run with
  ``batch="forward"`` does not know the sparse counts of those frames alone (the
  document leaves them out): it has the baseline record and no candidate.

An engine block whose cycle count is 0 although frames ran is refused (``BridgeError``):
0 is a lost count, never a measurement.

Both carry ``params`` = the policy's configuration without the ``engine`` table (where
the unit ran is the tier and ``tools``, not a design point) and, on the card, ``clk_mhz``
= the kernel clock the bitstream carries (the link may scale the requested clock down).

**Identity** (``tools``): ``backend``, ``engine_unit`` (as given), the unit study
(``unit_study``, ``unit_study_commit``, ``unit_study_dirty``, ``unit_study_tag``); on the
card what ran on it as every card-run record names it
(:func:`agentsparse.results.card_identity.card_identity`, shared with ``asp xclbin run``:
``bitstream``, ``xclbin_sha256``, ``xclbin_uuid``, ``xclbin_interface_uuids``,
``clk_mhz``, ``requested_mhz``, ``bitstream_build``, ``bitstream_linked``,
``identity_verified``, ...), then ``unit_descriptor_sha256`` (the bitstream's
``build.json``) and
``unit_matches_bitstream`` (``true`` when the unit study's descriptor and RTL have the
sha256 the bitstream was built from, ``false`` naming the first that differs, else
``unknown``; ``unit_files_compared`` counts them); on a simulation backend ``memory``
(the HBM preset; it also goes in ``params.memory``, results.md). A document written
since 2026-11-23 carries the identity as the engine read it when the run opened (the
policy's ``engine_identity`` statistic, ``tools.identity_read = run``); for an older one
it is read at import time from the paths the document names (``identity_read =
import``: the files may have changed since the run, which the note says). Neither reads an
environment variable. At import, ``unit_matches_study`` (:func:`study_match`) says whether
the importing study holds the unit that ran, and an unverifiable identity is marked
(``identity_verified = false`` and ``identity_unverified``, :func:`unverified`), among
them a run that started before its bitstream's ``link_finished.txt``
(``_run_meta.timestamp`` less ``elapsed_s``); bridge.md, "What ran, against the importing
study".
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agentsparse.harness.operator.model import config as _slot_config
from agentsparse.results.card_identity import KEYS as CARD_KEYS

#: the backends whose runs are hardware or RTL evidence, and the tier of their records
BACKEND_TIER = {"card": "fpga", "fastsim": "sim_rtl", "sim": "sim_rtl"}
#: the engine's counters a run yields (``units.spa_engine.FrameEngine.stats``)
COUNTS = ("calls", "frames", "mismatches", "golden_checked", "bytes_read", "requests",
          "cycles", "image_bytes")
DENSE = ("calls", "frames", "cycles", "bytes_read", "requests", "paired_cycles",
         "paired_bytes_read", "paired_requests", "checked", "mismatches", "kernel_s")
#: bytes of one beat of the operator kernel's ports: the slot's (model/config.py), not a literal
BEAT = _slot_config.params()["BEAT_BYTES"]
#: counters an engine block refuses at 0 when it has frames (``blocks``)
ZERO_REFUSED = ("cycles", "dense_cycles", "dense_paired_cycles")
#: the runtime counter each of them sums (what a 0 means was lost)
LOST = {"cycles": "the sparse calls' busy_cycles", "dense_cycles": "the dense-mode calls' "
        "busy_cycles", "dense_paired_cycles": "the sparse calls' busy_cycles on the dense "
        "layers' frames"}
MARK = "engine_run"  #: ``tools`` key on every record this module makes


def engine_spec(doc: dict[str, Any]) -> dict[str, Any] | None:
    """The ``engine`` option of the document's (single) policy clause when its backend is
    one of :data:`BACKEND_TIER`, else ``None``."""
    spec = ((doc.get("injector") or {}).get("spec")) if isinstance(doc, dict) else None
    clauses = spec if isinstance(spec, list) else [spec] if isinstance(spec, dict) else []
    for c in clauses:
        eng = (c.get("config") or {}).get("engine") if isinstance(c, dict) else None
        if isinstance(eng, dict) and eng.get("backend", "fastsim") in BACKEND_TIER:
            return eng
    return None


def counters(doc: dict[str, Any]) -> dict[str, float]:
    """The run's engine counters: ``max_engine_<name>`` of the summary (every target
    reports the run's totals), ``<name>`` without the prefix."""
    summary = (doc.get("injector") or {}).get("summary") or {}
    out: dict[str, float] = {}
    for key, value in summary.items():
        if key.startswith("max_engine_") and isinstance(value, int | float) \
                and not isinstance(value, bool):
            out[key[len("max_engine_"):]] = value
    return out


def run_identity(doc: dict[str, Any]) -> dict[str, str] | None:
    """The identity the engine recorded when the run opened (``engine_identity`` in the
    per-target statistics), or ``None`` for a document written before it existed."""
    for entry in ((doc.get("injector") or {}).get("per_target") or {}).values():
        ident = (entry.get("stats") or {}).get("engine_identity")
        if isinstance(ident, dict) and ident:
            return {str(k): str(v) for k, v in ident.items()}
    return None


def _sha256(path: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _git_tag(root: Path) -> str | None:
    from agentsparse.hwtools import launch

    p = launch.git(["-C", str(root), "describe", "--tags", "--exact-match", "HEAD"],
                   timeout=30)
    return p.stdout.strip() if p.ran and p.returncode == 0 and p.stdout.strip() else None


def _package_rel(path: str) -> str | None:
    """A package file's path inside the package (``harness/lib/rtl/asp_fifo.sv``) when
    ``path`` is one (``.../agentsparse/harness/...``), else ``None``."""
    marker = "/agentsparse/harness/"
    i = path.rfind(marker)
    return None if i < 0 else path[i + len("/agentsparse/"):]


#: what ``unit_matches_bitstream`` / ``unit_matches_study`` compare (``tools.unit_match_scope``)
MATCH_SCOPE = ("descriptor, study RTL and library files by sha256, unit parameters "
               "(model/config.py and what derives from it; the generated headers follow "
               "from them); not compared: the header generator's own code")


def build_unit(build: dict[str, Any], name: str) -> dict[str, Any]:
    """What a bitstream's ``build.json`` says of unit ``name``: its ``study_units`` entry
    and its ``unit_params`` (``{}`` when it says nothing)."""
    built = dict((build.get("study_units") or {}).get(name) or {})
    if built and (build.get("unit_params") or {}).get(name) is not None:
        built["unit_params"] = dict(build["unit_params"][name])
    return built


def build_unit_sha256(built: dict[str, Any]) -> str:
    """A digest of :func:`build_unit`, so an import can tell the ``build.json`` it reads now
    from the one the run read."""
    return hashlib.sha256(json.dumps(built, sort_keys=True, default=str).encode()).hexdigest()


def _params_of(root: Path) -> dict[str, Any] | None:
    from agentsparse import study as study_mod

    try:
        return study_mod.params(root)
    except Exception:  # noqa: BLE001 - a study whose config does not load: not compared
        return None


def files_match(root: Path, built: dict[str, Any]) -> tuple[str, int]:
    """Whether the study at ``root`` holds the unit a bitstream was built from
    (:data:`MATCH_SCOPE`): its descriptor and RTL with the sha256 ``build.json`` recorded
    (paths relative to the build's study, compared under ``root``), the library files the
    build compiled with the sha256 of the package now (``harness/...``), and the unit
    parameters the build used against ``root``'s parameters now. ``(verdict, n)``:
    ``true``; ``false: <what>`` naming the first difference; ``unknown`` when the build
    names no study file; ``n`` the number of items compared. The library is compared
    last: ``false: package <file>`` means the study's files and parameters are the ones
    built, and the package installed now differs from the one the build compiled (true of
    any import after the library moved on; it says nothing of the unit study)."""
    import agentsparse

    base = str(built.get("study") or "")
    pairs: list[tuple[str, str]] = []
    if built.get("descriptor") and built.get("descriptor_sha256"):
        pairs.append((str(built["descriptor"]), str(built["descriptor_sha256"])))
    pairs += [(str(k), str(v)) for k, v in (built.get("sources_sha256") or {}).items()]
    study_files: list[tuple[Path, str]] = []
    package: list[tuple[Path, str]] = []
    pkg_root = Path(agentsparse.__file__).resolve().parent
    for path, digest in pairs:
        try:
            study_files.append((Path(path).relative_to(base), digest))
            continue
        except ValueError:
            pass
        rel = _package_rel(path)
        if rel is not None:
            package.append((pkg_root / rel, digest))
    if not study_files or not base:
        return "unknown", 0
    n = len(study_files) + len(package)
    for rel, digest in study_files:
        if _sha256(root / rel) != digest:
            return f"false: {rel}", n
    # the unit's own parameters before the library: a ``false: package ...`` verdict then
    # says the study's unit is the one built and only the package differs now
    # (bridge.evidence._ran_at reads it so)
    want = built.get("unit_params")
    if isinstance(want, dict) and want:
        have = _params_of(root)
        if have is None:
            return "unknown: model/config.py does not load", n
        n += len(want)
        for k, v in want.items():
            if k in have and have[k] != v:
                return f"false: params.{k} {have[k]!r} != {v!r} built", n
    for path, digest in package:
        if _sha256(path) != digest:
            return f"false: package {path.relative_to(pkg_root)}", n
    return "true", n


#: the study files a simulation backend compiles from (``unit_matches_study`` without a
#: bitstream): everything under these directories, and these files
SIM_DIRS = ("hw/rtl", "hw/include")
SIM_FILES = ("model/config.py",)


def _sim_files(root: Path, name: str) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for d in SIM_DIRS:
        base = root / d
        if base.is_dir():
            for f in sorted(base.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    out[str(f.relative_to(root))] = _sha256(f)
    for rel in (*SIM_FILES, f"model/{name}.py"):
        out[rel] = _sha256(root / rel)
    return out


def study_match(root: Path, ident: dict[str, str], unit: str) -> tuple[str, int]:
    """Whether the importing study at ``root`` holds the unit that ran
    (``tools.unit_matches_study``; contract bridge.md, "Engine runs"). On the card: the
    bitstream's ``build.json`` (when its unit entry is the one the run read,
    ``build_unit_sha256``) against ``root`` (:func:`files_match`). On a simulation backend:
    ``true`` when the unit study is ``root`` itself; else its RTL, descriptor and config
    against ``root``'s, when the unit study has not moved since the run."""
    name = unit.rpartition("::")[2] or unit
    if ident.get("backend") == "card":
        xclbin = ident.get("bitstream")
        if not xclbin:
            return "unknown: no bitstream named", 0
        try:
            build = json.loads(Path(xclbin).with_name("build.json").read_text())
        except (OSError, json.JSONDecodeError):
            return "unknown: no build.json beside the bitstream", 0
        built = build_unit(build, name)
        if not built:
            return "unknown: build.json names no study unit " + name, 0
        if ident.get("build_unit_sha256") and ident["build_unit_sha256"] != \
                build_unit_sha256(built):
            return "unknown: build.json changed since the run", 0
        return files_match(root, built)
    unit_root = Path(ident.get("unit_study") or "")
    if not ident.get("unit_study") or not unit_root.is_dir():
        return "unknown: the unit study is not readable", 0
    if unit_root.resolve() == root.resolve():
        return "true", 0  # the same study: the record's commit is the one that ran
    from agentsparse.results import records as rec_mod

    now = rec_mod.source(unit_root)
    if ident.get("unit_study_commit") and now.get("commit") != ident["unit_study_commit"]:
        return "unknown: the unit study moved since the run", 0
    theirs, ours = _sim_files(unit_root, name), _sim_files(root, name)
    for rel in sorted(set(theirs) | set(ours)):
        if theirs.get(rel) != ours.get(rel):
            return f"false: {rel}", len(theirs)
    return "true", len(theirs)


def card_open_here(xclbin: Path, card: Any = 0) -> bool:
    """Whether this process holds an open card session on ``xclbin`` (the runtime's
    ``runtime.card._Card`` registry): an identity read then is read at run time. Only
    looked up, never imported: a process that never imported the runtime has no card."""
    import sys

    mod = sys.modules.get("agentsparse.runtime.card")
    opened = getattr(getattr(mod, "_Card", None), "_open", None)
    if not isinstance(opened, dict):
        return False
    try:
        key = (str(xclbin.resolve()), int(card or 0))
    except (OSError, TypeError, ValueError):
        return False
    return key in opened


def identity(backend: str, unit: str, options: dict[str, Any] | None = None, *,
             at_run: bool | None = None) -> dict[str, str]:
    """What an engine run ran on, read now (module docstring, "Identity"): the backend,
    the unit and its study's commit, and on the card the bitstream's sha256, build, clock
    and whether the unit study matches what it was built from. All values are strings
    (record ``tools``). The bitstream is the one ``options["xclbin"]`` names, never an
    environment variable: the runtime's ``ASP_OP_XCLBIN`` fallback belongs to the process
    that ran (the engine passes it in ``options`` itself); an import reads only what the
    document names. A card run without a named bitstream gets ``identity_error``.

    ``at_run``: the identity is read while the run holds the card, so the xclbin the card
    has loaded (``options["card"]``, XRT's device index, default 0) is compared with the
    one named (``card_identity.loaded_check``: a mismatch is IDENTITY UNVERIFIED).
    ``None`` (the engine's call): at run exactly when this process holds an open card
    session on that bitstream (:func:`card_open_here`); the importer passes ``False``."""
    from agentsparse.results import records as rec_mod

    options = dict(options or {})
    out: dict[str, str] = {"backend": str(backend), "engine_unit": str(unit)}
    name = unit.rpartition("::")[2] or unit
    unit_root = Path(unit.partition("::")[0]) if "::" in unit else None
    built: dict[str, Any] = {}
    if backend == "card":
        from agentsparse.results.card_identity import card_identity

        given = str(options.get("xclbin") or "")
        if not given:
            out["identity_error"] = "no bitstream named (engine options carry no xclbin)"
            out["identity_verified"] = "false"
            out["identity_unverified"] = out["identity_error"]
            out["unit_matches_bitstream"] = "unknown"
            return out
        xclbin = Path(given)
        card_ix = options.get("card", 0)
        if at_run is None:
            at_run = card_open_here(xclbin, card_ix)
        loaded = None
        if at_run:
            from agentsparse.results.card_identity import loaded_on_card

            loaded = loaded_on_card(card_ix)
        out.update(card_identity(xclbin, loaded=loaded))
        try:
            build = json.loads(xclbin.with_name("build.json").read_text())
        except (OSError, json.JSONDecodeError):
            build = {}
        if build:
            built = build_unit(build, name)
            if built.get("descriptor_sha256"):
                out["unit_descriptor_sha256"] = str(built["descriptor_sha256"])
            if built:
                out["build_unit_sha256"] = build_unit_sha256(built)
            if unit_root is None and built.get("study"):
                unit_root = Path(str(built["study"]))
        out["unit_matches_bitstream"] = "unknown"
    else:
        from agentsparse.harness.memory_path.sim.memory import selected_preset

        out["memory"] = str(options.get("memory") or selected_preset())
    if unit_root is not None and unit_root.is_dir():
        out["unit_study"] = str(unit_root.resolve())
        src = rec_mod.source(unit_root)
        if src.get("commit"):
            out["unit_study_commit"] = str(src["commit"])
            out["unit_study_dirty"] = "true" if src.get("dirty") else "false"
            tag = _git_tag(unit_root)
            if tag:
                out["unit_study_tag"] = tag
        if built:
            match, n = files_match(unit_root, built)
            out["unit_matches_bitstream"] = match
            out["unit_files_compared"] = str(n)
            out["unit_match_scope"] = MATCH_SCOPE
    return out


def unverified(backend: str, ident: dict[str, str], started: Any = None) -> str:
    """Why the identity of a run does not establish what ran (``""`` when it does): an
    identity error, a card run without the bitstream's sha256, or a card run that started
    before its bitstream's link finished (``started``; :mod:`agentsparse.results.card_identity`,
    "Verified")."""
    if backend != "card":
        return ident.get("identity_error", "")
    from agentsparse.results.card_identity import verdict

    return verdict(ident, started=started).get("identity_unverified", "")


def zero_count(doc: dict[str, Any], blocks: list[dict[str, Any]]) -> str:
    """Why an engine-run document is refused for a lost count (``""``: it is not): frames
    ran but a cycle count is 0, in the engine's counters (:data:`ZERO_REFUSED`) or in an
    engine block the document carries itself (``tools.engine_run``: ``cycles`` or
    ``cycles_total`` 0 with ``frames`` above 0). Both import paths ask it."""
    cnt = counters(doc)
    if engine_spec(doc) is not None and cnt.get("frames"):
        for key in ZERO_REFUSED:
            if key in cnt and not cnt[key] and (key == "cycles" or cnt.get("dense_frames")):
                return (f"the engine ran {int(cnt['frames'])} frames but its {key} count is "
                        f"0 (max_engine_{key}: {LOST[key]} was lost): not imported, a lost "
                        f"count is not a measurement; re-run the evaluation with a runtime "
                        f"that reports busy_cycles")
    for b in blocks:
        if MARK not in (b.get("tools") or {}):
            continue
        m = b.get("metrics") or {}
        n = (m.get("frames") or {}).get("value") if isinstance(m.get("frames"), dict) else None
        for name in ("cycles", "cycles_total"):
            v = m.get(name)
            if isinstance(v, dict) and n and v.get("value") == 0:
                return (f"the document's {b.get('link')} {b.get('role')} engine block has "
                        f"{n} frames and {name} 0 (the engine's busy_cycles was lost): not "
                        f"imported, a lost count is not a measurement; re-run the evaluation, "
                        f"or import the document without its engine blocks so they are made "
                        f"from its counters")
    return ""


def _metric(value: Any, unit: str) -> dict[str, Any]:
    return {"value": value, "unit": unit}


def _workload_layers(workload: str, layers: list[int]) -> str:
    return f"{workload}:layers={','.join(str(v) for v in layers)}"


def _counts(m: dict[str, dict[str, Any]], cnt: dict[str, float], frames: int,
            names: tuple[tuple[str, str, str], ...]) -> None:
    """``m[<name>]`` per frame (the headline, on the scale of the study's per-frame
    records), ``<name>_per_frame`` the same, ``<name>_total`` the run's sum, for each
    ``(name, counter, unit)`` the counters carry."""
    for name, src, unit_ in names:
        if src in cnt:
            m[name] = _metric(cnt[src] / frames, unit_)
            m[f"{name}_per_frame"] = _metric(cnt[src] / frames, unit_)
            m[f"{name}_total"] = _metric(int(cnt[src]), unit_)
    if m.get("requests_total", {}).get("value") and "bytes_read_total" in m:
        m["beats_per_request"] = _metric(
            m["bytes_read_total"]["value"] / BEAT / m["requests_total"]["value"], "beats")


#: the ``tools`` keys that say which unit ran (on the card, the bitstream: every key of
#: ``results.card_identity.KEYS``) and whether it is the importing study's: carried by
#: every record of an engine-run document (:func:`carry`)
IDENTITY_KEYS = tuple(dict.fromkeys((
    "backend", "engine_unit", "unit_study", "unit_study_commit", "unit_study_dirty",
    "unit_study_tag", *CARD_KEYS, "unit_descriptor_sha256", "build_unit_sha256",
    "unit_matches_bitstream", "unit_files_compared", "unit_match_scope", "memory",
    "identity_read", "identity_error", "unit_matches_study", "unit_study_files_compared")))


def document_identity(doc: dict[str, Any], root: Path | None = None
                      ) -> dict[str, str] | None:
    """The identity of the unit a document's engine ran (module docstring, "Identity"), as
    ``tools`` entries: what the run read (``identity_read = run``) or, for an older
    document, what is read now from the paths it names (``import``); the verdict on it
    (``identity_verified``, ``identity_unverified``) and, with ``root`` (the importing
    study), ``unit_matches_study``. ``None`` when the document has no engine run. Raises
    ``BridgeError`` when the identity the run read names another backend than the
    document's engine option (the document contradicts itself)."""
    from .errors import BridgeError

    eng = engine_spec(doc)
    if eng is None or not counters(doc).get("frames"):
        return None
    backend = str(eng.get("backend", "fastsim"))
    unit = str(eng.get("unit", "op_spa"))
    ident = run_identity(doc)
    read = "run"
    if ident is None:  # read now, long after the run: the card is not asked what it holds
        ident, read = identity(backend, unit, eng.get("options") or {}, at_run=False), "import"
    elif ident.get("backend") and ident["backend"] != backend:
        raise BridgeError(f"the engine's identity says it ran on the {ident['backend']!r} "
                          f"backend, the document's engine option says {backend!r}; not "
                          f"imported (a {BACKEND_TIER[backend]} record needs both to agree)")
    out = {**{k: str(v) for k, v in ident.items()}, "identity_read": read}
    if backend == "card":
        out.setdefault("unit_matches_bitstream", "unknown")
    from agentsparse.results.card_identity import run_started

    why_not = unverified(backend, ident, run_started(doc))
    if why_not:
        out["identity_unverified"] = why_not
    if backend == "card":
        out["identity_verified"] = "false" if why_not else "true"
    if root is not None:
        match, n = study_match(Path(root), ident, unit)
        out["unit_matches_study"] = match
        out["unit_study_files_compared"] = str(n)
    return out


#: identity keys computed against the importing study, not read from what ran
STUDY_KEYS = ("unit_matches_study", "unit_study_files_compared")


def identity_of(block: dict[str, Any]) -> dict[str, str]:
    """The unit identity a record block states (:data:`IDENTITY_KEYS` of its ``tools``)."""
    tools = block.get("tools") or {}
    return {k: str(tools[k]) for k in IDENTITY_KEYS if k in tools}


def carry(blocks: list[dict[str, Any]], ident: dict[str, str]) -> None:
    """Give the record blocks of an engine-run document that are not engine blocks (the
    accuracy record, any other block the document holds) the unit identity of the run
    (:data:`IDENTITY_KEYS` of ``ident``), so which unit ran and whether it is this study's
    is read from each record itself. An engine block (``tools.engine_run``) keeps its own
    identity, and a key a block already states is kept."""
    for b in blocks:
        tools = b.setdefault("tools", {})
        if MARK in tools:
            continue
        for k in IDENTITY_KEYS:
            if k in ident:
                tools.setdefault(k, ident[k])


def blocks(doc: dict[str, Any], accuracy: dict[str, Any], root: Path | None = None,
           ident: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """The record blocks of an engine run (module docstring), in the shape of the
    document's own ``record`` block (``accuracy``), or ``[]`` when the document has no
    engine run. A document that already carries them (``tools.engine_run``) is not asked.
    ``root``: the importing study, for ``tools.unit_matches_study`` (:func:`study_match`);
    ``ident``: :func:`document_identity` when the caller has it (read once per document).
    Raises ``BridgeError`` when the identity the run read names another backend than the
    document's engine option (the document contradicts itself)."""
    eng = engine_spec(doc)
    cnt = counters(doc)
    if eng is None or not cnt.get("frames"):
        return []
    backend = str(eng.get("backend", "fastsim"))
    tier = BACKEND_TIER[backend]
    unit = str(eng.get("unit", "op_spa"))
    if ident is None:
        ident = document_identity(doc, root) or {}
    read = ident.get("identity_read", "import")
    why_not = ident.get("identity_unverified", "")
    tools = {**{k: str(v) for k, v in (accuracy.get("tools") or {}).items()}, **ident,
             MARK: "1"}
    params = {k: v for k, v in (accuracy.get("params") or {}).items() if k != "engine"}
    if backend == "card" and ident.get("clk_mhz"):
        params["clk_mhz"] = float(ident["clk_mhz"])
    if tier == "sim_rtl" and ident.get("memory"):
        params["memory"] = ident["memory"]
    frames, mm = int(cnt["frames"]), int(cnt.get("mismatches", 0))
    why = zero_count(doc, [])
    if why:
        from .errors import BridgeError as _Refused  # noqa: N814 - the import's error

        raise _Refused(why)
    base_kw = {"variant": accuracy.get("variant"), "workload": accuracy.get("workload"),
               "estimated": False, "unit": unit.rpartition("::")[2] or unit}
    who = (f"unit {unit} on the {backend} backend"
           + (f", bitstream {ident.get('bitstream_build') or ident.get('bitstream')} "
              f"(sha256 {ident.get('xclbin_sha256', '?')[:12]}, kernel clock "
              f"{ident.get('clk_mhz', '?')} MHz)" if backend == "card" else "")
           + (f", unit study {ident['unit_study_commit']}"
              f"{' (dirty)' if ident.get('unit_study_dirty') == 'true' else ''}"
              if ident.get("unit_study_commit") else ""))
    when = ("identity read when the run opened" if read == "run" else
            "identity read when the document was imported, from the paths it names (the "
            "files may have changed since the run)")
    if why_not:
        when = f"IDENTITY UNVERIFIED ({why_not}); {when}"
    if str(tools.get("unit_matches_study", "")).startswith("false"):
        when += (f"; the unit that ran differs from this study's "
                 f"({tools['unit_matches_study'][len('false: '):]}): not evidence for the "
                 f"study's current design")
    m: dict[str, dict[str, Any]] = {
        "vectors": _metric(frames, "count"),
        "frames": _metric(frames, "count"),
        "frames_checked": _metric(frames, "count"),
        "mismatches": _metric(mm, "count"),
        "bit_exact": _metric(mm == 0, "bool"),
        "backend_calls": _metric(int(cnt.get("calls", 0)), "count"),
    }
    if cnt.get("golden_checked"):
        m["golden_checked"] = _metric(int(cnt["golden_checked"]), "count")
    _counts(m, cnt, frames, (("cycles", "cycles", "cycles"), ("bytes_read", "bytes_read",
                                                              "bytes"),
                             ("requests", "requests", "count")))
    if "image_bytes" in cnt:
        m["image_bytes"] = _metric(int(cnt["image_bytes"]), "bytes")
    if "rt_kernel_s" in cnt:
        m["kernel_us"] = _metric(round(cnt["rt_kernel_s"] * 1e6, 1), "us")
    if "rt_sim_s" in cnt:
        m["sim_wall_us"] = _metric(round(cnt["rt_sim_s"] * 1e6, 1), "us")
    quality = {k: dict(v) for k, v in (accuracy.get("metrics") or {}).items()
               if k in ("ppl", "accuracy") or k.endswith(("_ll", "_greedy", "_acc", "_f1",
                                                          "_perplexity", "_word_perplexity"))}
    m.update({k: v for k, v in quality.items() if k not in m})
    check = str(eng.get("check", "full"))
    layers = sorted(int(v) for v in eng.get("dense_layers") or [])
    # the whole run has no dense twin: say why where vs_baseline lists it (results.query)
    no_base = ("no whole-model dense run exists: the engine ran the model's own (sparse) "
               "frames only; " + (
                   f"the dense mode ran on the frames of layer(s) "
                   f"{', '.join(str(v) for v in layers)}, paired in the behaviour records "
                   f"at workload "
                   f"{_workload_layers(str(accuracy.get('workload')), layers)}"
                   if layers else "the run named no dense_layers, so no dense pairing"))
    run = {
        **base_kw, "link": "function", "tier": tier, "role": "candidate", "ok": mm == 0,
        "params": params, "metrics": m, "tools": {**tools, "no_baseline": no_base},
        "artifacts": [],
        "note": (f"the model run with the engine in the loop: every frame of the policy "
                 f"computed by {who}; {frames} frames, each compared with the policy's "
                 f"integers (check {check!r}), {mm} mismatches; cycles, bytes_read and "
                 f"requests are the engine's counters per frame (mean over the run; "
                 f"*_total the run's sums), kernel_us the runtime's kernel time (not a "
                 f"single-call speed measurement); the model metrics are those of the "
                 f"integers the engine returned; {when}"),
    }
    out = [run]
    if not layers or not cnt.get("dense_frames"):
        return out
    if tier == "sim_rtl" and "memory" not in params:
        return out  # a simulation's cycles name their memory preset (results.md)
    df = int(cnt["dense_frames"])
    pair_kw = {**base_kw, "link": "behaviour", "tier": tier, "params": dict(params),
               "artifacts": [], "workload": _workload_layers(str(accuracy.get("workload")),
                                                             layers)}
    cm: dict[str, dict[str, Any]] = {"vectors": _metric(df, "count"),
                                     "frames": _metric(df, "count"),
                                     "frames_checked": _metric(df, "count")}
    if mm == 0:  # every frame of the run, these among them, equal to the policy's
        cm["mismatches"] = _metric(0, "count")
    bm: dict[str, dict[str, Any]] = {"vectors": _metric(df, "count"),
                                     "frames": _metric(df, "count")}
    _counts(cm, cnt, df, (("cycles", "dense_paired_cycles", "cycles"),
                          ("bytes_read", "dense_paired_bytes_read", "bytes"),
                          ("requests", "dense_paired_requests", "count")))
    _counts(bm, cnt, df, (("cycles", "dense_cycles", "cycles"),
                          ("bytes_read", "dense_bytes_read", "bytes"),
                          ("requests", "dense_requests", "count")))
    dmm = int(cnt.get("dense_mismatches", 0))
    bm["frames_checked"] = _metric(int(cnt.get("dense_checked", 0)), "count")
    bm["mismatches"] = _metric(dmm, "count")
    if "dense_kernel_s" in cnt:
        bm["kernel_us"] = _metric(round(cnt["dense_kernel_s"] * 1e6, 1), "us")
    where = f"layer(s) {', '.join(str(v) for v in layers)}"
    if "dense_paired_cycles" in cnt:  # absent: the sparse counts of these frames alone
        # are not known (one forward call for every layer), so no candidate is made
        out.append({**pair_kw, "role": "candidate", "ok": mm == 0, "metrics": cm,
                    "tools": dict(tools),
                    "note": (f"the sparse run's engine counters on the {df} frames of {where} "
                             f"(per frame; *_total the sums), paired with the dense mode on "
                             f"the same frames, the baseline record of this point; {who}; "
                             f"{when}")})
    out.append({**pair_kw, "role": "baseline", "ok": dmm == 0, "metrics": bm,
                "tools": dict(tools),
                "note": (f"the same {df} frames of {where} once more in the unit's dense "
                         f"mode (DENSE = 1: every candidate page at 8 bits, no ranking; the "
                         f"study's [baseline]), per frame (*_total the sums); the model did "
                         f"not use these outputs; {int(cnt.get('dense_checked', 0))} of "
                         f"them compared with attend_frame (a sample), {dmm} mismatches; "
                         f"{who}; {when}")})
    return out


__all__ = ["BACKEND_TIER", "IDENTITY_KEYS", "MARK", "MATCH_SCOPE", "STUDY_KEYS", "blocks",
           "build_unit", "build_unit_sha256", "carry", "counters", "document_identity",
           "engine_spec", "identity_of",
           "files_match", "identity", "run_identity", "study_match", "unverified"]
