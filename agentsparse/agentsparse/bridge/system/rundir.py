"""The run directory (format ``system-run`` 1): what every executor writes and the checker
reads (``docs/system-check.md``, "The run directory").

::

    <run dir>/
      run.json                     the run's identity, digests and status (below)
      probes/<region>/<probe>.npy  one logical array per probe: index axes, then shape
      images/<region>.after.npy    a guarded region's range as read back after the run
      prompt_state.npz             the state the run started from (or a path elsewhere)
      log/                         the executor's own logs

``run.json`` keys: ``format`` (``system-run``), ``version`` (1), ``manifest_sha256``,
``layout_sha256`` (or null), ``executor`` (``emulator``, ``csim``, ``rtl``, ``card``,
``host``), ``kernel`` (``name`` and ``sha256`` of what ran: a binary, a source, an
xclbin), ``identity`` (a card run's identity, ``results.card_identity`` keys), ``steps``,
``prompt_state`` (``file``, ``sha256``, ``source``), ``images`` (region -> ``before``,
``after``, ``file``), ``probes`` (probe -> ``region``, ``file``, ``sha256``, ``bytes``),
``scalars``, ``started``, ``finished``, ``status`` (``complete``, ``not_started``,
``card_error``, ``timeout``, ``incomplete``), ``error``, ``lock``, ``xclbin_load_s``.

A probe's array has the manifest's index axes first (``step`` = the steps run, ``layer``
= the layers, plus one for the block input), then its instance shape. Format 1 holds
logical tensors; reading raw region dumps through a declared image layout is not part of
it. The prompt state is an ``.npz`` with ``history`` (``[layers, positions, ...]``: the
K/V codes the run was loaded with, per layer), ``token`` (the token whose block input
step 0 starts from) and ``position`` (the position of step 0), plus whatever the emulator
keeps.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import BridgeError
from .manifest import Manifest

FORMAT, VERSION, FILE = "system-run", 1, "run.json"
EXECUTORS = ("emulator", "csim", "rtl", "card", "host")
STATUSES = ("complete", "not_started", "card_error", "timeout", "incomplete")
KEYS = {"format", "version", "manifest_sha256", "layout_sha256", "executor", "kernel",
        "identity", "steps", "prompt_state", "images", "probes", "scalars", "started",
        "finished", "status", "error", "lock", "xclbin_load_s", "workload", "rule_vectors",
        "forced_tokens", "rule_vectors_source"}
REQUIRED = {"format", "version", "manifest_sha256", "executor", "steps", "prompt_state",
            "probes", "status"}
PROMPT_KEYS = ("token", "position")  # and "history", or "history.<probe>" per history


def _missing_prompt(state: dict[str, Any]) -> list[str]:
    miss = [k for k in PROMPT_KEYS if k not in state]
    if "history" not in state and not any(k.startswith("history.") for k in state):
        miss.insert(0, "history")
    return miss


def sha256_file(path: Path) -> str:
    """The file's sha256; :class:`BridgeError` naming the file when it cannot be read."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError as exc:
        raise BridgeError(f"{path}: {exc.strerror or exc}") from None
    return h.hexdigest()


def _load_npy(data: bytes | Path, what: Path) -> np.ndarray:
    """A ``.npy`` array from bytes or a file; :class:`BridgeError` when it is none."""
    try:
        src = io.BytesIO(data) if isinstance(data, bytes) else data
        arr = np.load(src, allow_pickle=False)
    except OSError as exc:
        raise BridgeError(f"{what}: {exc.strerror or exc}") from None
    except ValueError:
        raise BridgeError(f"{what}: not a NumPy array file (or an object array, which is "
                          "refused)") from None
    if not isinstance(arr, np.ndarray):
        raise BridgeError(f"{what}: not a single NumPy array")
    return arr


def array_digest(a: np.ndarray) -> str:
    """sha256 of an array's dtype, shape and bytes (a logical digest)."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return buf.getvalue()


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def write_prompt_state(path: Path, state: dict[str, np.ndarray]) -> str:
    """Write a prompt state ``.npz`` (needs ``token``, ``position`` and ``history``, or
    ``history.<probe>`` for each of several history probes); its sha256."""
    missing = _missing_prompt(state)
    if missing:
        raise BridgeError(f"prompt state without {', '.join(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(fh, **{k: np.asarray(v) for k, v in state.items()})
    return sha256_file(path)


def write(out: str | Path, manifest: Manifest, *, executor: str, steps: int,
          probes: dict[str, np.ndarray], prompt_state: str | Path,
          guards_after: dict[str, np.ndarray] | None = None,
          kernel: dict[str, Any] | None = None, identity: dict[str, str] | None = None,
          status: str = "complete", error: str = "", scalars: dict[str, Any] | None = None,
          started: str | None = None, lock: str = "not taken: no card",
          prompt_source: str = "", workload: str | None = None,
          rule_vectors: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
          forced_tokens: str | list[int] | None = None,
          rule_vectors_source: str | None = None) -> Path:
    """Write a run directory: ``probes`` (probe name -> whole array), the prompt state
    file it started from (copied in when outside), for each guarded region the range as
    read back after the run (``guards_after``), the run's ``workload`` (a prompt or plan
    id, the record's workload) and the kernel's ``rule_vectors`` (quantiser -> the exact
    halves fed and the kernel's codes, ``docs/system-check.md``, "The rounding rule").
    Returns ``run.json``'s path."""
    if executor not in EXECUTORS:
        raise BridgeError(f"executor {executor!r}: one of {', '.join(EXECUTORS)}")
    if status not in STATUSES:
        raise BridgeError(f"status {status!r}: one of {', '.join(STATUSES)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)
    ps = Path(prompt_state)
    if ps.resolve().parent != out.resolve():
        data = ps.read_bytes()
        ps = out / "prompt_state.npz"
        ps.write_bytes(data)
    pmap: dict[str, Any] = {}
    for name, arr in probes.items():
        p = manifest.probe(name)
        rel = Path("probes") / p.region / f"{name}.npy"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        data = _npy_bytes(np.asarray(arr))
        (out / rel).write_bytes(data)
        pmap[name] = {"region": p.region, "file": rel.as_posix(),
                      "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    state = read_prompt_state(ps)
    images: dict[str, Any] = {}
    for g in manifest.guards:
        hp = next(p for p in manifest.histories() if p.region == g.region)
        before = array_digest(state[manifest.history_key(hp)])
        entry: dict[str, Any] = {"before": before, "after": None, "file": None}
        after = (guards_after or {}).get(g.region)
        if after is not None:
            rel = Path("images") / f"{g.region}.after.npy"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_bytes(_npy_bytes(np.asarray(after)))
            entry.update(after=array_digest(np.asarray(after)), file=rel.as_posix())
        images[g.region] = entry
    doc = {"format": FORMAT, "version": VERSION, "manifest_sha256": manifest.sha256,
           "layout_sha256": (sha256_file(manifest.root / manifest.layout)
                             if manifest.layout else None),
           "executor": executor, "kernel": dict(kernel or {}), "identity": dict(identity or {}),
           "steps": int(steps),
           "prompt_state": {"file": ps.name, "sha256": sha256_file(ps), "source":
                            prompt_source},
           "images": images, "probes": pmap, "scalars": dict(scalars or {}),
           "started": started or _now(), "finished": _now(), "status": status,
           "error": error, "lock": lock, "xclbin_load_s": None}
    if workload:
        doc["workload"] = str(workload)
    if forced_tokens is not None:  # a forced-token run, declared: "all" or the steps
        doc["forced_tokens"] = (forced_tokens if forced_tokens == "all"
                                else sorted(int(x) for x in forced_tokens))
    if rule_vectors:
        rv: dict[str, Any] = {}
        for qn, (v, c) in rule_vectors.items():
            rel = Path("rules") / f"{qn}.npz"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            with open(out / rel, "wb") as fh:
                np.savez(fh, v=np.asarray(v, dtype=np.float64),
                         codes=np.asarray(c, dtype=np.int64))
            rv[qn] = {"file": rel.as_posix(), "sha256": sha256_file(out / rel)}
        doc["rule_vectors"] = rv
        if rule_vectors_source not in (None, "datapath", "model"):
            raise BridgeError(f"rule_vectors_source {rule_vectors_source!r}: datapath or model")
        if rule_vectors_source:
            doc["rule_vectors_source"] = rule_vectors_source
    path = out / FILE
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return path


def read_prompt_state(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as z:
            state = {k: z[k] for k in z.files}
    except OSError as exc:
        raise BridgeError(f"prompt state {path}: {exc.strerror or exc}") from None
    except (ValueError, AttributeError, zipfile.BadZipFile):
        raise BridgeError(f"prompt state {path}: not an .npz of arrays") from None
    missing = _missing_prompt(state)
    if missing:
        raise BridgeError(f"prompt state {path}: no {', '.join(missing)}")
    return state


@dataclass
class RunDir:
    """A run directory opened for reading (:func:`open_run`)."""

    path: Path
    doc: dict[str, Any]
    _cache: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def executor(self) -> str:
        return str(self.doc["executor"])

    @property
    def steps(self) -> int:
        return int(self.doc["steps"])

    @property
    def status(self) -> str:
        return str(self.doc["status"])

    def has(self, probe: str) -> bool:
        return probe in (self.doc.get("probes") or {})

    def probe(self, name: str) -> np.ndarray:
        """A probe's whole array, its sha256 checked against ``run.json``."""
        if name in self._cache:
            return self._cache[name]
        ent = (self.doc.get("probes") or {}).get(name)
        if ent is None:
            raise BridgeError(f"{self.path}: no probe {name}")
        f = self.path / ent["file"]
        try:
            data = f.read_bytes()
        except OSError as exc:
            raise BridgeError(f"{f}: {exc.strerror or exc}") from None
        if hashlib.sha256(data).hexdigest() != ent.get("sha256"):
            raise BridgeError(f"{f}: sha256 differs from run.json (the file changed)")
        arr = _load_npy(data, f)
        self._cache[name] = arr
        return arr

    def prompt_state(self) -> dict[str, np.ndarray]:
        ent = self.doc["prompt_state"]
        f = Path(ent["file"])
        f = f if f.is_absolute() else self.path / f
        if not f.is_file():
            raise BridgeError(f"run {self.path}: the prompt state {f.name} is missing")
        if sha256_file(f) != ent.get("sha256"):
            raise BridgeError(f"{f}: sha256 differs from run.json (not the state the run "
                              "started from)")
        return read_prompt_state(f)

    def guard_after(self, region: str) -> np.ndarray | None:
        ent = (self.doc.get("images") or {}).get(region) or {}
        if not ent.get("file"):
            return None
        arr = _load_npy(self.path / ent["file"], self.path / ent["file"])
        if array_digest(arr) != ent.get("after"):
            raise BridgeError(f"{self.path / ent['file']}: digest differs from run.json")
        return arr

    def kernel_identity(self) -> str:
        """Which kernel produced the run, from ``run.json``: the executor, the kernel's
        name and its digest or build id (or the card's xclbin digest); ``unidentified``
        when ``run.json`` names neither a kernel nor a digest."""
        k = self.doc.get("kernel") or {}
        ident = self.doc.get("identity") or {}
        name = str(k.get("name") or "")
        dig = str(k.get("sha256") or k.get("build_id") or ident.get("xclbin_sha256") or "")
        if not name and not dig:
            return "unidentified"
        return f"{self.executor}:{name or '?'}:{dig[:12] or 'no digest'}"

    def kernel_digest(self) -> str:
        """The kernel's digest as ``run.json`` declares it (its sha256 or build id, or the
        card's xclbin digest), ``""`` when it declares none: what decides whether two runs
        come from the same kernel, whatever their names."""
        k = self.doc.get("kernel") or {}
        ident = self.doc.get("identity") or {}
        return str(k.get("sha256") or k.get("build_id") or ident.get("xclbin_sha256") or "")

    def forced_declared(self) -> set[int]:
        """The steps ``run.json`` declares fed a forced token (``forced_tokens``: ``"all"`` or
        a list of steps); empty when it declares none."""
        v = self.doc.get("forced_tokens")
        if v is None:
            return set()
        if v == "all":
            return set(range(self.steps))
        if isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool)
                                       for x in v):
            return set(v)
        raise BridgeError(f"{self.path / FILE}: forced_tokens is \"all\" or a list of steps")

    @property
    def workload(self) -> str:
        """The run's declared workload (``run.json``), else its directory's name."""
        return str(self.doc.get("workload") or self.path.name)

    def rule_vectors(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """The kernel's rule vectors (quantiser -> values fed, codes), digests checked."""
        out = {}
        for qn, ent in (self.doc.get("rule_vectors") or {}).items():
            f = self.path / ent["file"]
            if sha256_file(f) != ent.get("sha256"):
                raise BridgeError(f"{f}: sha256 differs from run.json")
            try:
                with np.load(f, allow_pickle=False) as z:
                    out[qn] = (z["v"], z["codes"])
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                raise BridgeError(f"{f}: not a rule vector (arrays v and codes)") from None
        return out

    def files(self) -> dict[str, str]:
        """Every data file the run holds, path -> sha256 (for the check document)."""
        out = {e["file"]: e["sha256"] for e in (self.doc.get("probes") or {}).values()}
        out[str(self.doc["prompt_state"]["file"])] = str(self.doc["prompt_state"]["sha256"])
        return out


def open_run(path: str | Path) -> RunDir:
    """Read ``run.json`` and check its keys; :class:`BridgeError` names what is wrong."""
    p = Path(path)
    f = p / FILE
    try:
        doc = json.loads(f.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BridgeError(f"{f}: not a run directory ({exc})") from None
    bad = sorted(set(doc) - KEYS)
    miss = sorted(REQUIRED - set(doc))
    if doc.get("format") != FORMAT or doc.get("version") != VERSION:
        raise BridgeError(f"{f}: format {doc.get('format')!r} {doc.get('version')!r}, "
                          f"expected {FORMAT} {VERSION}")
    if bad or miss:
        raise BridgeError(f"{f}: " + "; ".join(
            [f"unknown key {k!r}" for k in bad] + [f"missing key {k!r}" for k in miss]))
    ps = doc.get("prompt_state")
    if not isinstance(ps, dict) or not ps.get("file") or not ps.get("sha256"):
        raise BridgeError(f"{f}: prompt_state must name its file and sha256")
    pr = doc.get("probes")
    if not isinstance(pr, dict) or not all(
            isinstance(e, dict) and {"region", "file", "sha256"} <= set(e) for e in pr.values()):
        raise BridgeError(f"{f}: each probe entry names its region, file and sha256")
    if doc["executor"] not in EXECUTORS:
        raise BridgeError(f"{f}: executor {doc['executor']!r}")
    if doc["status"] not in STATUSES:
        raise BridgeError(f"{f}: status {doc['status']!r}")
    return RunDir(p, doc)


def problems(run: RunDir, manifest: Manifest) -> tuple[list[str], list[str]]:
    """``(errors, gaps)`` of a run against the manifest: a digest that differs, a probe of
    the wrong dtype or shape, a required probe missing (errors); an optional probe
    missing (gaps)."""
    errors, gaps = [], []
    if run.doc["manifest_sha256"] != manifest.sha256:
        errors.append(f"run {run.path.name}: manifest_sha256 differs from the manifest "
                      "given (the run was made under another manifest)")
    if manifest.layout:
        lay = sha256_file(manifest.root / manifest.layout)
        if run.doc.get("layout_sha256") != lay:
            errors.append(f"run {run.path.name}: layout_sha256 differs from the layout")
    for p in manifest.probes:
        if not run.has(p.name):
            if p.optional and p.role == "values":
                continue  # read by asp bridge system measure only; not a gap of a check
            (gaps if p.optional else errors).append(
                f"run {run.path.name}: no probe {p.name} (region {p.region})")
            continue
        ent = run.doc["probes"][p.name]
        if ent.get("region") != p.region:
            errors.append(f"probe {p.name}: region {ent.get('region')!r}, manifest says "
                          f"{p.region!r}")
        try:
            a = run.probe(p.name)
        except (BridgeError, OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
        want = manifest.array_shape(p, run.steps)
        if a.dtype != np.dtype(p.dtype) or tuple(a.shape) != want:
            errors.append(f"probe {p.name}: {a.dtype} {list(a.shape)}, manifest says "
                          f"{p.dtype} {list(want)}")
    for name in sorted(set(run.doc.get("probes") or {}) - {p.name for p in manifest.probes}):
        errors.append(f"run {run.path.name}: probe {name} is not in the manifest")
    return errors, gaps


__all__ = ["EXECUTORS", "FORMAT", "STATUSES", "RunDir", "array_digest", "open_run",
           "problems", "read_prompt_state", "sha256_file", "write", "write_prompt_state"]
