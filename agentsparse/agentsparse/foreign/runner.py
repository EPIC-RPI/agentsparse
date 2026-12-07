"""One run of a job file on the card (``docs/foreign-xclbin.md``).

Order: read the xclbin (:func:`agentsparse.hwtools.xclbin.info`) and make the plan
(:func:`.job.plan`, no card yet); take the card lock; read the card as it is now and refuse
unless the xclbin's interface UUID is one the card's shell exposes
(:func:`~agentsparse.hwtools.xclbin.compatibility`); digest the input files (what the
helper is about to send); run the helper (``asp_xrun``) on the plan; digest the inputs
again (a file that changed while the helper read it fails the run: the digest would not be
what the kernel was given); read, still under the lock, which xclbin the card now holds
(:func:`agentsparse.results.card_identity.loaded_on_card`: its UUID must be the one of the
xclbin the record names, else the record's identity is UNVERIFIED); release the lock;
compare the outputs with the job's ``[expect]`` (each output whole: a file of another
length than the plan read is a failure, ``short`` or ``long``); write ``run.json`` and one
record (:mod:`.record`). The helper's exit status counts: a RESULT ``ok`` from a helper
that then exits non-zero is a failed run.

**Why a C++ helper and not pyxrt.** On this site's XRT (2.16) ``pyxrt`` is built for the
system Python 3.6 only, and it packs unsigned scalar arguments through a signed 32-bit int
(``harness/memory_path/host/xrt_shim.py``); the ctypes bindings beside it need five
patches and have no usable run API for a kernel's arguments (``xrtRunSetArg`` is
variadic). The XRT native C++ API (``xrt::device``, ``xrt::kernel``, ``xrt::run``,
``xrt::bo``) is what the vendor's own hosts use, takes any argument by index and size,
allocates each buffer in its argument's bank (``kernel.group_id``), and is what a
hand-written host for another group's kernel used successfully here. The helper
(``xrun.cpp``, about 370 lines) is compiled once with the system ``g++`` against the
site's XRT into
``$XDG_CACHE_HOME/agentsparse/xrun/<digest>/`` (digest of the source and the XRT
install); nothing is installed.

**Closed kernels** (``docs/foreign-xclbin.md``): a ``[memory]`` buffer is allocated on the
bank it names by memory index, before any argument buffer, and when the kernel addresses
the bank absolutely the helper refuses to start unless XRT placed it at the bank's base;
in raw mode the helper sets no argument and runs no ``xrt::run``: it writes the job's
registers, starts and polls the control register itself, and reads the job's registers
back into the RESULT line.

**The card lock.** The runner takes the workspace card lock itself (the runtime's rule,
``runtime/card.py``). ``--lock F`` on a host with a workspace lock W takes W first and then
F (:func:`agentsparse.runtime.card.card_locks`; before 2026-11-26 it took F alone, which
excluded none of W's users); on a host without one it takes F alone. Do not wrap ``asp
xclbin run`` in an outer ``flock`` of either file: a lock a parent holds is refused at
once, naming the way out. ``ASP_CARD_LOCK_HELD=1`` says the caller holds the workspace lock:
it is not taken again, and ``--lock F`` is still taken (the one rule of
``runtime.card.lock_held_by_caller``). The waits share ``lock_timeout_s``; past it the run
refuses, naming the holder. The record says which lock was held (``card_lock``): ``taken:
the workspace card lock``, ``taken: the workspace card lock and <file>``, ``taken: <file>``
(``--lock`` on a host without a workspace lock, or with the workspace lock held by the
caller, which the record adds), or ``not taken: ASP_CARD_LOCK_HELD=1 (a parent holds
it)``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools import xclbin as xb
from agentsparse.hwtools.xrt import parse_result_line

from . import job as jobmod

HELPER_SRC = Path(__file__).with_name("xrun.cpp")
HELPER_NAME = "asp_xrun"
BUILD_TIMEOUT_S = 300.0
LOCK_HELD_ENV = "ASP_CARD_LOCK_HELD"


class RunError(RuntimeError):
    """The run could not be made (no helper, card refused, lock held)."""


# ── the helper ───────────────────────────────────────────────────────────────────────


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "agentsparse" / "xrun"


def helper_digest(root: Path | None = None) -> str:
    """Digest of the helper source and the XRT install it links against."""
    root = root or xb.xrt_root()
    h = hashlib.sha256(HELPER_SRC.read_bytes())
    h.update(str(root).encode())
    hdr = (root / "include" / "xrt" / "xrt_kernel.h") if root else None
    if hdr and hdr.is_file():
        h.update(hdr.read_bytes())
    return h.hexdigest()[:16]


def build_helper(*, force: bool = False) -> Path:
    """The helper binary, compiled now when the cache has none for this source and XRT."""
    root = xb.xrt_root()
    if root is None or not (root / "include" / "xrt" / "xrt_kernel.h").is_file():
        raise RunError("XRT headers not found ($XILINX_XRT or the site's xbutil tree)")
    out_dir = cache_dir() / helper_digest(root)
    exe = out_dir / HELPER_NAME
    if exe.is_file() and not force:
        return exe
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{HELPER_NAME}.{os.getpid()}"
    r = launch.tool("g++", ["-O2", "-std=c++17", f"-I{root / 'include'}", str(HELPER_SRC),
                            "-o", str(tmp), f"-L{root / 'lib'}", "-lxrt_coreutil", "-luuid",
                            "-pthread", f"-Wl,-rpath,{root / 'lib'}"],
                    timeout=BUILD_TIMEOUT_S, log=out_dir / "build.log")
    if not r.ok or not tmp.is_file():
        raise RunError(f"building {HELPER_NAME} failed ({r.why()}); see {out_dir / 'build.log'}"
                       f"\n{r.tail(12)}")
    tmp.replace(exe)
    return exe


# ── the card lock ────────────────────────────────────────────────────────────────────


class CardLock:
    """The card locks of a run, held for the ``with`` block: the workspace lock, and a
    named one after it (:func:`agentsparse.runtime.card.card_locks`); none when a parent
    holds the card's lock (``ASP_CARD_LOCK_HELD=1``)."""

    def __init__(self, path: str | None = None, timeout_s: float = 600.0) -> None:
        from agentsparse.runtime.card import lock_held_by_caller, locks_to_take, workspace_lock

        # A named lock with no workspace lock configured is simply that file (before
        # 2026-11-26 it raised CardLockError: `asp xclbin run --lock F` failed on any host
        # without a site lock path); with one, the workspace lock is taken first, unless
        # the caller holds it (ASP_CARD_LOCK_HELD=1: then a named lock is still taken).
        self.caller_holds = lock_held_by_caller()
        self.paths = locks_to_take(path)
        self.path = self.paths[-1] if self.paths else (path or "")
        w = workspace_lock()
        self.workspace_path = w if w is not None and self.paths and \
            os.path.realpath(self.paths[0]) == os.path.realpath(w) else None
        self.workspace = self.workspace_path is not None
        self.timeout_s = timeout_s
        self.fds: list[int] = []
        self.waited_s = 0.0
        self.held = ""  #: what was held, for the record (``card_lock``)

    def _name(self, path: str) -> str:
        same = self.workspace_path is not None and \
            os.path.realpath(path) == os.path.realpath(self.workspace_path)
        return "the workspace card lock" if same else path

    def __enter__(self) -> CardLock:
        from agentsparse.runtime.card import take_locks  # the runtime sessions' loop

        by_parent = f"{LOCK_HELD_ENV}=1 (a parent holds it)"
        if not self.paths:
            self.held = f"not taken: {by_parent}"
            return self
        self.fds, self.waited_s = take_locks(self.paths, self.timeout_s, "xclbin", RunError)
        self.held = "taken: " + " and ".join(self._name(p) for p in self.paths) + \
            (f"; the workspace card lock not taken: {by_parent}" if self.caller_holds else "")
        return self

    def __exit__(self, *exc: Any) -> None:
        from agentsparse.runtime.card import release_locks

        fds, self.fds = self.fds, []
        release_locks(fds)


# ── a run ────────────────────────────────────────────────────────────────────────────


@dataclass
class Outcome:
    """What one run did: ``result`` is the helper's RESULT line; ``checks`` one entry per
    ``[expect]``; ``record`` the record written (None with ``record=False``)."""

    job: jobmod.Job
    info: dict[str, Any]
    compat: dict[str, Any]
    result: dict[str, Any]
    inputs: dict[str, str]
    inputs_sha256: str
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock_wait_s: float = 0.0
    card_lock: str = ""  #: which card lock the run held (:class:`CardLock`)
    helper: str = ""
    record: dict[str, Any] | None = None
    records_file: str | None = None
    started: str = ""  #: when the helper was started (ISO time), for the identity's check
    #: what the card held after the helper ran (``card_identity.loaded_on_card``)
    loaded: dict[str, Any] = field(default_factory=dict)

    @property
    def ran(self) -> bool:
        return bool(self.result.get("ok"))

    @property
    def ok(self) -> bool:
        return self.ran and all(c.get("equal") for c in self.checks.values())


def _sha256_range(path: Path, start: int = 0, length: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(start)
        left = length
        while left is None or left > 0:
            chunk = f.read(1 << 22 if left is None else min(1 << 22, left))
            if not chunk:
                break
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
    return h.hexdigest()


def input_digests(plan: jobmod.Plan) -> tuple[dict[str, str], str]:
    """sha256 of every byte range the run fills, by ``<buffer>@<offset>``, and one digest
    over all of them and the scalar bytes (what the kernel was given)."""
    per: dict[str, str] = {}
    for b in plan.buffers:
        for f in b.fills:
            per[f"{b.name}@{f.at}"] = _sha256_range(f.file, f.src, f.length)
    h = hashlib.sha256()
    for b in plan.buffers:
        h.update(f"{b.name}:{b.size};".encode())
    for k in sorted(per):
        h.update(f"{k}={per[k]};".encode())
    for name, _i, raw, _v in plan.scalars:
        h.update(f"{name}={raw.hex()};".encode())
    return per, h.hexdigest()


def filled_sha256(b: jobmod.PlanBuffer, r: jobmod.Read, length: int) -> str:
    """sha256 of the range ``r`` of buffer ``b`` as the plan filled it, before the kernel
    ran: zeros, then each fill in order (the helper's own order)."""
    data = bytearray(length)
    lo, hi = r.at, r.at + length
    for f in b.fills:
        n = f.length if f.length is not None else 0
        a, z = max(lo, f.at), min(hi, f.at + n)
        if a >= z:
            continue
        with f.file.open("rb") as fh:
            fh.seek(f.src + (a - f.at))
            data[a - lo:z - lo] = fh.read(z - a)
    return hashlib.sha256(data).hexdigest()


def outputs_changed(checks: dict[str, dict[str, Any]]) -> int:
    """How many equal outputs differ from what was filled into their own range: the
    checks that show the kernel wrote something (an equal output that is its own input
    would be equal had the kernel never run)."""
    return sum(1 for c in checks.values() if c.get("equal") and c.get("same_as_input") is False)


def check_outputs(job: jobmod.Job, plan: jobmod.Plan | None = None
                  ) -> dict[str, dict[str, Any]]:
    """Compare each ``[expect]`` output with its reference (bytes from ``at`` in the
    reference file, or a sha256). With ``plan``: an output of another size than the plan
    read (:meth:`.job.Plan.read_lengths`) is not equal (``short`` or ``long``), whatever
    its bytes; each check says whether the output is the same as what was filled into
    its range (``same_as_input``: then it would be equal had the kernel never run). A
    reference longer than ``at`` plus the output is compared by its prefix: the check
    says so (``reference_bytes``, ``why: prefix: ...``)."""
    planned = plan.read_lengths() if plan is not None else {}
    reads = {r.file.as_posix(): (b, r) for b in plan.buffers for r in b.reads} if plan else {}
    out: dict[str, dict[str, Any]] = {}
    for name, e in job.expect.items():
        got = job.outdir / name
        if not got.is_file():
            out[name] = {"equal": False, "why": "not written"}
            continue
        n = got.stat().st_size
        want = (planned or {}).get(name)
        if want is not None and n != want:
            out[name] = {"equal": False, "bytes": n, "planned_bytes": want,
                         "why": f"{'short' if n < want else 'long'}: {n} of {want} bytes"}
            continue
        digest = _sha256_range(got)
        same = {"same_as_input": digest == filled_sha256(*reads[name], n)} \
            if name in reads and want is not None else {}
        if "sha256" in e:
            out[name] = {"equal": digest == str(e["sha256"]).lower(), "bytes": n,
                         "sha256": digest, **({"planned_bytes": want} if want is not None
                                              else {}), **same}
            continue
        ref: Path = e["equals"]
        at = int(e.get("at", 0))
        if not ref.is_file() or ref.stat().st_size < at + n:
            out[name] = {"equal": False, "bytes": n, "why": f"reference {ref} has fewer than "
                         f"{at + n} bytes",
                         **({"reference_bytes": ref.stat().st_size} if ref.is_file() else {})}
            continue
        size = ref.stat().st_size
        equal = _sha256_range(ref, at, n) == digest
        entry: dict[str, Any] = {"equal": equal, "bytes": n, "reference": str(ref),
                                 "at": at, "reference_bytes": size, "sha256": digest, **same}
        if want is not None:
            entry["planned_bytes"] = want
        if size > at + n:
            entry["why"] = (f"prefix: {n} of {size - at} reference bytes"
                            + (f" from byte {at}" if at else ""))
        if not equal:
            entry["first_difference"] = _first_difference(got, ref, at)
        out[name] = entry
    return out


def _first_difference(got: Path, ref: Path, at: int) -> int | None:
    with got.open("rb") as a, ref.open("rb") as b:
        b.seek(at)
        pos = 0
        while True:
            x, y = a.read(1 << 20), b.read(1 << 20)
            if not x:
                return None
            if x != y[:len(x)]:
                return pos + next(i for i in range(len(x)) if i >= len(y) or x[i] != y[i])
            pos += len(x)


def _refuse_outdir(outdir: Path) -> None:
    """Run outputs never go into the framework's own checkout."""
    pkg_root = Path(__file__).resolve().parents[2]
    try:
        outdir.resolve().relative_to(pkg_root)
    except ValueError:
        return
    raise RunError(f"output directory {outdir} is inside the agentsparse checkout "
                   f"{pkg_root}: run outputs go beside the study or under a data directory")


def prepare(job: jobmod.Job, *, info: dict[str, Any] | None = None
            ) -> tuple[dict[str, Any], jobmod.Plan]:
    """The xclbin's view and the plan, without the card."""
    info = info or xb.info(job.xclbin)
    return info, jobmod.plan(job, info)


def _loaded(device: str, card: dict[str, Any] | None, sysfs: Path | None
            ) -> dict[str, Any]:
    """What the card holds now. A stand-in ``card`` (a test's ``xbutil``) stands in for the
    driver's files too: its device's ``loaded_xclbin``, unless ``sysfs`` is given."""
    from agentsparse.results.card_identity import loaded_on_card

    if card is not None and sysfs is None:
        dev = next((d for d in card.get("devices") or [] if d.get("bdf") == device), {})
        uuid = dev.get("loaded_xclbin")
        return {"device": device, "uuid": uuid} if uuid else {
            "device": device, "error": "the stand-in card names no loaded xclbin"}
    return loaded_on_card(device, sysfs=sysfs)


def run(job: jobmod.Job, *, lock_path: str | None = None, lock_timeout_s: float = 600.0,
        record: bool = True, helper: Path | None = None,
        info: dict[str, Any] | None = None, card: dict[str, Any] | None = None,
        sysfs: Path | None = None) -> Outcome:
    """Run ``job`` on the card (module docstring). ``helper``, ``info`` and ``card`` let a
    test stand in for the helper binary, ``xclbinutil`` and ``xbutil``; ``sysfs`` for the
    driver's files (default: the stand-in card's view, else ``/sys``)."""
    from agentsparse.results.card_identity import emulation_refusal

    from . import record as recmod

    if why := emulation_refusal():  # an emulator's numbers are never card evidence
        raise RunError(why)
    _refuse_outdir(job.outdir)
    if record:
        recmod.check(job)  # a [record] that contradicts its study: refused before the card
    info, plan = prepare(job, info=info)
    exe = helper or build_helper()
    job.outdir.mkdir(parents=True, exist_ok=True)
    for b in plan.buffers:  # an output of an earlier run is never taken for this one's
        for rd in b.reads:
            (job.outdir / rd.file).unlink(missing_ok=True)
    with CardLock(lock_path, lock_timeout_s) as lock:
        state = card if card is not None else xb.card_state()
        compat = xb.compatibility(info, state, job.device)
        compat["xrt"] = state.get("xrt")
        if not compat.get("loadable"):
            raise RunError(f"refused before loading: {compat.get('why')} "
                           f"(xclbin {job.xclbin})")
        plan_file = job.outdir / "plan.tsv"
        plan_file.write_text("\n".join(plan.lines(job.xclbin, compat["device"], job.timeout_s,
                                                  job.outdir)) + "\n")
        # what is sent, at send time: after the lock wait, right before the helper reads
        # the files, and again once it has (a file rewritten in between fails the run)
        per, inputs_digest = input_digests(plan)
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        r = launch.program(exe, [str(plan_file)], env=xb.xrt_env(),
                           timeout=job.timeout_s + 600, log=job.outdir / "xrun.log")
        per_after, after_digest = input_digests(plan)
        # still under the lock: no other run can have loaded another bitstream since
        loaded = _loaded(compat["device"], card, sysfs)
    result, why = parse_result_line(r.output)
    if result is None:
        result = {"ok": False, "error": f"{why}: {r.why() or 'no RESULT'}"}
    result = _judged(result, r, per, per_after)
    out = Outcome(job=job, info=info, compat=compat, result=result, inputs=per,
                  inputs_sha256=inputs_digest, lock_wait_s=round(lock.waited_s, 3),
                  card_lock=lock.held,
                  helper=f"{HELPER_NAME} {Path(exe).parent.name}", started=started,
                  loaded=loaded)
    if out.ran:
        out.checks = check_outputs(job, plan)
    if record:
        rec, path = recmod.write(out, plan)
        out.record, out.records_file = rec, str(path)
    (job.outdir / "run.json").write_text(json.dumps(summary(out, plan), indent=1) + "\n")
    return out


def _judged(result: dict[str, Any], r: launch.Run, before: dict[str, str],
            after: dict[str, str]) -> dict[str, Any]:
    """The helper's RESULT, failed when the helper did not exit 0 (a crash after an ``ok``
    line) or when an input file changed while it ran."""
    out = dict(result, helper_exit=r.returncode)
    problems = []
    if r.returncode is None:
        problems.append(f"the helper did not exit normally ({r.why()})")
    elif r.returncode != 0 and (result.get("ok") or r.returncode not in (1, 2)):
        # 1 and 2 are the helper's own refusals (usage, `fail`), said in its RESULT line
        problems.append(f"the helper exited {r.returncode}"
                        + (" after a RESULT line saying ok" if result.get("ok") else ""))
    changed = sorted(k for k in before if after.get(k) != before[k])
    if changed:
        problems.append(f"input(s) {', '.join(changed)} changed while the helper ran: the "
                        "bytes the kernel was given are not known")
    if problems:
        out["ok"] = False
        out["error"] = "; ".join(([str(result["error"])] if result.get("error") else [])
                                 + problems)
    return out


def summary(out: Outcome, plan: jobmod.Plan) -> dict[str, Any]:
    """``run.json``: everything a later reader needs to say what ran."""
    inf = out.info
    return {
        "job": str(out.job.path), "job_sha256": out.job.sha256, "name": out.job.name,
        "xclbin": inf.get("path"), "xclbin_sha256": inf.get("sha256"),
        "xclbin_uuid": inf.get("xclbin_uuid"), "kernel": plan.kernel,
        "instance": plan.instance, "kernel_clock": inf.get("kernel_clock"),
        "compatibility": out.compat, "loaded_after_run": out.loaded,
        "helper": out.helper, "lock_wait_s": out.lock_wait_s, "card_lock": out.card_lock,
        "xclbin_warnings": list(inf.get("warnings") or []),
        "result": out.result, "checks": out.checks, "inputs": out.inputs,
        **({"outputs_changed": outputs_changed(out.checks)} if out.checks else {}),
        "inputs_sha256": out.inputs_sha256,
        "mode": plan.mode,
        "buffers": [{"name": b.name, "arg": b.index, "bytes": b.size, "memory": b.memory,
                     **({"placed_on": b.memory} if b.placed else {}),
                     **({"must_be_at": b.must_be_at} if b.must_be_at is not None else {}),
                     **({"also_args": [a for a, _ in b.aliases]} if b.aliases else {}),
                     **({"address": out.result["addresses"][b.name]}
                        if b.name in (out.result.get("addresses") or {}) else {})}
                    for b in plan.buffers],
        "scalars": {n: v for n, _i, _r, v in plan.scalars},
        "unset": plan.unset, "unset_why": out.job.unset_why or None,
        "registers": out.result.get("registers"),
        "record": (out.record or {}).get("id"), "records_file": out.records_file,
    }
