"""The record of a run a foreign host program made (``asp xclbin record --host-log``).

Some designs run on the card only through their own host program, closed or not ours to
change. Its run leaves a log; this importer turns one log into one ``harness = foreign``
record, beside the records ``asp xclbin run`` writes for the same bitstream, so the two
can be read side by side (``docs/foreign-xclbin.md``, "A run made by another host").

What the record says ran (``tools``, all strings): the card identity of the xclbin
(:func:`agentsparse.results.card_identity.card_identity`, read now from the file named:
its sha256, UUID, clocks), ``identity_source = host log``, ``card_xclbin_check = not made:
...`` (the card was not read while that program ran: the importer cannot know what it
held), ``host_log_names_xclbin``, ``host_binary`` and ``host_sha256`` (the program that
ran), ``host_log`` and ``host_log_sha256``, ``host_command`` when given, and the marker
``foreign_host_run = 1``.

**What ran rests on the log.** The card was not read, so the only witness of which xclbin
the program loaded is its log. ``host_log_names_xclbin`` says what the log names:
``uuid`` (the xclbin's UUID, in any spelling); ``yes`` (every ``.xclbin`` path the log
names exists here, relative ones from the log's directory, with the sha256 of the xclbin
named on the command line); ``name only`` (the log names its file name by a path that
does not exist here, so the bytes cannot be compared); ``other: <path> differs`` or
``other: <path>`` (another file, or another name, alone or beside this one); or ``no``.
Only ``uuid`` and ``yes`` leave the identity verified; ``name only``, ``other`` and ``no``
make it UNVERIFIED with the reason (the file named on the command line is the caller's
word, not what the log says ran).

Numbers come from the log by the patterns the caller gives (``--metric NAME UNIT REGEX``:
the first match of REGEX, multi-line, its first group; ``--scale NAME FACTOR`` to convert,
say ns to us), and the output checks from two patterns counted over the log's lines
(``--pass``, ``--fail``): ``outputs_checked``, ``outputs_equal``, ``bit_exact`` and
``link = function``, else ``behaviour``. A metric pattern that matches nothing refuses
the import: a record never silently lacks a number its maker asked for. ``ok`` is false
when a fail line was found (with or without ``--pass``), or ``--pass`` was given and no
pass line was found.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import study as _study
from agentsparse.results import records as rec_mod

MARK = "foreign_host_run"


class HostLogError(ValueError):
    """The log cannot be imported as asked; ``problems`` lists each reason."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass
class Metric:
    name: str
    unit: str
    pattern: str
    scale: float = 1.0


@dataclass
class HostRun:
    """What the caller says about the run (the CLI's arguments)."""

    log: Path
    xclbin: Path
    host_binary: Path
    metrics: list[Metric] = field(default_factory=list)
    passed: str | None = None
    failed: str | None = None
    kernel: str | None = None
    command: str | None = None
    started: str | None = None
    to: Path | None = None
    study: str | None = None
    visibility: str | None = None
    variant: str | None = None
    workload: str | None = None
    note: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _number(text: str) -> int | float:
    t = text.replace(",", "").strip()
    try:
        return int(t, 0)
    except ValueError:
        return float(t)


def parse(text: str, run: HostRun) -> tuple[dict[str, Any], list[str]]:
    """The metrics and checks of ``text`` (module docstring) and the problems found."""
    problems: list[str] = []
    metrics: dict[str, Any] = {}
    for m in run.metrics:
        try:
            rx = re.compile(m.pattern, re.M)
        except re.error as exc:
            problems.append(f"metric {m.name}: bad pattern {m.pattern!r} ({exc})")
            continue
        hit = rx.search(text)
        if hit is None:
            problems.append(f"metric {m.name}: {m.pattern!r} matches nothing in the log")
            continue
        raw = hit.group(1) if rx.groups else hit.group(0)
        try:
            v = _number(raw)
        except ValueError:
            problems.append(f"metric {m.name}: {raw!r} is not a number")
            continue
        if m.scale != 1.0:
            v = round(v * m.scale, 6)
        metrics[m.name] = (v, m.unit)
    checks: dict[str, int] = {}
    for key, pat in (("passed", run.passed), ("failed", run.failed)):
        if pat:
            try:
                rx = re.compile(pat)
            except re.error as exc:
                problems.append(f"--{key[:4]}: bad pattern {pat!r} ({exc})")
                continue
            checks[key] = sum(1 for line in text.splitlines() if rx.search(line))
    if run.passed:
        p, f = checks.get("passed", 0), checks.get("failed", 0)
        metrics.update(outputs_checked=(p + f, "count"), outputs_equal=(p, "count"),
                       bit_exact=p > 0 and f == 0)
    return metrics, problems


def _search(pattern: str, line: str) -> bool:
    try:
        return re.search(pattern, line) is not None
    except re.error:
        return False  # parse() said so


def log_names(text: str, xclbin: Path, uuid: str | None, base: Path | None = None) -> str:
    """What ``text`` (a host log) says was loaded (module docstring, "What ran rests on the
    log"): ``uuid``; ``yes`` (every ``.xclbin`` path the log names exists, relative paths
    from ``base``, and has the sha256 of ``xclbin``); ``name only`` (the log names
    ``xclbin``'s file name by a path that does not exist here: its bytes cannot be
    compared); ``other: <path> differs`` or ``other: <path>`` (another file or name); or
    ``no``."""
    from agentsparse.hwtools.xclbin import norm_uuid

    want = norm_uuid(uuid or "")
    if want and any(norm_uuid(u) == want for u in re.findall(
            r"[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}",
            text)):
        return "uuid"
    named = [f for f in dict.fromkeys(re.findall(r"[^\s'\"=:,;()<>]*\.xclbin\b", text))
             if Path(f).name]
    digest = _sha256(xclbin)
    same, name_only, others = False, False, []
    for f in named:
        p = Path(f).expanduser()
        if not p.is_absolute() and base is not None:
            p = base / p
        if p.is_file():
            if _sha256(p) == digest:
                same = True
            else:
                others.append(f"{f} differs")
        elif Path(f).name == xclbin.name:
            name_only = True
        else:
            others.append(f)
    if others:
        return "other: " + ", ".join(others)
    return "yes" if same else "name only" if name_only else "no"


def _target(run: HostRun) -> tuple[Path, Path | None]:
    to = run.to
    if to is None:
        try:
            root = _study.find_root(Path.cwd())
        except _study.StudyError:
            raise HostLogError(["say where the record goes (--to a records file or a study)"]
                               ) from None
        return root, root
    if to.suffix == ".jsonl":
        try:
            return to, _study.find_root(to.parent)
        except _study.StudyError:
            return to, None
    return to, to


def build(run: HostRun, *, info: dict[str, Any] | None = None) -> tuple[dict[str, Any], Path]:
    """The record of ``run``, validated, and where it goes. Raises :class:`HostLogError`."""
    from agentsparse.results.card_identity import card_identity

    problems = [f"no such {what}: {p}" for what, p in (
        ("host log", run.log), ("xclbin", run.xclbin), ("host binary", run.host_binary))
        if not p.is_file()]
    if problems:
        raise HostLogError(problems)
    text = run.log.read_text(errors="replace")
    metrics, problems = parse(text, run)
    target, study_dir = _target(run)
    if study_dir is not None:
        try:
            st = _study.load(study_dir)
        except _study.StudyError as exc:
            problems.append(f"--to: {exc}")
        else:
            if run.study and run.study != st.name:
                problems.append(f"--study {run.study!r} is not the study the record goes into "
                                f"({st.name!r})")
            if run.visibility and run.visibility != st.visibility:
                problems.append(f"--visibility {run.visibility!r} contradicts study "
                                f"{st.name!r} ({st.visibility})")
    if info is None:
        from agentsparse.hwtools import xclbin as xb

        try:
            info = xb.info(run.xclbin)
        except xb.XclbinError as exc:
            problems.append(f"xclbin: {exc}")
            info = {}
    kernels = [k["name"] for k in info.get("kernels") or []]
    kernel = run.kernel or (kernels[0] if len(kernels) == 1 else None)
    if kernel is None:
        problems.append(f"name the kernel (--kernel; the xclbin has {kernels})")
    elif kernels and kernel not in kernels:
        problems.append(f"--kernel {kernel!r} is not in the xclbin ({kernels})")
    if problems:
        raise HostLogError(problems)
    ident = card_identity(run.xclbin, info=info or None, sha256=info.get("sha256"),
                          started=run.started)
    ident["card_xclbin_check"] = ("not made: imported from the log of a foreign host "
                                  "program; the card was not read while it ran")
    names = log_names(text, run.xclbin, ident.get("xclbin_uuid"), run.log.parent)
    if names not in ("uuid", "yes"):
        why = (f"the host log names {names[len('other: '):]}, not {run.xclbin}"
               if names.startswith("other") else
               f"the host log names {run.xclbin.name} only by a path that does not exist "
               "here: its bytes cannot be compared with the xclbin named"
               if names == "name only" else
               f"the host log names neither {run.xclbin.name} nor its UUID")
        prior = ident.get("identity_unverified", "")
        ident.update(identity_verified="false",
                     identity_unverified=f"{prior}; {why}" if prior else why)
    tools: dict[str, str] = {
        MARK: "1", **ident, "identity_source": "host log", "kernel": str(kernel),
        "host_log_names_xclbin": names,
        "host_binary": str(run.host_binary), "host_sha256": _sha256(run.host_binary),
        "host_log": str(run.log), "host_log_sha256": _sha256(run.log)}
    if run.command:
        tools["host_command"] = run.command
    params: dict[str, Any] = dict(run.params)
    if ident.get("clk_mhz"):
        params.setdefault("clk_mhz", float(ident["clk_mhz"]))
    failed = sum(1 for line in text.splitlines() if run.failed and _search(run.failed, line))
    ok = (bool(metrics.get("bit_exact", True)) if run.passed else True) and not failed
    note = run.note or ""
    if failed:
        note = (note + "; " if note else "") + f"{failed} line(s) matched --fail"
    if ident.get("identity_unverified"):
        note = f"IDENTITY UNVERIFIED ({ident['identity_unverified']})" + (
            f"; {note}" if note else "")
    kw: dict[str, Any] = {"unit": kernel, "harness": "foreign"}
    if study_dir is None:
        kw |= {"study": run.study or "foreign", "visibility": run.visibility or "private"}
    rec = rec_mod.record(
        study_dir, link="function" if run.passed else "behaviour", tier="fpga",
        metrics=metrics, tools=tools, params=params, variant=run.variant,
        role="candidate", estimated=False, ok=ok,
        workload=run.workload or f"{run.host_binary.name} run, log {run.log.name}",
        artifacts=[str(run.log)], note=note or None, **kw)
    return rec, target


def write(run: HostRun, *, info: dict[str, Any] | None = None) -> tuple[dict[str, Any], Path]:
    """Build the record and append it (``results.append``)."""
    rec, target = build(run, info=info)
    return rec, rec_mod.append(target, rec)
