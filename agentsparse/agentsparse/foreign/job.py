"""The job file of a foreign-xclbin run, and the plan it makes against the xclbin.

A job (TOML, or JSON with the same keys) names everything one kernel run needs; relative
paths are relative to the job file::

    xclbin = "/path/to/grid_scan.xclbin"
    kernel = "GridScan"             # optional when the xclbin has one kernel
    device = 0                      # index into xbutil's device list, or a BDF
    timeout_s = 60                  # the kernel's start-to-done limit
    outdir = "out/scan"             # default out/<job file stem>, beside the job; in a
                                    # study results/foreign/<stem> (see [record])

    [buffers.cfg]                   # one table per buffer argument, by argument name
    file = "img/cfg.bin"            # filled from offset 0; size defaults to the file's
    [buffers.src]
    size = 805306368                # bytes; zero-filled where no fill reaches
    fill = [{file = "img/rows.bin", at = 0}]        # at: buffer offset; from, length:
    read = "rows_back.bin"                          #   of the file (default all of it)
    [buffers.dst]
    size = 1048576
    read = [{file = "sorted.bin"}, {file = "head.bin", at = 40, length = 8}]

    [scalars]
    n_rows = 4096                   # packed by the argument's declared type and size
    scale = {value = 0.5, type = "float"}   # a type when the xclbin's is not plain

    [expect]                        # output file -> what it must equal, whole: an output
                                    # of another length than its read is a failure
    "sorted.bin" = {equals = "/ref/sorted.bin"}       # bytes; at: offset in the reference
    "rows_back.bin" = {sha256 = "..."}                # 64 hex digits; no `at`, no `equals`

    [record]                        # optional; default: the study the job file (else
                                    # the working directory) is in, else
                                    # <outdir>/records.jsonl
    to = "/path/to/records.jsonl"   # a records file, or a study directory
    study = "bringup"               # with no study at `to`; visibility default private
    workload = "4096 rows, one pass"

Every buffer argument of the kernel must be given (an unset buffer argument would hand
the kernel address 0), and every scalar. Buffers are checked against the size of the
memory they are connected to, all buffers of one memory together: an argument connected
to a group of banks (``sp=K.arg:HBM[20:24]``, which the xclbin lists as five memories of
the argument) is checked against the five banks' sizes summed, and buffers on groups
that share a bank against the banks of all of them.

Two arguments may name one buffer (a kernel that reads and writes the same memory
through two ports, ``rd`` and ``wr`` on ``HBM[1]``)::

    [buffers.rd]
    size = 8388608
    [buffers.wr]
    same_as = "rd"          # the same buffer object set on this argument too

The shared buffer is allocated once, in the memory of the argument that gives it; the
other argument must reach every bank of that memory (its own memories include them), and
its table holds ``same_as`` only.

**Kernels the metadata does not describe** (a closed design whose host program is all the
documentation; ``docs/foreign-xclbin.md``, "Closed kernels"). Four additions, each used
only when the job says so:

    addressing = "absolute"         # the kernel reaches its banks as bank base + offset

    [memory."HBM[15]"]              # a buffer placed on a named bank, not on an argument
    size = 268435456                # same keys as [buffers.*]: size, file, fill, read
    fill = [{file = "img/in15.bin", at = 0}]
    read = {file = "out15.bin", at = 0, length = 3432704}
    [memory.inst0]
    bank = "bank1"                  # the bank, when the table's name is not one
    absolute = false                # its address goes to the kernel by a register write
    file = "img/inst0.bin"

    [unset]                         # arguments the job leaves unset, and why
    buffers = ["m_axi_d0"]          # only buffer arguments without an address register
    scalars = ["STATUS0"]           #   (offset 0); scalars that are control or status
    why = "status registers; data ports addressed absolutely"

    [raw]                           # raw-register mode: no argument is set, no xrt::run
    kernel = "ctl_krnl"             # both required: the kernel and the xclbin the
    xclbin_sha256 = "7182...bca6"   #   register list was written for
    writes = [{offset = 0x18, low = "inst0"}, {offset = 0x1c, high = "inst0"},
              {offset = 0x04, value = 1}]
    start = {offset = 0x0, value = 1}       # the default
    done = {offset = 0x0, mask = 0x2}       # the default: poll until (word & mask) == mask
    after = [{offset = 0xc, value = 3}]     # written once done is seen
    read = [{offset = 0x28, name = "cycles", metric = "cycles", unit = "count"}]
    standard_control = true                 # 0x0 is an HLS control word (start, done,
                                            #   idle at bit 2): checked idle before a run

With ``addressing = "absolute"`` every ``[memory]`` buffer (unless ``absolute = false``)
must be allocated at its bank's base address: the helper compares the address XRT gives
with the base the xclbin declares and refuses to start the kernel when they differ. A
``[memory]`` buffer that is neither absolute nor named by a raw register write is refused
(nothing would tell the kernel where it is). ``timeout_s`` is the raw poll's time limit.

In raw mode every ``[buffers]`` table must be named by a raw register write too (no
argument is set: nothing else tells the kernel where the buffer is; an ``after`` write,
made once the kernel is done, tells it nothing), ``same_as`` is refused (it sets an
argument), a ``writes`` entry at the start offset is refused (``start`` writes it), a
buffer that may sit above 4 GiB needs its ``high`` word written as well as its ``low``,
and a register read may not take a metric name the runner records itself
(:data:`RESERVED_METRICS`). In args mode two arguments the job sets may not have
overlapping register declarations (put one in ``[unset]``). ``[record] link =
"function"`` needs an ``[expect]``; ``timeout_s`` is at least 0.001.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

JOB_KEYS = {"xclbin", "kernel", "device", "timeout_s", "outdir", "name", "buffers",
            "scalars", "expect", "record", "addressing", "memory", "unset", "raw"}
BUFFER_KEYS = {"size", "file", "fill", "read"}
ARG_BUFFER_KEYS = BUFFER_KEYS | {"same_as"}
MEMORY_KEYS = BUFFER_KEYS | {"bank", "absolute"}
UNSET_KEYS = {"buffers", "scalars", "why"}
RAW_KEYS = {"kernel", "xclbin_sha256", "writes", "start", "done", "after", "read",
            "standard_control"}
#: the HLS control word (``ap_ctrl_hs`` / ``ap_ctrl_chain``): its offset and idle bit, read
#: before every args-mode run and every raw run that declares ``standard_control``
CONTROL_WORD = (0x0, 0x4)
ADDRESSING = ("pointer", "absolute")
#: the control port's address range a raw register access must stay inside
REG_SPACE = 0x10000
RECORD_KEYS = {"to", "study", "visibility", "unit", "variant", "role", "workload", "note",
               "link"}
DEFAULT_TIMEOUT_S = 60.0
MIN_BUFFER = 4096
EXPECT_KEYS = ({"equals", "at"}, {"sha256"})
#: metric names the runner's record writes itself (``record.py``): a raw register read may
#: not take one (it would replace a measured value, or give ``bit_exact`` a number)
RESERVED_METRICS = frozenset({"xclbin_load_us", "alloc_us", "fill_us", "h2d_us", "kernel_us",
                              "d2h_us", "write_us", "total_us", "bytes_to_device",
                              "bytes_from_device", "bit_exact", "outputs_checked",
                              "outputs_equal", "outputs_changed", "done_polls"})


class JobError(ValueError):
    """The job file is wrong, or does not fit the xclbin; ``problems`` lists each."""

    def __init__(self, problems: list[str], where: str = "") -> None:
        self.problems = problems
        super().__init__((f"{where}: " if where else "") + "; ".join(problems))


@dataclass
class Fill:
    file: Path
    at: int = 0
    src: int = 0  # offset in the file
    length: int | None = None  # bytes of the file (None: to its end)


@dataclass
class Read:
    file: Path
    at: int = 0
    length: int | None = None  # None: to the end of the buffer


@dataclass
class Buffer:
    name: str
    size: int | None = None
    fills: list[Fill] = field(default_factory=list)
    reads: list[Read] = field(default_factory=list)
    #: a ``[memory]`` buffer: the bank it is placed on, and whether the kernel addresses it
    #: absolutely (None: the job's ``addressing``)
    bank: str | None = None
    absolute: bool | None = None
    #: a buffer argument that is another argument's buffer (``same_as = "<argument>"``)
    same_as: str | None = None


@dataclass
class RegWrite:
    offset: int
    value: int | None = None  # a word, or the low / high word of a buffer's address
    low: str | None = None
    high: str | None = None


@dataclass
class RegRead:
    offset: int
    name: str
    metric: str | None = None
    unit: str = "word"


@dataclass
class Raw:
    """The raw-register mode (module docstring)."""

    kernel: str
    xclbin_sha256: str
    writes: list[RegWrite]
    start: tuple[int, int] = (0x0, 0x1)  # offset, value
    done: tuple[int, int] = (0x0, 0x2)  # offset, mask
    after: list[RegWrite] = field(default_factory=list)
    reads: list[RegRead] = field(default_factory=list)
    #: the word at 0x0 is an HLS control word (idle at bit 2): read before the buffers are
    #: filled, the run refused unless idle
    standard_control: bool = False


@dataclass
class Job:
    path: Path
    sha256: str
    xclbin: Path
    kernel: str | None
    device: str | int
    timeout_s: float
    outdir: Path
    name: str
    buffers: dict[str, Buffer]
    scalars: dict[str, Any]
    expect: dict[str, dict[str, Any]]
    record: dict[str, Any]
    #: the study the run records into when ``[record] to`` is not given (:func:`study_of`)
    study: Path | None = None
    addressing: str = "pointer"
    memory: dict[str, Buffer] = field(default_factory=dict)
    unset_buffers: list[str] = field(default_factory=list)
    unset_scalars: list[str] = field(default_factory=list)
    unset_why: str = ""
    raw: Raw | None = None


def study_of(path: Path, record: dict[str, Any]) -> Path | None:
    """The study a job records into by default: none when ``[record] to`` names a
    target, else the study at or above the job file, else the one at or above the working
    directory."""
    from agentsparse import study as _study

    if record.get("to") is not None:
        return None
    for start in (path.parent, Path.cwd()):
        try:
            return _study.find_root(start)
        except _study.StudyError:
            continue
    return None


def _load(path: Path) -> dict[str, Any]:
    text = path.read_bytes()
    if path.suffix == ".json":
        return json.loads(text)
    import tomllib

    return tomllib.loads(text.decode())


def _int(v: Any, what: str, problems: list[str]) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        problems.append(f"{what} must be a whole number >= 0, got {v!r}")
        return None
    return v


def load(path: str | Path) -> Job:
    """Read and check a job file (its structure; :func:`plan` checks it against the
    xclbin)."""
    path = Path(path).resolve()
    raw_bytes = path.read_bytes()
    try:
        raw = _load(path)
    except Exception as exc:  # tomllib / json errors
        raise JobError([f"cannot parse: {exc}"], str(path)) from exc
    base = path.parent
    problems: list[str] = []
    for k in sorted(set(raw) - JOB_KEYS):
        problems.append(f"unknown key {k!r} (known: {sorted(JOB_KEYS)})")

    def p(v: Any) -> Path:
        q = Path(str(v)).expanduser()
        return q if q.is_absolute() else base / q

    if "xclbin" not in raw:
        problems.append("xclbin is required")

    def table(where: str, name: str, spec: Any, known: set[str]) -> Buffer | None:
        if not isinstance(spec, dict):
            problems.append(f"{where}.{name} must be a table")
            return None
        for k in sorted(set(spec) - known):
            problems.append(f"{where}.{name}: unknown key {k!r} (known: {sorted(known)})")
        b = Buffer(name)
        if "size" in spec:
            b.size = _int(spec["size"], f"{where}.{name}.size", problems)
        if "file" in spec:
            b.fills.append(Fill(p(spec["file"])))
        for i, f in enumerate(spec.get("fill") or []):
            if isinstance(f, str):
                f = {"file": f}
            if not isinstance(f, dict) or "file" not in f:
                problems.append(f"{where}.{name}.fill[{i}] needs a file")
                continue
            ln = f.get("length")
            b.fills.append(Fill(p(f["file"]), _int(f.get("at", 0), "at", problems) or 0,
                                _int(f.get("from", 0), "from", problems) or 0,
                                None if ln is None else _int(ln, "length", problems)))
        reads = spec.get("read") or []
        for i, r in enumerate([reads] if isinstance(reads, str | dict) else reads):
            if isinstance(r, str):
                r = {"file": r}
            if not isinstance(r, dict) or "file" not in r:
                problems.append(f"{where}.{name}.read[{i}] needs a file")
                continue
            ln = r.get("length")
            b.reads.append(Read(Path(str(r["file"])), _int(r.get("at", 0), "at", problems) or 0,
                                None if ln is None else _int(ln, "length", problems)))
        return b

    buffers: dict[str, Buffer] = {}
    for name, spec in (raw.get("buffers") or {}).items():
        b = table("buffers", name, spec, ARG_BUFFER_KEYS)
        if b is None:
            continue
        if "same_as" in spec:
            if set(spec) != {"same_as"}:
                problems.append(f"buffers.{name}: same_as names another argument's buffer; "
                                "its size, fills and reads are given there "
                                f"(also given here: {sorted(set(spec) - {'same_as'})})")
            b.same_as = str(spec["same_as"])
        buffers[name] = b
    for name, b in buffers.items():
        if b.same_as is None:
            continue
        other = buffers.get(b.same_as)
        if other is None:
            problems.append(f"buffers.{name}.same_as: no [buffers.{b.same_as}] in the job")
        elif other.same_as is not None:
            problems.append(f"buffers.{name}.same_as: {b.same_as} is itself same_as "
                            f"{other.same_as}; name the buffer that is given")
    memory: dict[str, Buffer] = {}
    for name, spec in (raw.get("memory") or {}).items():
        b = table("memory", name, spec, MEMORY_KEYS)
        if b is None:
            continue
        b.bank = str(spec.get("bank", name))
        if "absolute" in spec:
            if not isinstance(spec["absolute"], bool):
                problems.append(f"memory.{name}.absolute must be true or false")
            b.absolute = bool(spec["absolute"])
        if name in buffers:
            problems.append(f"memory.{name}: a buffer argument has the same name; name the "
                            "table otherwise and give bank = ...")
        memory[name] = b
    addressing = raw.get("addressing", "pointer")
    if addressing not in ADDRESSING:
        problems.append(f"addressing must be one of {list(ADDRESSING)}, got {addressing!r}")
    unset = raw.get("unset") or {}
    if not isinstance(unset, dict):
        problems.append("unset must be a table (buffers, scalars, why)")
        unset = {}
    for k in sorted(set(unset) - UNSET_KEYS):
        problems.append(f"unset: unknown key {k!r} (known: {sorted(UNSET_KEYS)})")
    un_b, un_s = list(unset.get("buffers") or []), list(unset.get("scalars") or [])
    if (un_b or un_s) and not str(unset.get("why") or "").strip():
        problems.append("unset: say why the arguments are left unset (why = ...)")
    rawmode = _raw(raw.get("raw"), problems)
    if rawmode is not None and raw.get("scalars"):
        problems.append("raw mode sets no argument: write the scalars as registers "
                        "([raw] writes) instead of [scalars]")
    if rawmode is not None and (un_b or un_s):
        problems.append("raw mode sets no argument: [unset] has no meaning there")
    record = dict(raw.get("record") or {})
    for k in sorted(set(record) - RECORD_KEYS):
        problems.append(f"record: unknown key {k!r} (known: {sorted(RECORD_KEYS)})")
    if "to" in record:
        record["to"] = p(record["to"])
    expect = {}
    for out_name, e in (raw.get("expect") or {}).items():
        if not isinstance(e, dict) or not ({"equals", "sha256"} & set(e)):
            problems.append(f"expect.{out_name} needs equals = FILE or sha256 = HEX")
            continue
        e = dict(e)
        where = f"expect.{out_name}"
        if {"equals", "sha256"} <= set(e):
            problems.append(f"{where}: give equals or sha256, not both")
            continue
        known = EXPECT_KEYS[0] if "equals" in e else EXPECT_KEYS[1]
        if "sha256" in e and "at" in e:
            problems.append(f"{where}: at has no meaning with sha256 (the digest is of the "
                            "whole output)")
            continue
        for k in sorted(set(e) - known):
            problems.append(f"{where}: unknown key {k!r} (known: {sorted(known)})")
        if "sha256" in e:
            digest = str(e["sha256"]).lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                problems.append(f"{where}: sha256 must be 64 hex digits, got {e['sha256']!r}")
            e["sha256"] = digest
        if "equals" in e:
            e["equals"] = p(e["equals"])
            if "at" in e:
                _int(e["at"], f"{where}.at", problems)
        expect[out_name] = e
    if record.get("link") == "function" and not expect:
        problems.append('record: link = "function" needs an [expect]: a function record '
                        "says what its outputs were compared with")
    every = [*buffers.values(), *memory.values()]
    outs = {r.file.as_posix() for b in every for r in b.reads}
    for out_name in expect:
        if out_name not in outs:
            problems.append(f"expect.{out_name}: no buffer reads into {out_name!r}")
    if len(outs) != sum(len(b.reads) for b in every):
        problems.append("two reads write the same output file")
    if rawmode is not None:
        names = set(buffers) | set(memory)
        for w in rawmode.writes + rawmode.after:
            for ref in (w.low, w.high):
                if ref is not None and ref not in names:
                    problems.append(f"raw: register 0x{w.offset:x} takes the address of "
                                    f"{ref!r}, which is no [buffers] or [memory] table")
    # what tells the kernel where a buffer is: a write before the start (an `after` write
    # comes once the kernel is done)
    addressed = {r for w in (rawmode.writes if rawmode else []) for r in (w.low, w.high) if r}
    if rawmode is not None:
        for name, b in buffers.items():
            if b.same_as is not None:
                problems.append(f"buffers.{name}: same_as sets an argument: raw mode sets "
                                "none (give the kernel the buffer's address by a raw write)")
            elif name not in addressed:
                problems.append(f"buffers.{name}: the kernel is never told where it is (raw "
                                "mode sets no argument, and no raw register write takes its "
                                "address)")
    for name, b in memory.items():
        absolute = b.absolute if b.absolute is not None else addressing == "absolute"
        if not absolute and name not in addressed:
            problems.append(f"memory.{name}: the kernel is never told where it is (not "
                            "absolute, and no raw register write takes its address): set "
                            "addressing = \"absolute\" if the kernel addresses the bank itself")
    for o in outs:
        if Path(o).is_absolute() or ".." in Path(o).parts:
            problems.append(f"read file {o!r} must be a plain name inside the output directory")
    timeout = raw.get("timeout_s", DEFAULT_TIMEOUT_S)
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or not timeout > 0:
        problems.append(f"timeout_s must be a number of seconds > 0, got {timeout!r}")
    elif timeout < 0.001:
        problems.append(f"timeout_s {timeout!r} is below the helper's 1 ms resolution "
                        "(it waits in whole milliseconds): give at least 0.001")
    if problems:
        raise JobError(problems, str(path))
    study = study_of(path, record)
    outdir = p(raw["outdir"]) if "outdir" in raw else (
        study / "results" / "foreign" / path.stem if study else base / "out" / path.stem)
    return Job(path=path, sha256=hashlib.sha256(raw_bytes).hexdigest(),
               xclbin=p(raw["xclbin"]), kernel=raw.get("kernel"),
               device=raw.get("device", 0), timeout_s=float(timeout),
               outdir=outdir,
               name=str(raw.get("name", path.stem)), buffers=buffers,
               scalars=dict(raw.get("scalars") or {}), expect=expect, record=record,
               study=study, addressing=addressing, memory=memory,
               unset_buffers=[str(x) for x in un_b], unset_scalars=[str(x) for x in un_s],
               unset_why=str(unset.get("why") or ""), raw=rawmode)


def _word(v: Any, what: str, problems: list[str], *, bits: int = 32) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < (1 << bits):
        problems.append(f"{what} must be a whole number in 0..0x{(1 << bits) - 1:x}, got {v!r}")
        return None
    return v


def _offset(v: Any, what: str, problems: list[str]) -> int | None:
    off = _word(v, what, problems)
    if off is not None and (off % 4 or off >= REG_SPACE):
        problems.append(f"{what} 0x{off:x} must be a multiple of 4 below 0x{REG_SPACE:x}")
        return None
    return off


def _raw(spec: Any, problems: list[str]) -> Raw | None:
    """The ``[raw]`` table (module docstring), or None when the job has none."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        problems.append("raw must be a table")
        return None
    for k in sorted(set(spec) - RAW_KEYS):
        problems.append(f"raw: unknown key {k!r} (known: {sorted(RAW_KEYS)})")
    kernel, digest = spec.get("kernel"), str(spec.get("xclbin_sha256") or "").lower()
    if not kernel:
        problems.append("raw: name the kernel the register list was written for (kernel = ...)")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        problems.append("raw: give the sha256 of the xclbin the register list was written "
                        "for (xclbin_sha256 = 64 hex digits)")

    def writes(key: str) -> list[RegWrite]:
        out = []
        for i, w in enumerate(spec.get(key) or []):
            where = f"raw.{key}[{i}]"
            if not isinstance(w, dict) or "offset" not in w:
                problems.append(f"{where} needs an offset")
                continue
            given = [k for k in ("value", "low", "high") if k in w]
            if len(given) != 1:
                problems.append(f"{where}: give exactly one of value, low = BUFFER, "
                                "high = BUFFER")
                continue
            for k in sorted(set(w) - {"offset", "value", "low", "high"}):
                problems.append(f"{where}: unknown key {k!r}")
            off = _offset(w["offset"], f"{where}.offset", problems)
            if off is None:
                continue
            if "value" in w:
                v = _word(w["value"], f"{where}.value", problems)
                if v is not None:
                    out.append(RegWrite(off, value=v))
            else:
                out.append(RegWrite(off, low=w.get("low") and str(w["low"]),
                                    high=w.get("high") and str(w["high"])))
        return out

    def pair(key: str, second: str, default: tuple[int, int]) -> tuple[int, int]:
        v = spec.get(key)
        if v is None:
            return default
        if not isinstance(v, dict) or set(v) - {"offset", second}:
            problems.append(f"raw.{key} must be {{offset = ..., {second} = ...}}")
            return default
        off = _offset(v.get("offset", default[0]), f"raw.{key}.offset", problems)
        val = _word(v.get(second, default[1]), f"raw.{key}.{second}", problems)
        return (default[0] if off is None else off, default[1] if val is None else val)

    reads: list[RegRead] = []
    for i, r in enumerate(spec.get("read") or []):
        where = f"raw.read[{i}]"
        if not isinstance(r, dict) or "offset" not in r or "name" not in r:
            problems.append(f"{where} needs an offset and a name")
            continue
        for k in sorted(set(r) - {"offset", "name", "metric", "unit"}):
            problems.append(f"{where}: unknown key {k!r}")
        off = _offset(r["offset"], f"{where}.offset", problems)
        metric = r.get("metric") and str(r["metric"])
        if metric in RESERVED_METRICS or (metric is None and f"reg_{r['name']}"
                                          in RESERVED_METRICS):
            problems.append(f"{where}: metric {metric!r} is the runner's own (a register "
                            "read may not replace it); name it otherwise")
        elif off is not None:
            reads.append(RegRead(off, str(r["name"]), r.get("metric") and str(r["metric"]),
                                 str(r.get("unit", "word"))))
    if len({r.name for r in reads}) != len(reads):
        problems.append("raw.read: two registers read under the same name")
    start = pair("start", "value", (0x0, 0x1))
    done = pair("done", "mask", (0x0, 0x2))
    if done[1] == 0:
        problems.append("raw.done.mask 0 would be seen at once: give the done bit(s)")
    std = spec.get("standard_control", False)
    if not isinstance(std, bool):
        problems.append("raw.standard_control must be true or false")
        std = False
    if std and (start[0], done[0]) != (CONTROL_WORD[0], CONTROL_WORD[0]):
        problems.append("raw.standard_control: the HLS control word is at 0x0, but start is "
                        f"at 0x{start[0]:x} and done at 0x{done[0]:x}")
    before = writes("writes")
    for w in before:
        if w.offset == start[0]:
            problems.append(f"raw.writes: 0x{w.offset:x} is the start register (start writes "
                            "it, after the writes); move this write into start or after")
    return Raw(kernel=str(kernel or ""), xclbin_sha256=digest, writes=before,
               start=start, done=done, after=writes("after"), reads=reads,
               standard_control=std)


# ── the plan against the xclbin ──────────────────────────────────────────────────────

_FLOAT = {"float": ("<f", 4), "double": ("<d", 8)}


def pack_scalar(value: Any, ctype: str | None, size: int | None) -> bytes:
    """``value`` as the little-endian bytes of an argument of C type ``ctype`` and
    ``size`` bytes (the xclbin's declaration): float/double by IEEE format, every other
    type as a two's-complement integer of ``size`` bytes."""
    t = (ctype or "").replace("const", "").strip()
    if t in _FLOAT:
        fmt, n = _FLOAT[t]
        if size not in (None, n):
            raise ValueError(f"{t} argument declared {size} bytes")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{t} argument needs a number, got {value!r}")
        return struct.pack(fmt, float(value))
    if not size:
        raise ValueError(f"the xclbin declares no size for type {ctype!r}: give "
                         "{value = ..., type = \"int\"}")
    if isinstance(value, float | bool) or not isinstance(value, int):
        raise ValueError(f"{ctype} argument needs an integer, got {value!r}")
    unsigned = "unsigned" in t or t.startswith("u") or "uint" in t
    lo, hi = (0, (1 << (8 * size)) - 1) if unsigned else (-(1 << (8 * size - 1)),
                                                          (1 << (8 * size - 1)) - 1)
    if not lo <= value <= hi:
        raise ValueError(f"{value} does not fit a {size}-byte {ctype or 'integer'}")
    return int(value).to_bytes(size, "little", signed=value < 0)


_TYPE_SIZE = {"char": 1, "int8_t": 1, "uint8_t": 1, "short": 2, "int16_t": 2,
              "uint16_t": 2, "int": 4, "unsigned int": 4, "uint": 4, "int32_t": 4,
              "uint32_t": 4, "float": 4, "long": 8, "unsigned long": 8, "ulong": 8,
              "long long": 8, "int64_t": 8, "uint64_t": 8, "double": 8}


@dataclass
class PlanBuffer:
    name: str
    index: int  # the argument's index; -1 for a [memory] buffer
    size: int
    memory: str
    fills: list[Fill]
    reads: list[Read]
    #: a [memory] buffer: the bank's memory index (what XRT allocates in), and the address
    #: it must get when the kernel addresses it absolutely (None: any)
    bank_index: int | None = None
    must_be_at: int | None = None
    #: the other arguments set to this same buffer (``same_as``): (name, index)
    aliases: list[tuple[str, int]] = field(default_factory=list)
    #: the size the job gives when it is below MIN_BUFFER (``size`` is what is allocated)
    declared: int | None = None

    @property
    def placed(self) -> bool:
        return self.bank_index is not None

    def read_length(self, r: Read) -> int:
        """The bytes a read of this buffer writes out (the helper's ``read`` line): its
        ``length``, else the rest of the buffer from ``at`` (the buffer as the job sized
        it, not the 4096 bytes a smaller one is allocated)."""
        return r.length or (self.declared or self.size) - r.at


@dataclass
class Plan:
    kernel: str
    instance: str
    buffers: list[PlanBuffer]
    scalars: list[tuple[str, int, bytes, Any]]  # name, index, bytes, value
    raw: Raw | None = None
    #: arguments the job leaves unset ([unset]), by name
    unset: list[str] = field(default_factory=list)
    #: how the helper opens the kernel: ``name:{instance}`` when the job names the
    #: instance, else the name (XRT refuses a register access on a kernel opened over
    #: several compute units)
    open_as: str = ""
    #: the kernel's compute units in the xclbin
    instances: int = 1

    @property
    def reads_idle(self) -> bool:
        """Whether the helper reads the control word before the fills: args mode, or a raw
        job that declares it; on a kernel opened on one compute unit only (a job that
        names no instance of a kernel with several keeps running, its idle unknown)."""
        return (self.raw is None or self.raw.standard_control) and (
            self.instances == 1 or ":{" in self.open_as)

    @property
    def mode(self) -> str:
        return "raw" if self.raw is not None else "args"

    def read_lengths(self) -> dict[str, int]:
        """The bytes each output file must hold, by its name (what the plan reads)."""
        return {r.file.as_posix(): b.read_length(r) for b in self.buffers for r in b.reads}

    def lines(self, xclbin: Path, bdf: str, timeout_s: float, outdir: Path) -> list[str]:
        """The helper's plan file (``xrun.cpp``)."""
        out = [f"xclbin\t{xclbin}", f"device\t{bdf}", f"kernel\t{self.open_as or self.kernel}",
               f"timeout_ms\t{int(timeout_s * 1000)}"]
        if self.raw is not None:
            out.append("mode\traw")
        if self.reads_idle:
            out.append(f"idle\t{CONTROL_WORD[0]}\t{CONTROL_WORD[1]}")
        # the helper allocates in this order: buffers that must sit at a bank's base first,
        # before anything else can take that bank's first bytes
        for b in sorted(self.buffers, key=lambda b: b.must_be_at is None):
            if b.placed:
                at = -1 if b.must_be_at is None else b.must_be_at
                out.append(f"mem\t{b.bank_index}\t{b.size}\t{at}\t{b.name}")
            else:
                out.append(f"buf\t{b.index}\t{b.size}\t{b.name}")
        for b in self.buffers:
            for _alias, index in b.aliases:
                out.append(f"arg\t{index}\t{b.name}")
        for b in self.buffers:
            for f in b.fills:
                out.append(f"fill\t{b.name}\t{f.at}\t{f.src}\t{f.length}\t{f.file}")
            for r in b.reads:
                out.append(f"read\t{b.name}\t{r.at}\t{b.read_length(r)}\t"
                           f"{outdir / r.file}")
        for _name, index, raw, _v in self.scalars:
            out.append(f"scalar\t{index}\t{raw.hex()}")
        if self.raw is not None:
            def reg(d: str, w: RegWrite) -> str:
                if w.value is not None:
                    return f"{d}\t{w.offset}\tval\t{w.value}"
                return f"{d}\t{w.offset}\t{'lo' if w.low else 'hi'}\t{w.low or w.high}"
            out += [reg("wreg", w) for w in self.raw.writes]
            out.append(f"start\t{self.raw.start[0]}\t{self.raw.start[1]}")
            out.append(f"done\t{self.raw.done[0]}\t{self.raw.done[1]}")
            out += [reg("areg", w) for w in self.raw.after]
            out += [f"rreg\t{r.offset}\t{r.name}" for r in self.raw.reads]
        return out


def _kernel(info: dict[str, Any], name: str | None) -> tuple[dict, dict]:
    kernels = info.get("kernels") or []
    if name is None:
        if len(kernels) != 1:
            raise JobError([f"the xclbin has kernels {[k['name'] for k in kernels]}: name one "
                            "(kernel = ...)"])
        k = kernels[0]
    else:
        kname = name.split(":")[0]
        k = next((k for k in kernels if k["name"] == kname), None)
        if k is None:
            raise JobError([f"no kernel {kname!r} in the xclbin (it has "
                            f"{[k['name'] for k in kernels]})"])
    inst_name = name.split(":", 1)[1].strip("{}") if name and ":" in name else None
    insts = k.get("instances") or []
    inst = next((i for i in insts if i["name"] == inst_name), None) if inst_name else \
        (insts[0] if insts else None)
    if inst is None:
        raise JobError([f"kernel {k['name']} has no instance {inst_name!r}"])
    return k, inst


def _bank(info: dict[str, Any], name: str) -> dict[str, Any] | None:
    """The memory of the xclbin a ``[memory]`` table names: its tag (``HBM[15]``,
    ``bank1``) or the DDR alias of a bank (``DDR[1]``)."""
    import re

    m = re.fullmatch(r"DDR\[(\d+)\]", name.strip())
    want = f"bank{m.group(1)}" if m else name.strip()
    return next((x for x in info.get("memories") or [] if x.get("tag") == want), None)


def memory_label(tags: list[str]) -> str:
    """One name for the memories of an argument: ``HBM[5]``; a contiguous group of banks
    as v++ spells it, ``HBM[20:24]``; anything else joined (``HBM[1],bank0``)."""
    import re

    if len(tags) == 1:
        return tags[0]
    m = [re.fullmatch(r"(\w+)\[(\d+)\]", t) for t in tags]
    if all(m) and len({x.group(1) for x in m}) == 1:  # type: ignore[union-attr]
        idx = sorted(int(x.group(2)) for x in m)  # type: ignore[union-attr]
        if idx == list(range(idx[0], idx[-1] + 1)):
            return f"{m[0].group(1)}[{idx[0]}:{idx[-1]}]"  # type: ignore[union-attr]
    return ",".join(tags)


def capacity_problems(use: dict[frozenset[str], int], bank_size: dict[str, int | None]
                      ) -> list[str]:
    """The buffers by the set of banks they may sit in (``use``: banks -> bytes) against
    the banks' sizes: sets that share a bank are checked together (their banks' sizes
    summed); a set with a bank of unknown size is not checked."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for banks in use:
        first = next(iter(banks))
        for b in banks:
            parent[find(b)] = find(first)
    comps: dict[str, tuple[set[str], int, list[str]]] = {}
    for banks, nbytes in use.items():
        root = find(next(iter(banks)))
        tags, total, names = comps.setdefault(root, (set(), 0, []))
        tags |= banks
        names.append(memory_label(sorted(banks, key=_bank_order)))
        comps[root] = (tags, total + nbytes, names)
    out = []
    for tags, used, names in comps.values():
        sizes = [bank_size.get(t) for t in tags]
        if any(not x for x in sizes):
            continue
        cap = sum(sizes)  # type: ignore[arg-type]
        if used > cap:
            label = memory_label(sorted(tags, key=_bank_order))
            how = f" (buffers on {', '.join(sorted(set(names)))})" if len(set(names)) > 1 else ""
            banks = f"the {len(tags)} banks have" if len(tags) > 1 else "the bank has"
            out.append(f"memory {label}: buffers need {used} bytes, {banks} {cap}{how}")
    return out


def _bank_order(tag: str) -> tuple[str, int]:
    import re

    m = re.fullmatch(r"(\w+)\[(\d+)\]", tag)
    return (m.group(1), int(m.group(2))) if m else (tag, -1)


def _sized(where: str, b: Buffer, problems: list[str]) -> tuple[list[Fill], int] | None:
    """The fills of ``b`` with their lengths resolved, and its size (given, else the end of
    its last fill); None (with the problem said) when it has neither."""
    fills = []
    end = 0
    for f in b.fills:
        if not f.file.is_file():
            problems.append(f"{where}: no such file {f.file}")
            continue
        fsize = f.file.stat().st_size
        if f.src > fsize:
            problems.append(f"{where}: {f.file} has {fsize} bytes, the fill starts at byte "
                            f"{f.src}, past its end")
            continue
        length = fsize - f.src if f.length is None else f.length
        if f.src + length > fsize:
            problems.append(f"{where}: {f.file} has {fsize} bytes, the fill "
                            f"reads {f.src}..{f.src + length}")
        fills.append(Fill(f.file, f.at, f.src, length))
        end = max(end, f.at + length)
    size = b.size if b.size is not None else end
    if not size:
        problems.append(f"{where}: give a size or a file")
        return None
    if end > size:
        problems.append(f"{where}: fills reach byte {end}, past size {size}")
    for r in b.reads:
        if r.at + (r.length or 0) > size or r.at >= size:
            problems.append(f"{where}: read {r.file} past the buffer's {size} bytes")
    return fills, size


def _overlaps(args: list[dict[str, Any]], given: set[str]) -> list[str]:
    """Arguments the job sets whose register declarations overlap: setting one overwrites
    (part of) the other (``asp xclbin info`` warns of every such pair; a run refuses the
    ones it would set)."""
    regs = []
    for a in args:
        off = a.get("offset")
        if a["name"] not in given or off is None or (a["kind"] == "buffer" and off == 0):
            continue
        regs.append((off, off + (a.get("size") or (8 if a["kind"] == "buffer" else 4)),
                     a["name"]))
    regs.sort()
    return [f"arguments {n1} (0x{o1:x}+{e1 - o1}) and {n2} (0x{o2:x}+{e2 - o2}) have "
            "overlapping register declarations: setting one overwrites the other; leave one "
            "unset ([unset]) or drive the registers in raw mode"
            for i, (o1, e1, n1) in enumerate(regs) for (o2, e2, n2) in regs[i + 1:] if o2 < e1]


def _low_words(raw: Raw, tags_of: dict[str, list[str]], info: dict[str, Any]) -> list[str]:
    """Raw buffers whose low address word is written and their high word not, although the
    memory they are allocated in reaches above 4 GiB (the kernel would take the address
    modulo 4 GiB)."""
    mems = {m.get("tag"): m for m in info.get("memories") or []}
    regs = raw.writes + raw.after
    high = {w.high for w in regs if w.high}
    out = []
    for name in dict.fromkeys(w.low for w in regs if w.low and w.low not in high):
        ends = [(int(m["base"]) + int(m["size"]), t) for t in tags_of.get(name, [])
                if (m := mems.get(t)) and m.get("base") is not None and m.get("size")]
        top = max(ends, default=None)
        if top and top[0] > 1 << 32:
            out.append(f"raw: {name} may sit above 4 GiB ({top[1]} ends at 0x{top[0]:x}): "
                       f"write its high address word too ({{offset = ..., high = "
                       f"\"{name}\"}})")
    return out


def plan(job: Job, info: dict[str, Any]) -> Plan:
    """Check ``job`` against the xclbin's declared arguments and memories and resolve
    sizes, offsets and scalar bytes. Raises :class:`JobError` listing every problem."""
    k, inst = _kernel(info, job.kernel)
    problems: list[str] = []
    args = {a["name"]: a for a in inst["args"]}
    bank_size = {m["tag"]: m.get("size") for m in info.get("memories") or []}
    raw = job.raw
    if raw is not None:
        if raw.kernel != k["name"]:
            problems.append(f"raw: the register list was written for kernel {raw.kernel!r}, "
                            f"the job runs {k['name']!r}")
        have = str(info.get("sha256") or "").lower()
        if not have:
            problems.append("raw: the xclbin's sha256 was not read: the register list "
                            "cannot be matched to it")
        elif have != raw.xclbin_sha256:
            problems.append(f"raw: the register list was written for xclbin sha256 "
                            f"{raw.xclbin_sha256[:16]}..., this xclbin is {have[:16]}...")
    for name in job.unset_buffers:
        a = args.get(name)
        if a is None or a["kind"] != "buffer":
            problems.append(f"unset.buffers: {name!r} is not a buffer argument of {k['name']}")
        elif a.get("offset"):
            problems.append(f"unset.buffers: {name!r} has an address register at "
                            f"0x{a['offset']:x}: give it a buffer ([buffers.{name}])")
        elif name in job.buffers:
            problems.append(f"unset.buffers: {name!r} is also given in [buffers]")
    for name in job.unset_scalars:
        a = args.get(name)
        if a is None or a["kind"] != "scalar":
            problems.append(f"unset.scalars: {name!r} is not a scalar argument of {k['name']}")
        elif name in job.scalars:
            problems.append(f"unset.scalars: {name!r} is also given in [scalars]")
    unset = set(job.unset_buffers) | set(job.unset_scalars)
    for name in sorted(set(job.buffers) - {n for n, a in args.items() if a["kind"] == "buffer"}):
        problems.append(f"buffers.{name}: not a buffer argument of {k['name']} "
                        f"({sorted(n for n, a in args.items() if a['kind'] == 'buffer')})")
    for name in sorted(set(job.scalars) - {n for n, a in args.items() if a["kind"] == "scalar"}):
        problems.append(f"scalars.{name}: not a scalar argument of {k['name']}")
    bufs: list[PlanBuffer] = []
    scalars: list[tuple[str, int, bytes, Any]] = []
    per_bank: dict[frozenset[str], int] = {}
    tags_of: dict[str, list[str]] = {}  # the memories each buffer may be allocated in
    aliases: list[tuple[str, dict[str, Any], str]] = []  # (argument, its arg, buffer named)
    for a in sorted(inst["args"], key=lambda a: a["index"]):
        if a["kind"] == "buffer":
            b = job.buffers.get(a["name"])
            if b is None:
                if a["name"] not in unset and raw is None:
                    problems.append(f"buffer argument {a['name']!r} is not given (an unset "
                                    "buffer would pass address 0): add [buffers."
                                    f"{a['name']}] with size = {MIN_BUFFER} if unused")
                continue
            if b.same_as is not None:
                aliases.append((a["name"], a, b.same_as))
                continue
            got = _sized(f"buffers.{b.name}", b, problems)
            if got is None:
                continue
            fills, size = got
            mems = list(a.get("memories") or ["?"])
            key = frozenset(mems)
            per_bank[key] = per_bank.get(key, 0) + max(size, MIN_BUFFER)
            bufs.append(PlanBuffer(b.name, a["index"], max(size, MIN_BUFFER),
                                   memory_label(mems), fills, b.reads,
                                   declared=size if size < MIN_BUFFER else None))
            tags_of[b.name] = mems
        else:
            if a["name"] not in job.scalars:
                if a["name"] not in unset and raw is None:
                    problems.append(f"scalar argument {a['name']!r} is not given ([scalars])")
                continue
            v = job.scalars[a["name"]]
            ctype, size = a.get("type"), a.get("size")
            if isinstance(v, dict):
                ctype = v.get("type", ctype)
                size = _TYPE_SIZE.get(str(ctype), size) if "type" in v else size
                v = v.get("value")
            size = size or _TYPE_SIZE.get(str(ctype or "").strip())
            try:
                packed = pack_scalar(v, ctype, size)
            except ValueError as exc:
                problems.append(f"scalars.{a['name']}: {exc}")
                continue
            scalars.append((a["name"], a["index"], packed, v))
    at_base: dict[str, str] = {}
    for name, b in job.memory.items():
        where = f"memory.{name}"
        bank = _bank(info, b.bank or name)
        if bank is None:
            problems.append(f"{where}: no memory {b.bank!r} in the xclbin (it has "
                            f"{[m.get('tag') for m in info.get('memories') or []]})")
            continue
        if not bank.get("used"):
            problems.append(f"{where}: the xclbin does not use {bank['tag']}: XRT cannot "
                            "allocate there")
            continue
        got = _sized(where, b, problems)
        if got is None:
            continue
        fills, size = got
        absolute = b.absolute if b.absolute is not None else job.addressing == "absolute"
        must = None
        if absolute:
            must = bank.get("base")
            if must is None:
                problems.append(f"{where}: the xclbin declares no base address for "
                                f"{bank['tag']}: an absolute placement cannot be checked")
                continue
            if bank["tag"] in at_base:
                problems.append(f"{where}: {at_base[bank['tag']]} already sits at the base "
                                f"of {bank['tag']}; one absolute buffer per bank")
                continue
            at_base[bank["tag"]] = where
        key = frozenset([bank["tag"]])
        per_bank[key] = per_bank.get(key, 0) + max(size, MIN_BUFFER)
        bufs.append(PlanBuffer(name, -1, max(size, MIN_BUFFER), bank["tag"], fills, b.reads,
                               bank_index=bank.get("index"), must_be_at=must,
                               declared=size if size < MIN_BUFFER else None))
        tags_of[name] = [bank["tag"]]
    by_name = {b.name: b for b in bufs}
    arg_of = {a["name"]: a for a in inst["args"]}
    for name, a, target in aliases:
        owner = by_name.get(target)
        if owner is None or owner.index < 0:
            if target in job.buffers and job.buffers[target].same_as is None:
                problems.append(f"buffers.{name}.same_as: {target!r} is not a buffer "
                                f"argument of {k['name']} that the job gives")
            continue  # the job-level check said it already
        want = set(arg_of[target].get("memories") or [])
        have = set(a.get("memories") or [])
        if not want <= have:
            problems.append(f"buffers.{name}.same_as = {target!r}: the buffer is allocated "
                            f"in {owner.memory}, which {name} cannot reach (it is connected "
                            f"to {memory_label(sorted(have, key=_bank_order)) or 'nothing'})")
            continue
        owner.aliases.append((name, a["index"]))
    problems += capacity_problems(per_bank, bank_size)
    if raw is None:
        problems += _overlaps(inst["args"], {b.name for b in bufs if b.index >= 0}
                              | {n for n, _a, _t in aliases} | {s[0] for s in scalars})
    else:
        problems += _low_words(raw, tags_of, info)
    if problems:
        raise JobError(problems, str(job.path))
    named = job.kernel is not None and ":" in job.kernel
    return Plan(job.kernel or k["name"], inst["name"], bufs, scalars, raw=raw,
                unset=[*job.unset_buffers, *job.unset_scalars],
                open_as=f"{k['name']}:{{{inst['name']}}}" if named else k["name"],
                instances=len(k.get("instances") or []) or 1)
