"""Repairs after a review of ``asp xclbin run|record``: a run
called correct, or a number recorded, for something that did not happen as stated.

Every fixture here is made up for these tests (kernel ``acc_k`` and ``reg_k``, the card,
the logs); none is read from ``tests/data``. No test needs the card, XRT or a vendor tool:
the helper is a Python stand-in that writes what each test needs (the real helper is run
against a fake XRT in ``test_foreign_helper.py``).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from agentsparse.foreign import hostlog, runner
from agentsparse.foreign import job as jobmod
from agentsparse.hwtools import xclbin as xb
from agentsparse.results import records as rec_mod

IF = "0123456789abcdef0123456789abcdef"
UUID = "aaaabbbbccccddddeeeeffff00001111"
BDF = "0000:99:00.1"
MB256 = 0x10000000
HIGH_BANK = 0x14_0000_0000  # a DDR bank above 4 GiB


def _arg(index, name, kind, offset, mems=(), size=None, ctype=None):
    return {"name": name, "index": index, "offset": offset, "port": f"m_axi_{name}",
            "kind": kind, "type": ctype or ("int*" if kind == "buffer" else "int"),
            "size": size or (8 if kind == "buffer" else 4), "memories": list(mems)}


def view(args=None, kernel="acc_k", sha="ab" * 32) -> dict:
    """``xclbin.info`` of a made-up xclbin: buffers ``src`` (HBM[0]) and ``dst`` (HBM[1]),
    a scalar ``n``, banks HBM[0..3] and a DDR bank above 4 GiB."""
    args = args or [_arg(0, "src", "buffer", 0x10, ["HBM[0]"]),
                    _arg(1, "dst", "buffer", 0x1c, ["HBM[1]"]),
                    _arg(2, "n", "scalar", 0x28)]
    mems = [{"tag": f"HBM[{i}]", "index": i, "type": "MEM_DRAM", "base": i * MB256,
             "size": MB256, "used": True} for i in range(4)]
    mems.append({"tag": "bank1", "index": 33, "type": "MEM_DRAM", "base": HIGH_BANK,
                 "size": 0x4_0000_0000, "used": True})
    return {"kernels": [{"name": kernel, "signature": "", "ports": [],
                         "instances": [{"name": kernel, "base_address": 0, "args": args}]}],
            "memories": mems, "interface_uuids": [IF], "xclbin_uuid": UUID,
            "platform_vbnv": "made_up_platform", "sha256": sha, "path": "/x/made_up.xclbin",
            "kernel_clock": {"requested_mhz": 250.0, "achieved_mhz": 250.0}, "warnings": []}


def card(ready: bool = True) -> dict:
    return {"devices": [{"bdf": BDF, "shell": "made_up_shell", "logic_uuid": "11" * 16,
                         "ready": ready, "interface_uuids": [IF], "interface_source": "test",
                         "loaded_xclbin": UUID}], "xrt": "2.16.0"}


def write_job(tmp_path: Path, body: str, kernel: str = "acc_k") -> Path:
    p = tmp_path / "job.toml"
    p.write_text(f'xclbin = "{tmp_path / "k.xclbin"}"\nkernel = "{kernel}"\n'
                 'outdir = "out"\n' + body)
    return p


def load(tmp_path: Path, body: str, **kw) -> jobmod.Job:
    return jobmod.load(write_job(tmp_path, body, **kw))


def refused(tmp_path: Path, body: str, info: dict | None = None, **kw) -> str:
    """The problems of a job refused at load or at plan time."""
    with pytest.raises(jobmod.JobError) as e:
        jobmod.plan(load(tmp_path, body, **kw), info or view())
    return str(e.value)


DATA = bytes(range(256)) * 16  # 4096 bytes


def data(tmp_path: Path) -> None:
    (tmp_path / "in.bin").write_bytes(DATA)
    (tmp_path / "ref.bin").write_bytes(DATA)


def body(expect: str = "", extra: str = "", n: int = 7) -> str:
    return ('[buffers.src]\nfile = "in.bin"\nread = "back.bin"\n'
            '[buffers.dst]\nsize = 4096\n'
            f'[scalars]\nn = {n}\n' + extra + expect)


# ── stand-in helpers ─────────────────────────────────────────────────────────────────

HELPER = """#!{py}
# stand-in for asp_xrun: buffers zeroed and filled per the plan, the reads written out,
# then whatever the test asked: KEEP bytes of each read only, EXTRA bytes appended, no
# output at all, an exit status after the RESULT line, an input rewritten while running
import json, sys
KEEP, EXTRA, WRITE, EXIT, TOUCH, RESULT = {keep}, {extra}, {write}, {exit}, {touch}, {result}
INVERT = {invert}  # a "kernel" that writes the complement of what was filled
bufs, fills, reads = {{}}, [], []
for line in open(sys.argv[1]):
    f = line.rstrip("\\n").split("\\t")
    if f[0] in ("buf", "mem"): bufs[f[-1]] = bytearray(int(f[2]))
    elif f[0] == "fill": fills.append(f)
    elif f[0] == "read": reads.append(f)
for _, n, at, src, ln, path in fills:
    data = open(path, "rb").read()[int(src):int(src) + int(ln)]
    bufs[n][int(at):int(at) + len(data)] = data
if TOUCH:
    open(TOUCH, "wb").write(b"\\x55" * 4096)
if WRITE:
    for _, n, at, ln, path in reads:
        b = bytes(bufs[n][int(at):int(at) + int(ln)])
        b = bytes(x ^ 0xff for x in b) if INVERT else b
        open(path, "wb").write((b if KEEP is None else b[:KEEP]) + b"\\0" * EXTRA)
res = {{"ok": True, "bdf": "{bdf}", "load_s": 1.0, "kernel_s": 0.002, "total_s": 1.5,
        "bytes_to_device": 8192, "bytes_from_device": 4096}}
res.update(RESULT)
print("RESULT " + json.dumps(res))
sys.exit(EXIT)
"""


def helper(tmp_path: Path, *, keep=None, extra=0, write=True, exit=0, touch=None,
           result=None, name="fake_xrun", invert=False) -> Path:
    exe = tmp_path / name
    exe.write_text(HELPER.format(py=sys.executable, bdf=BDF, keep=keep, extra=extra,
                                 write=write, exit=exit, touch=repr(str(touch)) if touch
                                 else None, result=repr(result or {}), invert=invert))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def run(tmp_path: Path, job: jobmod.Job, exe: Path, info: dict | None = None, **kw):
    return runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=exe,
                      info=info or view(), card=card(), **kw)


# ── an output shorter or longer than the planned read is a failure ──────────────────


@pytest.mark.parametrize("keep, extra, why", [(16, 0, "short: 16 of 4096 bytes"),
                                              (0, 0, "short: 0 of 4096 bytes"),
                                              (None, 8, "long: 4104 of 4096 bytes")])
def test_an_output_of_another_length_than_planned_fails_and_says_so(tmp_path, keep, extra,
                                                                    why):
    """Before: a helper that wrote 16 of 4096 bytes gave ``equal: True`` (compared with a
    prefix of the reference) and ``bit_exact`` true; an empty output was equal to any
    reference."""
    data(tmp_path)
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path, keep=keep, extra=extra))
    c = out.checks["back.bin"]
    assert c["equal"] is False and c["why"] == why
    assert not out.ok
    (rec,) = rec_mod.load(job.outdir / "records.jsonl")
    assert rec["ok"] is False and rec["metrics"]["bit_exact"]["value"] is False


def test_an_output_of_the_planned_length_is_compared_whole(tmp_path):
    data(tmp_path)
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path))
    assert out.ok and out.checks["back.bin"]["bytes"] == 4096
    assert out.checks["back.bin"]["planned_bytes"] == 4096


def test_the_helpers_exit_status_is_not_ignored(tmp_path):
    """Before: a RESULT ``ok: true`` followed by a crash (exit 139) counted as a clean run."""
    data(tmp_path)
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path, exit=139))
    assert not out.ran and not out.ok
    assert "exited 139" in out.result["error"] and out.result["helper_exit"] == 139
    (rec,) = rec_mod.load(job.outdir / "records.jsonl")
    assert rec["ok"] is False and "exited 139" in rec["note"]


# ── the sha256 expectation ───────────────────────────────────────────────────────────


def test_a_sha256_expectation_that_matches_passes(tmp_path):
    data(tmp_path)
    digest = hashlib.sha256(DATA).hexdigest().upper()  # case does not matter
    job = load(tmp_path, body(f'[expect]\n"back.bin" = {{sha256 = "{digest}"}}\n'))
    out = run(tmp_path, job, helper(tmp_path))
    assert out.ok and out.checks["back.bin"]["equal"] is True
    (rec,) = rec_mod.load(job.outdir / "records.jsonl")
    assert rec["ok"] is True and rec["metrics"]["bit_exact"]["value"] is True


def test_a_sha256_expectation_that_differs_fails(tmp_path):
    data(tmp_path)
    digest = hashlib.sha256(DATA[:-1] + b"\0").hexdigest()
    job = load(tmp_path, body(f'[expect]\n"back.bin" = {{sha256 = "{digest}"}}\n'))
    out = run(tmp_path, job, helper(tmp_path))
    assert out.ran and not out.ok and out.checks["back.bin"]["equal"] is False
    (rec,) = rec_mod.load(job.outdir / "records.jsonl")
    assert rec["ok"] is False and rec["metrics"]["bit_exact"]["value"] is False


def test_a_sha256_of_a_short_output_still_fails_as_short(tmp_path):
    """The digest given is that of the 16 bytes the helper wrote: the output is still 16 of
    the 4096 bytes the plan read."""
    data(tmp_path)
    digest = hashlib.sha256(DATA[:16]).hexdigest()
    job = load(tmp_path, body(f'[expect]\n"back.bin" = {{sha256 = "{digest}"}}\n'))
    out = run(tmp_path, job, helper(tmp_path, keep=16))
    assert not out.ok and out.checks["back.bin"]["why"] == "short: 16 of 4096 bytes"


@pytest.mark.parametrize("spec, why", [
    ('{sha256 = "' + "ab" * 32 + '", at = 4}', "at has no meaning with sha256"),
    ('{sha256 = "' + "ab" * 32 + '", equals = "ref.bin"}', "give equals or sha256, not both"),
    ('{sha256 = "abc"}', "64 hex digits"),
    ('{equals = "ref.bin", lenght = 4}', "unknown key 'lenght'"),
])
def test_an_expectation_with_an_option_it_cannot_apply_is_refused(tmp_path, spec, why):
    data(tmp_path)
    with pytest.raises(jobmod.JobError, match=why):
        load(tmp_path, body(f'[expect]\n"back.bin" = {spec}\n'))


# ── failure lines of a host log always fail the record ──────────────────────────────

LOG = """loading /cards/made_up.xclbin
elapsed 1200 ns
out_0 CHECK PASS
out_1 CHECK FAIL
"""


def host_run(tmp_path: Path, log: str = LOG, **kw) -> hostlog.HostRun:
    (tmp_path / "host.log").write_text(log)
    (tmp_path / "made_up.xclbin").write_bytes(b"made-up xclbin")
    (tmp_path / "host").write_bytes(b"made-up host")
    args = dict(log=tmp_path / "host.log", xclbin=tmp_path / "made_up.xclbin",
                host_binary=tmp_path / "host",
                metrics=[hostlog.Metric("kernel_us", "us", r"elapsed (\d+) ns", 1e-3)],
                passed=None, failed="CHECK FAIL", to=tmp_path / "records.jsonl")
    return hostlog.HostRun(**(args | kw))


def test_fail_lines_without_pass_lines_fail_the_record(tmp_path):
    """Before: ``--fail`` without ``--pass`` counted the failure line, then dropped it:
    the record was ok and ``asp xclbin record`` exited 0."""
    rec, _ = hostlog.build(host_run(tmp_path), info=view(kernel="acc_k"))
    assert rec["ok"] is False and "1 line(s) matched --fail" in rec["note"]


def test_the_record_cli_exits_non_zero_on_a_fail_line(tmp_path, monkeypatch):
    from agentsparse import cli

    host_run(tmp_path)
    monkeypatch.setattr(xb, "info", lambda path, **kw: view(kernel="acc_k"))
    rc = cli.main(["xclbin", "record", "--host-log", str(tmp_path / "host.log"), "--xclbin",
                   str(tmp_path / "made_up.xclbin"), "--host-binary", str(tmp_path / "host"),
                   "--fail", "CHECK FAIL", "--to", str(tmp_path / "r.jsonl")])
    assert rc != 0
    (rec,) = rec_mod.load(tmp_path / "r.jsonl")
    assert rec["ok"] is False


def test_fail_lines_that_match_nothing_leave_the_record_ok(tmp_path):
    rec, _ = hostlog.build(host_run(tmp_path, log=LOG.replace("CHECK FAIL", "CHECK PASS")),
                           info=view(kernel="acc_k"))
    assert rec["ok"] is True and rec["link"] == "behaviour"


# ── an imported log's identity rests on what the log says ran ────────────────────────


UUID_DASHED = f"{UUID[:8]}-{UUID[8:12]}-{UUID[12:16]}-{UUID[16:20]}-{UUID[20:]}"


@pytest.mark.parametrize("named, names, verified", [
    ("{d}/made_up.xclbin", "yes", "true"),  # the file named, by its own path
    ("made_up.xclbin", "yes", "true"),  # relative: from the log's directory
    ("{d}/same/made_up.xclbin", "yes", "true"),  # another copy with the same bytes
    ("{d}/rebuilt/made_up.xclbin", "other: …rebuilt/made_up.xclbin differs", "false"),
    ("/cards/made_up.xclbin", "name only", "false"),  # the name, at a path not here
    ("/cards/other.xclbin", "other: /cards/other.xclbin", "false"),
    ("the bitstream", "no", "false"),
    (f"xclbin uuid {UUID_DASHED}", "uuid", "true"),
    ("{d}/made_up.xclbin then /cards/other.xclbin", "other: /cards/other.xclbin", "false"),
])
def test_an_imported_log_is_verified_only_against_what_it_names(tmp_path, named, names,
                                                                 verified):
    """At first: ``identity_verified = true`` for whatever ``--xclbin`` was named,
    even when the log named another xclbin or none. Then: ``yes`` by base name
    alone, so a log naming ``/elsewhere/build7/made_up.xclbin`` verified any
    ``made_up.xclbin``. Now a path the log names that exists here is compared by sha256;
    one that does not is ``name only``, not verified."""
    (tmp_path / "same").mkdir()
    (tmp_path / "same" / "made_up.xclbin").write_bytes(b"made-up xclbin")
    (tmp_path / "rebuilt").mkdir()
    (tmp_path / "rebuilt" / "made_up.xclbin").write_bytes(b"made-up xclbin, rebuilt")
    log = LOG.replace("/cards/made_up.xclbin", named.format(d=tmp_path))
    rec, _ = hostlog.build(host_run(tmp_path, log=log, failed=None),
                           info=view(kernel="acc_k"))
    t = rec["tools"]
    if "…" in names:  # a path under the test's directory, which records may neutralise
        head, tail = names.split("…")
        assert t["host_log_names_xclbin"].startswith(head)
        assert t["host_log_names_xclbin"].endswith(tail)
    else:
        assert t["host_log_names_xclbin"] == names
    assert t["identity_verified"] == verified
    # the readers: the dossier and asp next count a card run only when its identity holds
    from agentsparse.dossier.evidence import identity_unverified

    assert identity_unverified(rec) is (verified == "false")
    if verified == "false":
        assert "the host log" in t["identity_unverified"]
        assert rec["note"].startswith("IDENTITY UNVERIFIED")


# ── overlapping register declarations of arguments the job sets ─────────────────────


def overlap_view() -> dict:
    return view([_arg(0, "src", "buffer", 0x10, ["bank1"]),
                 _arg(1, "lenA", "scalar", 0x14),  # over src's high address word
                 _arg(2, "dst", "buffer", 0x1c, ["HBM[1]"])])


def test_arguments_with_overlapping_registers_are_refused(tmp_path):
    """Before: planned without a word; setting one argument clobbers the other."""
    text = refused(tmp_path, '[buffers.src]\nsize = 4096\n[buffers.dst]\nsize = 4096\n'
                   '[scalars]\nlenA = 3\n', overlap_view())
    assert "src (0x10+8) and lenA (0x14+4) have overlapping register declarations" in text


def test_an_overlap_with_an_unset_argument_is_accepted(tmp_path):
    plan = jobmod.plan(load(tmp_path, '[buffers.src]\nsize = 4096\n[buffers.dst]\nsize = 4096\n'
                            '[unset]\nscalars = ["lenA"]\nwhy = "over src\'s high word"\n'),
                       overlap_view())
    assert [b.name for b in plan.buffers] == ["src", "dst"] and plan.unset == ["lenA"]


def test_the_dry_run_and_run_json_carry_the_xclbins_warnings(tmp_path, monkeypatch, capsys):
    from agentsparse import cli

    data(tmp_path)
    v = {**view(), "warnings": ["acc_k: a made-up warning"]}
    job = load(tmp_path, body())
    monkeypatch.setattr(xb, "info", lambda path, **kw: v)
    assert cli.main(["xclbin", "run", str(job.path), "--dry-run"]) == 0
    assert "! acc_k: a made-up warning" in capsys.readouterr().out
    run(tmp_path, job, helper(tmp_path), info=v)
    assert json.loads((job.outdir / "run.json").read_text())["xclbin_warnings"] == [
        "acc_k: a made-up warning"]


# ── raw mode tells the kernel where every buffer is ─────────────────────────────────

REG_SHA = "cd" * 32


def reg_view() -> dict:
    """A closed kernel run in raw mode: control registers only, data masters on HBM[0..1]
    and the bank above 4 GiB."""
    return view([_arg(0, "CTRL", "scalar", 0x0), _arg(1, "lo_in", "buffer", 0x10, ["HBM[0]"]),
                 _arg(2, "hi_in", "buffer", 0x18, ["bank1"]),
                 _arg(3, "d0", "buffer", 0x0, ["HBM[0]", "HBM[1]"]),
                 _arg(4, "d1", "buffer", 0x0, ["HBM[0]", "HBM[1]"])],
                kernel="reg_k", sha=REG_SHA)


def raw(writes: str, tables: str = "", extra: str = "") -> str:
    return (tables + f'[raw]\nkernel = "reg_k"\nxclbin_sha256 = "{REG_SHA}"\n'
            f'writes = [{writes}]\n' + extra)


def test_a_raw_buffer_the_kernel_is_never_told_about_is_refused(tmp_path):
    """Before: a ``[buffers]`` table in raw mode was allocated, filled and read back with
    no register write giving the kernel its address; its read-back equals its fill."""
    with pytest.raises(jobmod.JobError, match="buffers.lo_in: the kernel is never told"):
        load(tmp_path, raw('{offset = 0x4, value = 1}', '[buffers.lo_in]\nsize = 4096\n'),
             kernel="reg_k")
    plan = jobmod.plan(load(tmp_path, raw('{offset = 0x10, low = "lo_in"}, '
                                          '{offset = 0x14, high = "lo_in"}',
                                          '[buffers.lo_in]\nsize = 4096\n'), kernel="reg_k"),
                       reg_view())
    assert [b.name for b in plan.buffers] == ["lo_in"]


def test_same_as_in_raw_mode_is_refused_at_load(tmp_path):
    """Before: planned, and refused by the helper only, on the card, after the lock and the
    xclbin load."""
    with pytest.raises(jobmod.JobError, match="same_as sets an argument: raw mode sets none"):
        load(tmp_path, raw('{offset = 0x10, low = "d0"}, {offset = 0x14, high = "d0"}',
                           '[buffers.d0]\nsize = 4096\n[buffers.d1]\nsame_as = "d0"\n'),
             kernel="reg_k")


def test_a_low_address_word_alone_is_refused_above_4_gib(tmp_path):
    text = refused(tmp_path, raw('{offset = 0x18, low = "hi_in"}',
                                 '[buffers.hi_in]\nsize = 4096\n'), reg_view(), kernel="reg_k")
    assert "hi_in may sit above 4 GiB (bank1 ends at 0x1800000000)" in text
    plan = jobmod.plan(load(tmp_path, raw('{offset = 0x10, low = "lo_in"}',
                                          '[buffers.lo_in]\nsize = 4096\n'), kernel="reg_k"),
                       reg_view())  # HBM[0] ends below 4 GiB: the low word is the address
    assert plan.raw.writes[0].low == "lo_in"
    plan = jobmod.plan(load(tmp_path, raw('{offset = 0x18, low = "hi_in"}, '
                                          '{offset = 0x1c, high = "hi_in"}',
                                          '[buffers.hi_in]\nsize = 4096\n'), kernel="reg_k"),
                       reg_view())
    assert len(plan.raw.writes) == 2


# ── a raw register read never takes a measured value's name ─────────────────────────


@pytest.mark.parametrize("name", ["kernel_us", "bit_exact", "outputs_equal",
                                  "bytes_to_device", "done_polls", "total_us"])
def test_a_raw_read_under_a_reserved_metric_name_is_refused(tmp_path, name):
    """Before: ``metric = "kernel_us"`` replaced the host-timed kernel_us with the
    register's value; ``metric = "bit_exact"`` wrote an integer bit_exact."""
    with pytest.raises(jobmod.JobError, match=f"metric {name!r} is the runner's own"):
        load(tmp_path, raw('{offset = 0x4, value = 1}',
                           extra=f'read = [{{offset = 0x28, name = "x", metric = "{name}"}}]\n'),
             kernel="reg_k")


# ── a function record compares something ────────────────────────────────────────────


def test_link_function_without_expect_is_refused(tmp_path):
    """Before: a ``function`` record, ok, with nothing compared."""
    data(tmp_path)
    with pytest.raises(jobmod.JobError, match="link = \"function\" needs an \\[expect\\]"):
        load(tmp_path, body(extra='[record]\nlink = "function"\n'))
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n',
                              '[record]\nlink = "function"\n'))
    assert job.record["link"] == "function"


# ── inputs_sha256 is what the kernel was given ──────────────────────────────────────


def test_inputs_are_digested_under_the_lock_not_before_the_wait(tmp_path):
    """Before: digested before the lock wait; an input rewritten while the run waited for
    the lock was recorded with its old digest."""
    data(tmp_path)
    job = load(tmp_path, body())
    lock = tmp_path / "card.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)

    def other():
        time.sleep(0.8)
        (tmp_path / "in.bin").write_bytes(b"\x33" * 4096)
        os.close(fd)

    th = threading.Thread(target=other)
    th.start()
    out = runner.run(job, lock_path=str(lock), lock_timeout_s=20, helper=helper(tmp_path),
                     info=view(), card=card())
    th.join()
    given = hashlib.sha256(b"\x33" * 4096).hexdigest()
    assert hashlib.sha256((job.outdir / "back.bin").read_bytes()).hexdigest() == given
    assert out.inputs["src@0"] == given


def test_an_input_changed_while_the_helper_ran_fails_the_run(tmp_path):
    data(tmp_path)
    job = load(tmp_path, body())
    out = run(tmp_path, job, helper(tmp_path, touch=tmp_path / "in.bin"))
    assert not out.ran and "changed while the helper ran" in out.result["error"]
    (rec,) = rec_mod.load(job.outdir / "records.jsonl")
    assert rec["ok"] is False


# ── inputs the card would refuse are refused at load or plan ────────────────────────


@pytest.mark.parametrize("value", ["0", "-5", '"abc"', "true"])
def test_a_timeout_that_is_not_a_positive_number_is_refused(tmp_path, value):
    """Before: 0 and -5 accepted; "abc" raised a ValueError (a traceback, not exit 2)."""
    with pytest.raises(jobmod.JobError, match="timeout_s must be a number of seconds > 0"):
        load(tmp_path, f"timeout_s = {value}\n" + body())


def test_a_fill_starting_past_the_end_of_its_file_is_refused(tmp_path):
    """Before: planned with a negative length (``fill ... -100``), refused by the helper
    on the card."""
    (tmp_path / "f.bin").write_bytes(b"x" * 100)
    text = refused(tmp_path, '[buffers.src]\nsize = 4096\nfill = [{file = "f.bin", '
                   'from = 200}]\n[buffers.dst]\nsize = 4096\n[scalars]\nn = 1\n')
    assert "the fill starts at byte 200, past its end" in text


def test_a_fill_reading_past_the_end_of_its_file_is_refused(tmp_path):
    (tmp_path / "f.bin").write_bytes(b"x" * 100)
    text = refused(tmp_path, '[buffers.src]\nsize = 4096\nfill = [{file = "f.bin", '
                   'from = 40, length = 100}]\n[buffers.dst]\nsize = 4096\n[scalars]\nn = 1\n')
    assert "has 100 bytes, the fill reads 40..140" in text


# ── the record says which card lock was held ────────────────────────────────────────


def test_the_record_says_which_card_lock_was_held(tmp_path, monkeypatch):
    data(tmp_path)
    out = run(tmp_path, load(tmp_path, body()), helper(tmp_path))
    lock = out.record["tools"]["card_lock"]  # the path itself may be neutralised in records
    assert lock.startswith("taken: ") and lock.endswith("card.lock")
    # the caller holds the workspace lock: the named lock is still taken
    monkeypatch.setenv("ASP_CARD_LOCK_HELD", "1")
    out = run(tmp_path, load(tmp_path, body()), helper(tmp_path))
    assert out.record["tools"]["card_lock"].startswith("taken: ")
    assert out.record["tools"]["card_lock"].endswith(
        "; the workspace card lock not taken: ASP_CARD_LOCK_HELD=1 (a parent holds it)")
    # and with no lock named, none is taken
    out = runner.run(load(tmp_path, body()), helper=helper(tmp_path), info=view(), card=card())
    assert out.record["tools"]["card_lock"] == "not taken: ASP_CARD_LOCK_HELD=1 (a parent " \
                                               "holds it)"
    run_json = json.loads((out.job.outdir / "run.json").read_text())
    assert run_json["card_lock"].startswith("not taken")


def test_a_named_lock_needs_no_workspace_lock(tmp_path, monkeypatch):
    """A host with no workspace lock (no ``$ASP_CARD_LOCK``, no site ``card_lock``, no
    ``.card.lock`` above the checkout: a fresh clone, a CI runner) runs with the lock it is
    given. Before 2026-11-26 the runner asked for the workspace lock only to compare it
    with the named one, and raised ``CardLockError`` (37 tests failed in a clone outside
    the workspace)."""
    from agentsparse.runtime import card as rt_card

    def no_workspace_lock():
        raise rt_card.CardLockError("no card lock (this test's host has none)")

    monkeypatch.setattr(rt_card, "default_lock_path", no_workspace_lock)
    data(tmp_path)
    out = run(tmp_path, load(tmp_path, body()), helper(tmp_path))
    assert out.record["tools"]["card_lock"].startswith("taken: ")
    assert out.record["tools"]["card_lock"] != "taken: the workspace card lock"
    assert out.record["tools"]["card_lock"].endswith("card.lock")
    # with no lock named either, the run still refuses rather than invent one
    with pytest.raises(rt_card.CardLockError):
        runner.CardLock()


def test_the_workspace_lock_is_named_as_such(tmp_path, monkeypatch):
    from agentsparse.runtime import card as rt_card

    data(tmp_path)
    monkeypatch.setattr(rt_card, "default_lock_path", lambda: str(tmp_path / "ws.lock"))
    out = runner.run(load(tmp_path, body()), helper=helper(tmp_path), info=view(), card=card())
    assert out.record["tools"]["card_lock"] == "taken: the workspace card lock"


# ── the raw run's poll and pre-start done word reach the record ─────────────────────


def raw_run_job(tmp_path: Path) -> jobmod.Job:
    (tmp_path / "in.bin").write_bytes(DATA)
    return load(tmp_path, raw('{offset = 0x10, low = "lo_in"}, {offset = 0x14, high = "lo_in"}',
                              '[buffers.lo_in]\nfile = "in.bin"\nread = "lo.bin"\n',
                              'read = [{offset = 0x28, name = "cycles", metric = "cycles", '
                              'unit = "count"}]\n'), kernel="reg_k")


def test_a_raw_record_carries_the_polls_and_a_cleared_stale_done(tmp_path):
    job = raw_run_job(tmp_path)
    exe = helper(tmp_path, result={"mode": "raw", "polls": 412, "done_before_start": 6,
                                   "stale_done_cleared_by": "after",
                                   "registers": {"cycles": 99}})
    out = run(tmp_path, job, exe, info=reg_view())
    m, t = out.record["metrics"], out.record["tools"]
    assert m["done_polls"] == {"value": 412, "unit": "count"}
    assert m["cycles"] == {"value": 99, "unit": "count"}
    assert t["done_before_start"] == "0x6" and t["stale_done_cleared_by"] == "after"
    assert "done bit(s) were set before the start" in out.record["note"]


def test_a_raw_run_refused_for_a_stale_done_records_no_register(tmp_path):
    job = raw_run_job(tmp_path)
    exe = helper(tmp_path, write=False, exit=2, result={
        "ok": False, "error": "done bit(s) 0x2 already set before the start", "mode": "raw",
        "kernel_s": None, "done_before_start": 6, "registers": {"cycles": 99}})
    out = run(tmp_path, job, exe, info=reg_view())
    assert not out.ran and out.record["ok"] is False
    assert "cycles" not in out.record["metrics"] and "kernel_us" not in out.record["metrics"]


# ── surviving mutants of the review (M1, M3, M4, M11, M12, M13, M15, M24) ───────────


def test_a_reference_shorter_than_the_output_says_so(tmp_path):
    """M1: the reference holds fewer bytes than ``at`` + the output's."""
    data(tmp_path)
    (tmp_path / "ref.bin").write_bytes(DATA[:4000])
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path))
    c = out.checks["back.bin"]
    assert c["equal"] is False and "has fewer than 4096 bytes" in c["why"]


def test_an_output_of_an_earlier_run_is_never_taken_for_this_ones(tmp_path):
    """M3: the second run's helper reports ok and writes nothing; the first run's output,
    whole and equal, is still in the output directory unless the runner removed it."""
    data(tmp_path)
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    assert run(tmp_path, job, helper(tmp_path)).ok
    out = run(tmp_path, job, helper(tmp_path, write=False, name="no_output"))
    assert out.checks["back.bin"] == {"equal": False, "why": "not written"}


def test_the_loaded_xclbin_is_read_while_the_lock_is_held(tmp_path, monkeypatch):
    """M4: the card's loaded xclbin must be read before the lock is given back."""
    data(tmp_path)
    lock = tmp_path / "card.lock"
    seen = []
    real = runner._loaded

    def spy(*a, **kw):
        fd = os.open(lock, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append("free")
        except BlockingIOError:
            seen.append("held")
        finally:
            os.close(fd)
        return real(*a, **kw)

    monkeypatch.setattr(runner, "_loaded", spy)
    run(tmp_path, load(tmp_path, body()), helper(tmp_path))
    assert seen == ["held"]


def test_the_scalars_are_part_of_the_inputs_digest(tmp_path):
    """M11: two runs on the same files with another scalar were given other inputs."""
    data(tmp_path)
    a = jobmod.plan(load(tmp_path, body(n=7)), view())
    b = jobmod.plan(load(tmp_path, body(n=8)), view())
    assert runner.input_digests(a)[0] == runner.input_digests(b)[0]  # same files
    assert runner.input_digests(a)[1] != runner.input_digests(b)[1]


def test_a_read_past_the_buffer_is_refused(tmp_path):
    """M12."""
    data(tmp_path)
    text = refused(tmp_path, body().replace('read = "back.bin"',
                                            'read = {file = "back.bin", at = 4000, length = 200}'))
    assert "buffers.src: read back.bin past the buffer's 4096 bytes" in text


def test_a_scalars_own_type_sets_its_size(tmp_path):
    """M13: the xclbin declares an 8-byte argument of a type it cannot name; the job's
    ``type = "int"`` packs 4 bytes."""
    v = view([_arg(0, "src", "buffer", 0x10, ["HBM[0]"]),
              _arg(1, "n", "scalar", 0x1c, size=8, ctype="my_index_t")])
    plan = jobmod.plan(load(tmp_path, '[buffers.src]\nsize = 4096\n'
                            '[scalars]\nn = {value = 5, type = "int"}\n'), v)
    assert plan.scalars == [("n", 1, b"\x05\x00\x00\x00", 5)]


def test_the_first_difference_is_where_the_bytes_differ(tmp_path):
    """M15."""
    data(tmp_path)
    (tmp_path / "ref.bin").write_bytes(DATA[:1234] + b"\xff" + DATA[1235:])
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path))
    assert out.checks["back.bin"]["first_difference"] == 1234


def test_a_device_that_is_not_ready_is_not_loadable():
    """M24."""
    c = xb.compatibility(view(), card(ready=False))
    assert c["loadable"] is False and "is not ready" in c["why"]
    assert xb.compatibility(view(), card())["loadable"] is True


# ── what a comparison covers, what it shows ──────────────────────────────────────────


def test_a_longer_reference_is_said_to_be_compared_by_its_prefix(tmp_path):
    data(tmp_path)
    (tmp_path / "ref.bin").write_bytes(DATA + b"\x01" * 4096)
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    c = run(tmp_path, job, helper(tmp_path)).checks["back.bin"]
    assert c["equal"] is True and c["reference_bytes"] == 8192
    assert c["why"] == "prefix: 4096 of 8192 reference bytes"


def test_a_buffer_under_4096_bytes_is_read_at_its_declared_size(tmp_path):
    """Allocated 4096 bytes (XRT's smallest), read back at the 64 the job gave. Before: the
    read wrote 4096 bytes and a correct 64-byte reference failed ("fewer than 4096")."""
    (tmp_path / "in.bin").write_bytes(DATA[:64])
    (tmp_path / "ref.bin").write_bytes(bytes(x ^ 0xff for x in DATA[:64]))
    job = load(tmp_path, '[buffers.src]\nsize = 64\nfile = "in.bin"\nread = "back.bin"\n'
               '[buffers.dst]\nsize = 4096\n[scalars]\nn = 1\n'
               '[expect]\n"back.bin" = {equals = "ref.bin"}\n')
    plan = jobmod.plan(job, view())
    assert plan.buffers[0].size == 4096 and plan.read_lengths() == {"back.bin": 64}
    out = run(tmp_path, job, helper(tmp_path, invert=True))
    assert out.ok and out.checks["back.bin"]["bytes"] == 64


def test_equal_outputs_that_are_their_own_input_make_a_behaviour_record(tmp_path):
    """16 of FlightLLM's 25 equal outputs were the bytes the fills had put there: equal had
    the kernel never run. A run whose every equal output is its own input shows nothing."""
    data(tmp_path)
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path))
    assert out.checks["back.bin"]["same_as_input"] is True
    m = out.record["metrics"]
    assert (m["outputs_checked"]["value"], m["outputs_equal"]["value"],
            m["outputs_changed"]["value"]) == (1, 1, 0)
    assert out.record["link"] == "behaviour" and out.record["ok"] is True
    assert "what its buffer held before the run (its fills, zeros elsewhere)" in \
        out.record["note"] and "do not show that the kernel wrote anything" in out.record["note"]
    assert json.loads((job.outdir / "run.json").read_text())["outputs_changed"] == 0


def test_an_output_the_kernel_changed_makes_a_function_record(tmp_path):
    data(tmp_path)
    (tmp_path / "ref.bin").write_bytes(bytes(x ^ 0xff for x in DATA))
    job = load(tmp_path, body('[expect]\n"back.bin" = {equals = "ref.bin"}\n'))
    out = run(tmp_path, job, helper(tmp_path, invert=True))
    assert out.ok and out.checks["back.bin"]["same_as_input"] is False
    assert out.record["link"] == "function"
    assert out.record["metrics"]["outputs_changed"]["value"] == 1


def test_the_fill_an_output_is_compared_with_covers_zeros_and_offsets(tmp_path):
    """What the plan filled into a read range: zeros where no fill reaches, each fill at
    its offset, a later fill over an earlier one."""
    (tmp_path / "a.bin").write_bytes(b"\x11" * 100)
    (tmp_path / "b.bin").write_bytes(b"\x22" * 50)
    job = load(tmp_path, '[buffers.src]\nsize = 4096\nfill = [{file = "a.bin", at = 10}, '
               '{file = "b.bin", at = 60, from = 5, length = 20}]\n'
               'read = {file = "x.bin", at = 8, length = 100}\n'
               '[buffers.dst]\nsize = 4096\n[scalars]\nn = 1\n')
    plan = jobmod.plan(job, view())
    b = plan.buffers[0]
    want = bytes(2) + b"\x11" * 50 + b"\x22" * 20 + b"\x11" * 28
    assert runner.filled_sha256(b, b.reads[0], 100) == hashlib.sha256(want).hexdigest()


# ── the plan side: the control word is read before the fills ───


def test_args_mode_and_a_declared_control_word_read_idle_before_the_fills(tmp_path):
    data(tmp_path)
    lines = jobmod.plan(load(tmp_path, body()), view()).lines(Path("k"), BDF, 1.0, tmp_path)
    assert "idle\t0\t4" in lines
    told = '{offset = 0x10, low = "lo_in"}, {offset = 0x14, high = "lo_in"}'
    tables = '[buffers.lo_in]\nsize = 4096\n'
    plain = jobmod.plan(load(tmp_path, raw(told, tables), kernel="reg_k"), reg_view())
    assert not any(ln.startswith("idle") for ln in plain.lines(Path("k"), BDF, 1.0, tmp_path))
    std = jobmod.plan(load(tmp_path, raw(told, tables, "standard_control = true\n"),
                           kernel="reg_k"), reg_view())
    assert "idle\t0\t4" in std.lines(Path("k"), BDF, 1.0, tmp_path)
    with pytest.raises(jobmod.JobError, match="the HLS control word is at 0x0"):
        load(tmp_path, raw(told, tables, "standard_control = true\n"
                           "done = {offset = 0x4, mask = 1}\n"), kernel="reg_k")
    with pytest.raises(jobmod.JobError, match="standard_control must be true or false"):
        load(tmp_path, raw(told, tables, 'standard_control = "yes"\n'), kernel="reg_k")


def test_the_record_says_whether_the_kernel_was_idle(tmp_path):
    data(tmp_path)
    out = run(tmp_path, load(tmp_path, body()), helper(tmp_path,
                                                        result={"idle_before_start": "yes"}))
    assert out.record["tools"]["idle_before_start"] == "yes"


# ── raw writes, addresses and timeouts ───────────────────────────────────────────────


def test_a_raw_write_at_the_start_offset_is_refused(tmp_path):
    with pytest.raises(jobmod.JobError, match="0x0 is the start register"):
        load(tmp_path, raw('{offset = 0x10, low = "lo_in"}, {offset = 0x0, value = 1}',
                           '[buffers.lo_in]\nsize = 4096\n'), kernel="reg_k")


def test_an_address_given_only_after_the_run_does_not_tell_the_kernel(tmp_path):
    with pytest.raises(jobmod.JobError, match="buffers.lo_in: the kernel is never told"):
        load(tmp_path, raw('{offset = 0x4, value = 1}', '[buffers.lo_in]\nsize = 4096\n',
                           'after = [{offset = 0x10, low = "lo_in"}]\n'), kernel="reg_k")


def test_a_timeout_below_a_millisecond_is_refused(tmp_path):
    with pytest.raises(jobmod.JobError, match="below the helper's 1 ms resolution"):
        load(tmp_path, "timeout_s = 0.0005\n" + body())
    assert load(tmp_path, "timeout_s = 0.001\n" + body()).timeout_s == 0.001


def test_a_low_word_alone_is_enough_for_a_bank_ending_at_4_gib(tmp_path):
    """R5: the last byte of a bank ending at exactly 4 GiB is 0xffffffff."""
    v = reg_view()
    v["memories"].append({"tag": "HBM[15]", "index": 15, "type": "MEM_DRAM",
                          "base": 0xF000_0000, "size": 0x1000_0000, "used": True})
    v["kernels"][0]["instances"][0]["args"][1]["memories"] = ["HBM[15]"]
    plan = jobmod.plan(load(tmp_path, raw('{offset = 0x10, low = "lo_in"}',
                                          '[buffers.lo_in]\nsize = 4096\n'), kernel="reg_k"),
                       v)
    assert [w.low for w in plan.raw.writes] == ["lo_in"]
    v["memories"][-1]["size"] += 1
    text = refused(tmp_path, raw('{offset = 0x10, low = "lo_in"}',
                                 '[buffers.lo_in]\nsize = 4096\n'), v, kernel="reg_k")
    assert "lo_in may sit above 4 GiB" in text


def test_a_done_word_without_its_done_bits_is_not_a_stale_done(tmp_path):
    """R6: idle (bit 2) set before the start, done (bit 1) not: nothing to clear."""
    job = raw_run_job(tmp_path)
    out = run(tmp_path, job, helper(tmp_path, result={"mode": "raw", "polls": 3,
                                                      "done_before_start": 4,
                                                      "registers": {"cycles": 9}}),
              info=reg_view())
    assert "done_before_start" not in out.record["tools"]
    assert "set before the start" not in (out.record.get("note") or "")


def test_a_helper_killed_after_saying_ok_fails_the_run(tmp_path, monkeypatch):
    """R7: the launcher's limit (timeout_s + 600 s) killed a helper that had printed an ok
    RESULT (a hang in teardown): ``returncode`` is None and the run is not clean."""
    from agentsparse.hwtools import launch

    data(tmp_path)
    job = load(tmp_path, body())
    line = "RESULT " + json.dumps({"ok": True, "bdf": BDF, "kernel_s": 0.002})
    monkeypatch.setattr(launch, "program", lambda exe, args, **kw: launch.Run(
        tool=str(exe), cmd=[str(exe), *args], stdout=line + "\n", timed_out=True,
        timeout=kw.get("timeout")))
    out = run(tmp_path, job, helper(tmp_path))
    assert not out.ran and "did not exit normally" in out.result["error"]
    assert out.result["helper_exit"] is None
