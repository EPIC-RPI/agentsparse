"""A kernel made of several studies' units (agentsparse/kernel, study.toml [kernel] and a
[[depends]] file with ``streams``; contract study.md, "[kernel]").

2026-11-27 (found by a decode kernel's study and a lane-group study): the kernel's ~37
streams and their word layouts were prose that each unit study copied by hand into
SystemVerilog, C++ and Python; the kernel study's module plan counted other studies' units
as missing ("module plan 0/21 present"); a pin said nothing of which stream definitions a
unit was built against. The layout file is checked data, the three forms are generated
from it and held to the pin by the golden step, and the kernel study reports each unit at
its pin from git objects."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

import pytest

from agentsparse import cli, guide
from agentsparse.flow import depends
from agentsparse.kernel import emit, streams, units

LAYOUT = """
[layouts]
kernel = "k"
prefix = "KK"
units  = ["seq", "quant", "lin"]

[enum.matrix]
width  = 8
values = { qkv = 0, head = 4 }

[enum.op_lin]
unit   = "lin"
width  = 8
values = { RUN = 2, END = 0xFF }

[enum.op_quant]
unit   = "quant"
values = { QUANT = 1 }

[format.hdr]
width = 64
rest  = "zero"
field = [
  { name = "n",     bits = "15:0" },
  { name = "e",     bits = "23:16", type = "int" },
  { name = "mat",   bits = "31:24", enum = "matrix" },
  { name = "a4",    bits = "32", type = "flag" },
  { name = "magic", bits = "63:48", value = 0xD4C1 },
]

[format.codes]
width = 64
field = [{ name = "c", bits = "7:0", count = 8 }]

[format.cmd]
width = 16
field = [{ name = "op", bits = "7:0" }, { name = "arg", bits = "15:8" }]

[format.xs]
width = 8
field = [{ name = "z", bits = "7:0" }]

[[stream]]
name     = "x"
producer = "quant"
consumer = "lin"
formats  = ["hdr", "codes"]
last     = "sideband"

[[stream]]
name     = "cmd"
producer = "seq"
consumer = ["quant", "lin"]
formats  = ["cmd"]

[[stream]]
name     = "xs"
producer = "quant"
consumer = "seq"
formats  = ["xs"]
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c",
                           "user.email=t@t", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def lay(text: str = LAYOUT) -> streams.Layouts:
    return streams.loads(text.encode(), "hw/streams.toml")


def problems(text: str) -> list[str]:
    with pytest.raises(streams.LayoutError) as exc:
        lay(text)
    return exc.value.problems


# --- the layout file ------------------------------------------------------------------------


def test_a_layout_file_reads_and_its_streams_expand():
    k = lay()
    assert (k.kernel, k.prefix, k.units) == ("k", "KK", ["seq", "quant", "lin"])
    assert k.sha256 == streams.digest(LAYOUT.encode())
    hdr = k.formats["hdr"]
    assert [(f.name, f.lsb, f.width) for f in hdr.fields][:3] == [
        ("n", 0, 16), ("e", 16, 8), ("mat", 24, 8)]
    assert k.formats["codes"].fields[0].span == (0, 63)
    cmd = next(s for s in k.streams if s.name == "cmd")
    assert cmd.links() == [("cmd_quant", "seq", "quant"), ("cmd_lin", "seq", "lin")]
    prod, cons = k.of_unit("lin")
    assert [s.name for s in prod] == [] and [s.name for s in cons] == ["x", "cmd"]


@pytest.mark.parametrize("old,new,why", [
    ('{ name = "e",     bits = "23:16", type = "int" }',
     '{ name = "e",     bits = "24:16", type = "int" }', "fields e and mat overlap at bit 24"),
    ('field = [{ name = "op", bits = "7:0" }, { name = "arg", bits = "15:8" }]',
     'field = [{ name = "op", bits = "7:0" }, { name = "arg", bits = "14:8" }]',
     "bits 15 are in no field"),
    ('{ name = "z", bits = "7:0" }', '{ name = "z", bits = "8:0" }',
     "bits 8:0 are outside the 8-bit word"),
    ('enum = "matrix"', 'enum = "matrx"', "enum 'matrx' is not declared"),
    ("value = 0xD4C1", "value = 0x1D4C1", "does not fit 16 bit(s)"),
    ('consumer = "lin"', 'consumer = "lim"', "consumer 'lim' is not in [layouts] units"),
    ('producer = "seq"', 'producer = ["seq", "lin"]', "a list on both sides"),
    ('formats  = ["hdr", "codes"]', 'formats  = ["hdr", "cmd"]', "different widths"),
    ('last     = "sideband"', 'last     = "n"', "is not a one-bit field of hdr"),
    ('{ name = "a4",    bits = "32", type = "flag" }',
     '{ name = "a4",    bits = "33:32", type = "flag" }', "a flag is one bit"),
    ("values = { qkv = 0, head = 4 }", "values = { qkv = 0, head = 400 }",
     "a value does not fit 8 bit(s)"),
])
def test_what_the_loader_refuses(old, new, why):
    assert old in LAYOUT
    assert any(why in p for p in problems(LAYOUT.replace(old, new))), why


def test_an_external_end_needs_no_unit_and_each_stream_is_declared_once():
    text = LAYOUT + '[[stream]]\nname = "tok"\nproducer = "host"\nconsumer = "seq"\n' \
        'external = "producer"\nformats = ["xs"]\n'
    assert [s.name for s in lay(text).streams][-1] == "tok"
    text = LAYOUT + '[[stream]]\nname = "x"\nproducer = "quant"\nconsumer = "lin"\n' \
        'formats = ["xs"]\n'
    assert any("stream x is declared twice" in p for p in problems(text))


def test_a_generated_name_defined_twice_is_refused():
    text = LAYOUT.replace("[format.xs]", "[format.hdr_n]").replace(
        'formats  = ["xs"]', 'formats  = ["hdr_n"]').replace(
        'field = [{ name = "z", bits = "7:0" }]', 'field = [{ name = "lsb", bits = "7:0" }]')
    k = lay(text)  # reads; generated names collide: KK_HDR_N_W (field n of hdr, format hdr_n)
    with pytest.raises(streams.LayoutError, match="KK_HDR_N_W is defined twice"):
        emit.constants(k, emit.select(k))


# --- the generated forms --------------------------------------------------------------------


def test_the_three_forms_for_one_unit():
    k = lay()
    sv = emit.svh(k, "lin", "abc1234")
    assert sv.splitlines()[0].startswith("// GENERATED by asp kernel streams emit")
    assert emit.read_stamp(sv) == {"kernel": "k", "commit": "abc1234",
                                   "path": "hw/streams.toml", "sha256": k.sha256,
                                   "unit": "lin"}
    assert "`define KK_HDR_E_LSB 16" in sv and "`define KK_HDR_MAGIC_VALUE 16'hd4c1" in sv
    assert "`define KK_CODES_C_N 8" in sv and "`define KK_S_X_LAST 1" in sv
    assert "`define KK_OP_LIN_RUN 8'h2" in sv and "KK_OP_QUANT" in sv  # quant is a peer
    assert "KK_XS_" not in sv  # a stream lin neither produces nor consumes
    h = emit.cpp(k, "lin", "abc1234")
    assert "#define KK_HDR_MAGIC_VALUE 0xd4c1u" in h and "#ifndef KK_STREAMS_H" in h
    assert emit.svh(k, "lin", "abc1234") == sv  # deterministic
    ns: dict = {}
    exec(emit.py(k, "lin", "abc1234"), ns)  # noqa: S102 - the generated module
    w = ns["pack"]("hdr", n=300, e=-3, mat=4, a4=1)
    assert w == 300 | (0xFD << 16) | (4 << 24) | (1 << 32) | (0xD4C1 << 48)
    assert ns["unpack"]("hdr", w) == {"n": 300, "e": -3, "mat": 4, "a4": 1, "magic": 0xD4C1}
    assert ns["unpack"]("codes", ns["pack"]("codes", c=list(range(8))))["c"] == list(range(8))
    with pytest.raises(ValueError, match="does not fit"):
        ns["pack"]("hdr", n=1 << 16)
    with pytest.raises(ValueError, match="the constant is"):
        ns["pack"]("hdr", magic=1)
    assert ns["KK_HDR_N_W"] == 16 and ns["ENUMS"]["matrix"] == {"qkv": 0, "head": 4}
    with pytest.raises(streams.LayoutError, match="not in \\[layouts\\] units"):
        emit.select(k, "nobody")


# --- a unit study pins the layouts ----------------------------------------------------------


def _kernel(tmp_path: Path, text: str = LAYOUT) -> tuple[Path, str]:
    k = tmp_path / "kernel"
    (k / "hw").mkdir(parents=True)
    (k / "hw" / "streams.toml").write_text(text)
    (k / "study.toml").write_text('[study]\nname = "kernel"\ntop = "seq"\n\n[kernel]\n'
                                  'streams = "hw/streams.toml"\n')
    _git(k, "init", "-q", "-b", "main")
    _git(k, "add", "-A")
    _git(k, "commit", "-qm", "k1")
    return k, _git(k, "rev-parse", "HEAD")


def _unit(tmp_path: Path, commit: str, sha: str, extra: str = "") -> Path:
    root = tmp_path / "lin"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "lin"\ntop = "lin"\n\n[[depends]]\nname = "kk"\n'
        f'path = "../kernel"\ncommit = "{commit}"\nfiles = [{{ path = "hw/streams.toml", '
        f'sha256 = "{sha}", streams = "lin"{extra} }}]\n')
    (root / "model" / "config.py").write_text(
        "PARAMS = {}\n\nfrom agentsparse.flow.params import finalize\n\nfinalize(globals())\n")
    (root / "model" / "test_x.py").write_text("def test_x():\n    assert True\n")
    return root


def _check(root: Path) -> list[depends.Finding]:
    return depends.check(root, depends.declared(tomllib.loads(
        (root / "study.toml").read_text())))


def test_a_unit_takes_its_headers_through_its_pin(tmp_path, monkeypatch):
    k, c1 = _kernel(tmp_path)
    root = _unit(tmp_path, c1, streams.digest(LAYOUT.encode()))
    (dep,) = depends.declared(tomllib.loads((root / "study.toml").read_text()))
    assert dep.files[0].streams == ("lin",) and dep.files[0].emit == ("sv", "py")  # rtl
    found = _check(root)
    assert [f.kind for f in found] == ["mismatch", "mismatch"]
    assert "hw/rtl/gen/kk_streams.svh missing" in found[0].text
    monkeypatch.chdir(root)
    assert cli.main(["kernel", "streams", "emit"]) == 0
    assert (root / "hw/rtl/gen/kk_streams.svh").is_file()
    assert (root / "model/gen/kk_streams.py").is_file()
    assert [f.kind for f in _check(root)] == ["ok"]
    # the kernel's builder edits the layouts, uncommitted: nothing changes here
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace("15:0", "14:0"))
    assert [f.kind for f in _check(root)] == ["ok"]
    # a hand edit of a generated header fails the pin
    sv = root / "hw/rtl/gen/kk_streams.svh"
    sv.write_text(sv.read_text().replace("KK_HDR_E_LSB 16", "KK_HDR_E_LSB 17"))
    (f,) = _check(root)
    assert f.kind == "mismatch" and "differs from what the layouts generate" in f.text
    # with the kernel study not here, the stamp alone is checked: the edit passes that,
    # a header stamped with other layouts does not
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        "../kernel", "../elsewhere"))
    assert [f.kind for f in _check(root)] == ["gap", "gap"]  # not here; stamps only
    sv.write_text(sv.read_text().replace(streams.digest(LAYOUT.encode()), "0" * 64))
    assert [f.kind for f in _check(root)] == ["gap", "gap", "mismatch"]


def test_a_layout_pin_with_no_source_and_no_copy_is_a_gap(tmp_path, monkeypatch):
    """Found 2026-11-27: with no path and no copy, the stamps alone were checked
    and the pin read "OK ... as pinned"; it is a gap, and the golden step is partial."""
    from agentsparse.flow import regress

    k, c1 = _kernel(tmp_path)
    root = _unit(tmp_path, c1, streams.digest(LAYOUT.encode()))
    monkeypatch.chdir(root)
    assert cli.main(["kernel", "streams", "emit"]) == 0
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        'path = "../kernel"\n', ""))
    (f,) = _check(root)
    assert f.kind == "gap" and "checked by their stamps only" in f.text
    golden = regress.Run(root, through="golden", only=["golden"], record=False,
                         echo=None).run()["steps"][-1]
    assert golden["status"] == "partial", golden


def test_the_golden_step_fails_on_a_header_built_against_other_layouts(tmp_path, monkeypatch):
    from agentsparse.flow import regress

    k, c1 = _kernel(tmp_path)
    root = _unit(tmp_path, c1, streams.digest(LAYOUT.encode()))
    monkeypatch.chdir(root)
    assert cli.main(["kernel", "streams", "emit", "--pin", "kk"]) == 0
    out = regress.Run(root, through="golden", only=["golden"], record=False, echo=None).run()
    golden = out["steps"][-1]
    assert golden["status"] == "pass", golden
    assert "pins kk@" in golden["detail"] and "2 generated layout header(s)" in golden["detail"]
    py = root / "model/gen/kk_streams.py"
    py.write_text(py.read_text().replace(streams.digest(LAYOUT.encode()), "1" * 64))
    out = regress.Run(root, through="golden", only=["golden"], record=False, echo=None).run()
    golden = out["steps"][-1]
    assert golden["status"] == "fail" and "generated from layouts 111111111111" \
        in golden["detail"]


def test_moved_layouts_say_whether_the_units_part_changed(tmp_path, monkeypatch):
    k, c1 = _kernel(tmp_path)
    root = _unit(tmp_path, c1, streams.digest(LAYOUT.encode()))
    monkeypatch.chdir(root)
    assert cli.main(["kernel", "streams", "emit"]) == 0
    # a stream lin does not touch
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace(
        'field = [{ name = "z", bits = "7:0" }]',
        'field = [{ name = "z", bits = "6:0" }, { name = "s", bits = "7" }]'))
    _git(k, "commit", "-qam", "k2")
    (f,) = _check(root)
    assert f.kind == "moved" and "re-pin and regenerate" in f.text
    assert "the part for lin did not change" in f.text
    # one lin consumes
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace("15:0", "14:0").replace(
        '"23:16"', '"23:15"'))
    _git(k, "commit", "-qam", "k3")
    (f,) = _check(root)
    assert f.kind == "moved" and "the streams of lin changed" in f.text
    # the re-pin keeps what the file is for
    block = depends.pin_block(root, "kk", "../kernel", "HEAD", ["hw/streams.toml"],
                              {"hw/streams.toml": depends.declared(tomllib.loads(
                                  (root / "study.toml").read_text()))[0].files[0]})
    assert 'streams = "lin", emit = ["sv", "py"]' in block


def test_asp_next_asks_to_re_pin_and_regenerate(tmp_path):
    from test_guide import make_study

    k, c1 = _kernel(tmp_path)
    root = make_study(tmp_path)
    (root / "study.toml").write_text(
        (root / "study.toml").read_text() + '\n[[depends]]\nname = "kk"\npath = "../kernel"\n'
        f'commit = "{c1}"\nfiles = [{{ path = "hw/streams.toml", sha256 = '
        f'"{streams.digest(LAYOUT.encode())}", streams = "lin" }}]\n')
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace("15:0", "14:0").replace(
        '"23:16"', '"23:15"'))
    _git(k, "commit", "-qam", "k2")
    titles = [s.title for s in guide.steps(guide.read(root, lint=False))]
    assert "Re-pin / regenerate kk: the kernel's layouts moved since the pin" in titles


def test_a_layout_header_is_no_parameter_header(tmp_path):
    from agentsparse.flow import params

    root = tmp_path / "s"
    (root / "hw/rtl/gen").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "model/config.py").write_text('PARAMS = {"W": 8}\n')
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "t"\n')
    (root / "hw/rtl/gen/own.svh").write_text("// GENERATED by a script\n")
    (root / "hw/rtl/gen/kk_streams.svh").write_text(emit.svh(lay(), "lin", "c"))
    # a stamped header no [[depends]] declares is checked like any other
    got = params.gen_header_check(root, {"W": 4})
    assert len(got) == 2
    (root / "study.toml").write_text(
        '[study]\nname = "s"\ntop = "t"\n[[depends]]\nname = "kk"\ncommit = "1234567"\n'
        'files = [{ path = "hw/streams.toml", sha256 = "00", streams = "lin" }]\n')
    got = params.gen_header_check(root, {"W": 4})
    assert len(got) == 1 and "own.svh" in got[0]  # the declared layout header is not refused


# --- the kernel study knows its units -------------------------------------------------------


def test_the_unit_declaration():
    raw = tomllib.loads('[kernel]\nstreams = "hw/s.toml"\n[[kernel.unit]]\nname = "lin"\n'
                        'study = "../lin"\ncommit = "1234567"\nlang = "rtl"\n'
                        '[[kernel.unit]]\nname = "seq"\n')
    k = units.declared(raw)
    assert [u.name for u in k.units] == ["lin", "seq"] and [u.name for u in k.other()] == ["lin"]
    for bad, why in (('name = "x"\nstudy = "../x"', "study and commit go together"),
                     ('name = "x"\nstudy = "../x"\ncommit = "HEAD"', "not a commit hash"),
                     ('name = "x"\nlang = "vhdl"', "rtl or hls")):
        with pytest.raises(units.KernelError, match=why):
            units.declared(tomllib.loads(f'[kernel]\nstreams = "s"\n[[kernel.unit]]\n{bad}\n'))
    with pytest.raises(units.KernelError, match="streams"):
        units.declared({"kernel": {}})
    assert units.declared({}) is None


def _unit_study(tmp_path: Path, kernel_sha: str, kernel_commit: str, *, toml: str = "",
                records: tuple = ("sim",), files: dict[str, str] | None = None,
                decisions: str = "") -> tuple[Path, str]:
    """A unit study ("lin", made by test_guide.make_study) with its layouts pinned and
    generated and the given records, committed: (its root, that commit). ``records``:
    "sim" a passing function record, "cost" a cost record, "fail" a failed function
    record, ("control", variant) a passing record of a declared control's variant,
    "mutant" a mutation record with one survivor."""
    import os

    from test_guide import SIM_OK, add, make_study

    from agentsparse import results
    from agentsparse.results.records import start_run

    root = make_study(tmp_path / "u")
    for rel, text in (files or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / "study.toml").write_text(
        (root / "study.toml").read_text() + '\n[[depends]]\nname = "kk"\npath = "../../kernel"\n'
        f'commit = "{kernel_commit}"\nfiles = [{{ path = "hw/streams.toml", sha256 = '
        f'"{kernel_sha}", streams = "lin" }}]\n' + toml)
    here = os.getcwd()
    os.chdir(root)
    try:
        assert cli.main(["kernel", "streams", "emit"]) == 0
    finally:
        os.chdir(here)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "pin")
    start_run(str(root), fresh=True)  # the in-process emit began a run on the dirty tree
    for r in records:
        if r == "sim":
            add(root, "function", "sim_rtl", SIM_OK)
        elif r == "cost":
            add(root, "cost", "synth_fpga", {"lut": (10, "count"), "wns_ns": (0.5, "ns")})
        elif r == "fail":
            rec = add(root, "function", "sim_rtl", {"bit_exact": (False, "bool")}, ok=False)
            decisions += f"\n## 2026-11-27: a negative result\nRecord {rec['id']} failed.\n"
        elif r == "mutant":
            rec = results.record(root, link="function", tier="sim_rtl", metrics={
                "mutants_total": (2, "count"), "mutants_killed": (1, "count"),
                "mutants_survived": (1, "count")}, params={"W": 8, "N": 4,
                                                           "mutated": "tiny_top"},
                note="survived: hw/rtl/tiny_top.sv:16 [arith] `+` -> `-`")
            results.append(root, rec)
        elif isinstance(r, tuple) and r[0] == "control":
            rec = results.record(root, link="function", tier="sim_rtl", metrics=SIM_OK,
                                 params={"W": 8, "N": 4}, variant=r[1])
            results.append(root, rec)
    if decisions:
        (root / "decisions.md").write_text("# Decisions\n" + decisions)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "records")
    return root, _git(root, "rev-parse", "--short", "HEAD")


def _report(k: Path, pin: str, extra: str = "") -> list[units.UnitReport]:
    (k / "study.toml").write_text(
        '[study]\nname = "kernel"\ntop = "seq"\n\n[kernel]\nstreams = "hw/streams.toml"\n'
        f'[[kernel.unit]]\nname = "lin"\nstudy = "../u/tiny"\ncommit = "{pin}"\n'
        'top = "tiny_top"\nlang = "rtl"\n' + extra)
    return units.report(k, tomllib.loads((k / "study.toml").read_text()))[0]


def test_the_kernel_reports_each_unit_at_its_pin(tmp_path):
    k, c1 = _kernel(tmp_path)
    sha = streams.digest(LAYOUT.encode())
    unit, pin = _unit_study(tmp_path, sha, c1)
    reps = _report(k, pin, '[[kernel.unit]]\nname = "seq"\n[[kernel.unit]]\nname = "quant"\n'
                   'study = "../nowhere"\ncommit = "abcdef1"\n')
    lin = reps[0]
    assert lin.health is not None and lin.health.healthy, lin.line()
    assert lin.verified and lin.layouts == "current" and lin.after == 0 and not lin.ancestry
    assert lin.consumes == ["x", "cmd"] and lin.provided == ["tiny_top"]
    line = lin.line()
    assert "at the pin, its own asp next finds a passing function record and no failed, " \
        "dirty, stale or untraceable latest record, no uncaught negative control and none of " \
        "its own pins off (1 records" in line
    assert "function to sim_rtl" in line and units.NO_NAME_CHECK in line
    assert "its headers at the pin are what the current layouts" in line
    assert reps[2].repo is None and "not verified" in reps[2].line()
    # the unit study goes on: its HEAD changes the RTL; at the pin nothing is stale
    (unit / "hw/rtl/tiny_top.sv").write_text((unit / "hw/rtl/tiny_top.sv").read_text()
                                             .replace("a + b", "a - b"))
    _git(unit, "commit", "-qam", "change")
    (lin,) = _report(k, pin)
    assert lin.health.healthy and lin.after == 1
    # the kernel's layouts move: the unit was built against older ones
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace("15:0", "14:0").replace(
        '"23:16"', '"23:15"'))
    (lin,) = _report(k, pin)
    assert lin.layouts == "older" and "built against older layouts" in lin.layouts_text


@pytest.mark.parametrize("kind,want", [
    ("nofunction", "no passing function record of its own design"),
    ("control", "negative control mutant-x NOT CAUGHT"),
    ("cited", "1 failed latest record(s) (1 of them cited as negative results)"),
])
def test_unit_health_is_its_own_asp_nexts_reading(tmp_path, kind, want):
    """Found 2026-11-27: "healthy" was said of a unit whose own asp next reported
    an uncaught negative control, of one with no passing function record, and of one whose
    failed candidate was excused by a citation."""
    k, c1 = _kernel(tmp_path)
    sha = streams.digest(LAYOUT.encode())
    args: dict = {"nofunction": {"records": ("cost",)},
                  "control": {"records": ("sim", ("control", "mutant-x")),
                              "toml": '[[negative_control]]\nvariant = "mutant-x"\n'
                                      'why = "a planted fault the bench must catch"\n'},
                  "cited": {"records": ("sim", "fail")}}[kind]
    _, pin = _unit_study(tmp_path, sha, c1, **args)
    (lin,) = _report(k, pin)
    assert not lin.health.healthy, lin.line()
    assert want in lin.line(), lin.line()


def test_mutation_survivors_are_shown_and_the_pin_must_be_on_the_branch(tmp_path):
    k, c1 = _kernel(tmp_path)
    sha = streams.digest(LAYOUT.encode())
    unit, pin = _unit_study(tmp_path, sha, c1, records=("sim", "mutant"))
    (lin,) = _report(k, pin)
    assert lin.health.survivors == 1 and lin.health.survivor_states["none"] == 1
    assert "mutation: 1 survivor(s), 1 with no state recorded" in lin.line()
    # a pin on a side branch, the study's HEAD on another: off its branch, not "after"
    _git(unit, "checkout", "-q", "-b", "side")
    (unit / "notes.txt").write_text("x")
    _git(unit, "add", "-A")
    _git(unit, "commit", "-qm", "side")
    side = _git(unit, "rev-parse", "--short", "HEAD")
    _git(unit, "checkout", "-q", "main")
    (unit / "more.txt").write_text("y")
    _git(unit, "add", "-A")
    _git(unit, "commit", "-qm", "main moves")
    (lin,) = _report(k, side)
    assert lin.after == 0 and "the pin is off its branch" in lin.line()
    from agentsparse.guide.advice import _units

    titles = [s.title for s in _units(guide.read(k, lint=False))]
    assert "Unit lin: the pin is not on its study's history" in titles


def test_layouts_at_the_pin_are_regenerated_not_read_from_stamps(tmp_path):
    """Found 2026-11-27: a header edited at the pin with its stamp kept read
    "built against the current layouts"."""
    k, c1 = _kernel(tmp_path)
    sha = streams.digest(LAYOUT.encode())
    unit, _ = _unit_study(tmp_path, sha, c1)
    sv = unit / "hw/rtl/gen/kk_streams.svh"
    sv.write_text(sv.read_text().replace("KK_HDR_E_LSB 16", "KK_HDR_E_LSB 17"))
    _git(unit, "commit", "-qam", "edit the header")
    (lin,) = _report(k, _git(unit, "rev-parse", "--short", "HEAD"))
    assert lin.layouts == "older" and "not what they generate" in lin.layouts_text
    assert not lin.health.healthy and "its pin kk: hw/rtl/gen/kk_streams.svh differs" \
        in lin.line()


def test_the_unit_judgement_is_cached_by_pin_layouts_and_framework(tmp_path, monkeypatch):
    k, c1 = _kernel(tmp_path)
    _, pin = _unit_study(tmp_path, streams.digest(LAYOUT.encode()), c1)
    monkeypatch.setattr(units, "_framework", lambda: "0.2.0+abc1234")
    (first,) = _report(k, pin)
    assert list((k / "build" / "kernel-units").glob("*/judged-*.json"))

    def boom(*a, **kw):
        raise AssertionError("judged again")

    monkeypatch.setattr(units, "judge", boom)
    (again,) = _report(k, pin)
    assert again.line() == first.line()
    monkeypatch.setattr(units, "_framework", lambda: "0.2.0+abc1234.dirty")  # not cached
    with pytest.raises(AssertionError, match="judged again"):
        _report(k, pin)


LANE_SV = """// Module:     lane
// Function:   Adds two numbers.
// Golden:     model/tiny.py::add
// Latency:    combinational
// Interfaces: a, b; y
// Parameters: W

`include "params.svh"

module lane (
    input  logic [`W-1:0] a,
    input  logic [`W-1:0] b,
    output logic [`W:0]   y
);
  assign y = a + b;
endmodule
"""


def test_the_module_plan_counts_what_verified_units_provide(tmp_path):
    """Found 2026-11-27: a unit counted as present by name, verified or not, and
    a plan entry larger than the unit's top was satisfied by the unit's name."""
    from test_guide import make_study

    k, c1 = _kernel(tmp_path)
    _, pin = _unit_study(tmp_path, streams.digest(LAYOUT.encode()), c1,
                         files={"hw/rtl/lane.sv": LANE_SV})
    root = make_study(tmp_path / "kk")  # the kernel: its own tiny_top
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "- `tiny_top`: the adder; golden `model/tiny.py::add`",
        "- `tiny_top`: the adder; golden `model/tiny.py::add`\n- `lane`: study lin\n"
        "- `lin`: lanes and the collector\n- `q_top`: study q"))
    (root / "hw" / "streams.toml").write_text(LAYOUT)
    (root / "study.toml").write_text((root / "study.toml").read_text() + (
        '\n[kernel]\nstreams = "hw/streams.toml"\n'
        f'[[kernel.unit]]\nname = "lin"\nstudy = "../../u/tiny"\ncommit = "{pin}"\n'
        'provides = ["lane"]\n[[kernel.unit]]\nname = "seq"\n'
        '[[kernel.unit]]\nname = "quant"\nstudy = "../nowhere"\ncommit = "abcdef1"\n'
        'provides = ["q_top"]\n'))
    state = guide.read(root, lint=False)
    found = guide.steps(state)
    # lane: provided by lin, verified; lin (the plan's lanes and collector): nobody's;
    # q_top: quant's, not verified, so not present and not a module to write here
    assert [s.title for s in found if s.phase == "modules"] == [
        "Write module lin (golden function first)"]
    state.lint_ok = True  # the hardware line is printed once lint has run
    text = guide.render(state, found)
    assert ("module plan 2/4 present (1 of them provided by other studies' units verified "
            "at their pins); 1 of another study's unit, not verified at its pin: q_top") in text
    assert "Unit quant is not verified here" in [s.title for s in found]


def test_one_pin_serves_several_units_of_a_study(tmp_path, monkeypatch):
    k, c1 = _kernel(tmp_path)
    root = _unit(tmp_path, c1, streams.digest(LAYOUT.encode()))
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        'streams = "lin"', 'streams = ["lin", "quant"]'))
    monkeypatch.chdir(root)
    assert cli.main(["kernel", "streams", "emit"]) == 0
    sv = (root / "hw/rtl/gen/kk_streams.svh").read_text()
    assert emit.read_stamp(sv)["unit"] == "lin,quant"
    assert "KK_XS_Z_LSB" in sv and "KK_HDR_N_LSB" in sv  # quant's xs and lin's x
    assert [f.kind for f in _check(root)] == ["ok"]


# --- named parameters, wide constants, word checks -------------------------------------------

PARAM_LAYOUT = """
[layouts]
kernel = "k"
prefix = "KK"
units  = ["a", "b"]
params = { W_E = 4 }

[format.vec]
width = "32*W_E"
field = [{ name = "lane", bits = "31:0", type = "f32", count = "W_E" }]

[format.hdr]
width = "32*W_E"
rest  = "zero"
field = [{ name = "n", bits = "31:0" }, { name = "m", bits = "63:32" }]

[[stream]]
name = "v"
producer = "a"
consumer = "b"
formats = ["vec", "hdr"]
last = "sideband"
"""


def test_widths_and_bits_may_name_parameters():
    k = lay(PARAM_LAYOUT)
    assert k.formats["vec"].width == 128 and k.formats["vec"].fields[0].count == 4
    assert streams.loads(PARAM_LAYOUT.encode(), "x", {"W_E": 16}).formats["vec"].width == 512
    with pytest.raises(streams.LayoutError, match="at W_E=1: .*bits 63:32 are outside"):
        streams.loads(PARAM_LAYOUT.encode(), "x", {"W_E": 1})
    sv = emit.svh(k, "b", "c", live={"W_E"})
    assert '`include "params.svh"' in sv and "`define KK_VEC_W (32*`W_E)" in sv
    assert "`define KK_VEC_LANE_N (`W_E)" in sv
    assert "`define KK_VEC_W 128" in emit.svh(k, "b", "c")  # no live name: the default
    h = emit.cpp(k, "b", "c", live={"W_E"})
    assert '#include "params.h"' in h and "#define KK_VEC_W (32*W_E)" in h
    ns: dict = {}
    import sys
    import types

    sys.modules["config"] = types.SimpleNamespace(PARAMS={"W_E": 8})
    try:
        exec(emit.py(k, "b", "c", live={"W_E"}), ns)  # noqa: S102 - the generated module
    finally:
        del sys.modules["config"]
    assert ns["KK_VEC_W"] == 256 and ns["FORMATS"]["vec"]["fields"]["lane"][2] == 8


def test_a_point_that_breaks_the_layouts_fails_the_pin(tmp_path):
    k, c1 = _kernel(tmp_path, PARAM_LAYOUT)
    root = _unit(tmp_path, c1, streams.digest(PARAM_LAYOUT.encode()))
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        'streams = "lin"', 'streams = "b"'))
    (root / "model" / "config.py").write_text(
        'PARAMS = {"W_E": 4}\n\nfrom agentsparse.flow.params import finalize\n\n'
        "finalize(globals())\n")
    import os

    here = os.getcwd()
    os.chdir(root)
    try:
        assert cli.main(["kernel", "streams", "emit"]) == 0
    finally:
        os.chdir(here)
    deps = depends.declared(tomllib.loads((root / "study.toml").read_text()))
    assert [f.kind for f in depends.check(root, deps)] == ["ok"]
    assert [f.kind for f in depends.check(root, deps, {"W_E": 16})] == ["ok"]  # one header
    (f,) = depends.check(root, deps, {"W_E": 1})
    assert f.kind == "mismatch" and "do not check: " in f.text and "at W_E=1" in f.text


@pytest.mark.parametrize("old,new,why", [
    ("values = { qkv = 0, head = 4 }", "values = { qkv = 0, head = 4 }\nbits = true\n"
     "[enum.fl]\nbits = true\nvalues = { P = 0, Q = 0 }", "two names have one bit"),
    ('{ name = "e",     bits = "23:16", type = "int" }',
     '{ name = "e",     bits = "47:16", type = "f32", enum = "matrix" }',
     "an f32 field names no enumeration"),
    ('units  = ["seq", "quant", "lin"]', 'units  = ["seq", "quant", "lin", "idle"]',
     "no stream names idle"),
])
def test_what_the_loader_refuses_since_the_review(old, new, why):
    assert old in LAYOUT
    assert any(why in p for p in problems(LAYOUT.replace(old, new))), why


def test_wide_constants_and_word_checks():
    text = LAYOUT.replace('{ name = "magic", bits = "63:48", value = 0xD4C1 },',
                          '{ name = "magic", bits = "47:40", value = 0xD4 },') + \
        '\n[format.wide]\nwidth = 128\nrest = "zero"\nfield = [{ name = "huge", bits = ' \
        '"95:0", value = 0x123456789abcdef012345678 }]\n[[stream]]\nname = "w"\n' \
        'producer = "quant"\nconsumer = "lin"\nformats = ["wide"]\n'
    text = text.replace('{ name = "a4",    bits = "32", type = "flag" },',
                        '{ name = "a4",    bits = "32", type = "flag" },\n'
                        '  { name = "pad", bits = "39:33" },')
    k = lay(text)
    h = emit.cpp(k, "lin", "c")
    assert "0x123456789abcdef012345678" not in h  # never one truncated literal
    assert "#define KK_WIDE_HUGE_VALUE_PIECES 3" in h
    assert "#define KK_WIDE_HUGE_VALUE_P0 0x12345678u" in h
    assert "#define KK_WIDE_HUGE_VALUE_P2 0x12345678u" in h
    assert "#define KK_WIDE_OK(w) (((w)(KK_WIDE_HUGE_LSB + 31, KK_WIDE_HUGE_LSB + 0) == " \
        "KK_WIDE_HUGE_VALUE_P0)" in h and "((w)(127, 96) == 0)" in h
    sv = emit.svh(k, "lin", "c")
    assert "`define KK_WIDE_HUGE_VALUE 96'h123456789abcdef012345678" in sv
    assert "`define KK_HDR_OK(w) ((w[`KK_HDR_MAGIC_MSB:`KK_HDR_MAGIC_LSB] == " \
        "`KK_HDR_MAGIC_VALUE) && (w[63:48] == '0))" in sv
    ns: dict = {}
    exec(emit.py(k, "lin", "c"), ns)  # noqa: S102 - the generated module
    good = ns["pack"]("hdr", n=1)
    assert ns["problems"]("hdr", good) == [] and ns["unpack"]("hdr", good)["n"] == 1
    with pytest.raises(ValueError, match="the constant is 0xd4"):
        ns["unpack"]("hdr", good & ~(0xFF << 40))
    with pytest.raises(ValueError, match="bits no field covers are not 0"):
        ns["unpack"]("hdr", good | (1 << 50))
    assert ns["unpack"]("hdr", good | (1 << 50), strict=False)["n"] == 1


def test_the_cpp_wide_constant_compiles_to_its_value(tmp_path):
    import shutil

    if shutil.which("g++") is None:
        pytest.skip("no g++ on this host")
    text = LAYOUT + ('\n[format.wide]\nwidth = 128\nrest = "zero"\nfield = [{ name = '
                     '"huge", bits = "95:0", value = 0x123456789abcdef012345678 }]\n'
                     '[[stream]]\nname = "w"\nproducer = "quant"\nconsumer = "lin"\n'
                     'formats = ["wide"]\n')
    (tmp_path / "kk_streams.h").write_text(emit.cpp(lay(text), "lin", "c"))
    (tmp_path / "t.cpp").write_text(
        '#include "kk_streams.h"\nint main() { return (KK_WIDE_HUGE_VALUE_P0 == 0x12345678u '
        "&& KK_WIDE_HUGE_VALUE_P1 == 0x9abcdef0u && KK_WIDE_HUGE_VALUE_P2 == 0x12345678u) "
        "? 0 : 1; }\n")
    subprocess.run(["g++", "-Wall", "-Werror", "-I", str(tmp_path), str(tmp_path / "t.cpp"),
                    "-o", str(tmp_path / "t")], check=True)
    assert subprocess.run([str(tmp_path / "t")]).returncode == 0


def test_asp_kernel_streams_check(tmp_path, monkeypatch, capsys):
    k, _ = _kernel(tmp_path)
    monkeypatch.chdir(k)
    assert cli.main(["kernel", "streams", "check"]) == 1  # units without an entry
    assert "no [[kernel.unit]] entry" in capsys.readouterr().out
    assert cli.main(["kernel", "streams", "check", "hw/streams.toml"]) == 0
    assert "3 unit(s)" in capsys.readouterr().out
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace("15:0", "16:0"))
    assert cli.main(["kernel", "streams", "check", "hw/streams.toml"]) == 1
    assert "overlap" in capsys.readouterr().out
    assert cli.main(["kernel", "streams", "emit", "--unit", "lin", "--out",
                     str(tmp_path / "o")]) == 1  # the layouts do not check
    (k / "hw" / "streams.toml").write_text(LAYOUT)
    assert cli.main(["kernel", "streams", "emit", "--unit", "lin", "--out",
                     str(tmp_path / "o")]) == 0
    got = emit.read_stamp((tmp_path / "o" / "kk_streams.svh").read_text())
    assert got is not None and got["unit"] == "lin" and len(got["commit"]) == 12


def test_emit_out_is_from_where_the_caller_stands(tmp_path, monkeypatch):
    """With -C, a relative --out names a place from the caller's directory (the
    framework's rule since 2026-11-27: asp -C <study> export --out x wrote into the
    study)."""
    k, _ = _kernel(tmp_path)
    here = tmp_path / "caller"
    here.mkdir()
    monkeypatch.chdir(here)
    assert cli.main(["-C", str(k), "kernel", "streams", "emit", "--unit", "lin", "--out",
                     "o", "--form", "sv"]) == 0
    assert (here / "o" / "kk_streams.svh").is_file() and not (k / "o").exists()


def test_the_cache_holds_only_the_judgement_at_the_pin(tmp_path, monkeypatch):
    """Found 2026-11-27: the cache served ``provided`` and the layouts verdict,
    which depend on the kernel's declaration and files; two copies of one kernel study
    shared one cache; the kernel's ASP_PARAMS reached the read of the unit."""
    k, c1 = _kernel(tmp_path)
    _, pin = _unit_study(tmp_path, streams.digest(LAYOUT.encode()), c1)
    monkeypatch.setattr(units, "_framework", lambda: "0.2.0+abc1234")
    (first,) = _report(k, pin)
    assert first.provided == ["tiny_top"]
    (again,) = _report(k, pin, 'provides = ["nothing_here"]\n')  # the same pin, cached
    assert again.provided == [] and "not at the pin: nothing_here" in again.line()
    (k / "hw" / "streams.toml").write_text(LAYOUT.replace("15:0", "14:0").replace(
        '"23:16"', '"23:15"'))  # the kernel's layouts move: seen at once
    (moved,) = _report(k, pin)
    assert moved.layouts == "older"
    # a copy of the kernel study (same name, same [build] dir) keeps its own cache
    import shutil

    other = tmp_path / "copy" / "kernel"
    shutil.copytree(k, other)
    assert units._cache_dir(other) != units._cache_dir(k)
    # the kernel's one-run overrides do not reach the unit: a name the unit does not
    # define would make its parameters an error there
    monkeypatch.setenv("ASP_PARAMS", '{"NOT_A_UNIT_PARAM": 1}')
    monkeypatch.setattr(units, "_framework", lambda: "")  # no cache: judged now
    (k / "hw" / "streams.toml").write_text(LAYOUT)
    (clean,) = _report(k, pin)
    assert clean.health.healthy and not clean.health.error, clean.line()
    import os

    assert os.environ["ASP_PARAMS"] == '{"NOT_A_UNIT_PARAM": 1}'  # put back


def test_a_unit_at_other_layout_values_is_not_current(tmp_path):
    """A unit built at W_E = 8 against the kernel's 16 read "current"."""
    text = PARAM_LAYOUT.replace("params = { W_E = 4 }", "params = { W_E = 16 }").replace(
        'units  = ["a", "b"]', 'units  = ["seq", "lin"]').replace(
        'producer = "a"\nconsumer = "b"', 'producer = "seq"\nconsumer = "lin"')
    k, c1 = _kernel(tmp_path, text)
    sha = streams.digest(text.encode())
    unit, pin = _unit_study(tmp_path, sha, c1)
    (lin,) = _report(k, pin)
    assert lin.layouts == "current" and "at W_E=16" in lin.layouts_text, lin.line()
    (unit / "model" / "config.py").write_text('PARAMS = {"W": 8, "N": 4, "W_E": 8}\n')
    import os

    here = os.getcwd()
    os.chdir(unit)
    try:
        assert cli.main(["kernel", "streams", "emit"]) == 0  # headers read the unit's W_E
    finally:
        os.chdir(here)
    _git(unit, "add", "-A")
    _git(unit, "commit", "-qm", "W_E 8")
    (lin,) = _report(k, _git(unit, "rev-parse", "--short", "HEAD"))
    assert lin.layouts == "values" and "W_E=8 where the kernel is at 16" in lin.layouts_text
    assert not lin.healthy


def test_a_clone_whose_objects_are_gone_is_made_again(tmp_path):
    """A clone whose alternates broke read as clean (its git status failed
    with empty output) and was reused."""
    k, c1 = _kernel(tmp_path)
    unit, pin = _unit_study(tmp_path, streams.digest(LAYOUT.encode()), c1)
    full = _git(unit, "rev-parse", "HEAD")
    cache = tmp_path / "cache"
    at = units.materialize(unit, full, cache)
    (at / ".git" / "objects" / "info" / "alternates").unlink()
    assert subprocess.run(["git", "-C", str(at), "status", "--porcelain"],
                          capture_output=True).returncode != 0
    again = units.materialize(unit, full, cache)
    assert subprocess.run(["git", "-C", str(again), "status", "--porcelain"],
                          capture_output=True).returncode == 0


def test_reading_a_unit_leaves_the_kernels_import_path_as_it_was(tmp_path):
    """The unit's config.py runs in the kernel's process; what it adds to
    sys.path, and the modules it imports from the clone, do not stay."""
    import sys

    k, c1 = _kernel(tmp_path)
    unit, _ = _unit_study(tmp_path, streams.digest(LAYOUT.encode()), c1)
    (unit / "model" / "config.py").write_text(
        'import sys\nsys.path.insert(0, "/nowhere/unit-path")\nPARAMS = {"W": 8, "N": 4}\n')
    _git(unit, "commit", "-qam", "a config that edits sys.path")
    before = list(sys.path)
    _report(k, _git(unit, "rev-parse", "--short", "HEAD"))
    assert sys.path == before and "/nowhere/unit-path" not in sys.path


def test_a_streams_count_is_a_bundle():
    """2026-11-27: a stream's ``count`` is the bundle of the units' ``[stream x N]`` group
    (N lanes of the same formats between the same two units), not a family (one stream per
    unit of a list); it reads the layouts' parameters and is emitted as ``_N``."""
    text = PARAM_LAYOUT.replace("params = { W_E = 4 }", "params = { W_E = 4, NP = 3 }") \
        .replace('last = "sideband"\n', 'last = "sideband"\ncount = "NP"\n')
    k = lay(text)
    (v,) = k.streams
    assert (v.count, v.lanes) == ("NP", 3)
    assert "`define KK_S_V_N (`NP)" in emit.svh(k, "b", "c", live={"W_E", "NP"})
    assert "`define KK_S_V_N 3" in emit.svh(k, "b", "c")
    assert any("count " in p and "NOPE is not a [layouts] params name" in p
               for p in problems(text.replace('count = "NP"', 'count = "NOPE"')))
    fam = LAYOUT.replace('consumer = ["quant", "lin"]', 'consumer = ["quant", "lin"]\ncount = 2')
    assert any("do not go together" in p for p in problems(fam))
