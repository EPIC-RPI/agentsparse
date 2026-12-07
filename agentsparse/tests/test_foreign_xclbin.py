"""Foreign xclbins: the view of ``xclbinutil --info`` and ``xbutil examine``, the
interface-UUID check, the job file and its plan, a run through a stand-in helper, and its
record (``docs/foreign-xclbin.md``).

Under ``tests/data/xclbin/``: ``opspa4.*`` are trimmed tool outputs on our own operator
kernel (build command lines dropped). ``syn_scan.*`` and ``syn_merge.*`` are synthetic,
written by ``tests/data/xclbin/gen.py`` (kernels, arguments, banks, widths and clocks of
our own invention, in the tools' text layout; :func:`test_the_synthetic_views_are_the_generators`
checks they are its output). ``syn_scan`` (``GridScan``) is a v++ 2022.2 link with no
utilisation in the xclbin whose kernel clock the link scaled from 250 to 231.5 MHz, with a
source on a group of four banks, two buffers on DDR ``bank1`` and an ``unsigned int``
scalar; ``syn_merge`` (``TileMerge``) is a v++ 2023.2 link that carries its routed use and
met 250 MHz. Each compute unit is named after its kernel, as a TAPA link names it. No test
needs an xclbin or the card.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

from agentsparse.foreign import job as jobmod
from agentsparse.foreign import runner
from agentsparse.hwtools import xclbin as xb
from agentsparse.results import records as rec_mod

DATA = Path(__file__).parent / "data" / "xclbin"
CARD_IF = "fb2b2c5a19ed63593fea95f51fbc8eb9"
BDF = "0000:41:00.1"


def view(name: str) -> dict:
    return xb.parse_info((DATA / f"{name}.info.txt").read_text(),
                         json.loads((DATA / f"{name}.sys.json").read_text()),
                         (DATA / f"{name}.emb.xml").read_text())


def card(tmp_path: Path, interface: str = CARD_IF) -> dict:
    """``card_state`` from the captured ``xbutil examine`` and a stand-in sysfs."""
    sysfs = tmp_path / "sysfs"
    (sysfs / BDF).mkdir(parents=True, exist_ok=True)
    (sysfs / BDF / "interface_uuids").write_text(interface + "\n")
    (sysfs / BDF / "xclbinuuid").write_text("63db0ca9-eb87-001e-d0e7-ff796ce63763\n")
    devices = xb.parse_examine(json.loads((DATA / "xbutil_examine.json").read_text()))
    for d in devices:
        ids, src = xb.card_interfaces(d["bdf"], d["logic_uuid"], sysfs=sysfs, firmware=())
        d.update(interface_uuids=ids, interface_source=src,
                 loaded_xclbin=xb.loaded_xclbin(d["bdf"], sysfs=sysfs))
    return {"devices": devices, "xrt": "2.16.204"}


# ── the view ─────────────────────────────────────────────────────────────────────────


def test_own_bitstream_view():
    v = view("opspa4")
    assert v["xclbin_uuid"] == "63db0ca9eb87001ed0e7ff796ce63763"
    assert v["interface_uuids"] == [CARD_IF]
    assert v["platform_vbnv"] == "xilinx_u280_gen3x16_xdma_1_202211_1"
    assert v["kernel_clock"]["achieved_mhz"] == 300.0
    assert "SYSTEM_METADATA" in v["sections"] and "GROUP_TOPOLOGY" in v["sections"]
    (k,) = v["kernels"]
    args = k["instances"][0]["args"]
    assert [(a["name"], a["index"], a["offset"], a["kind"]) for a in args] == [
        ("in_mem", 0, 0x800, "buffer"), ("res_mem", 1, 0x808, "buffer"),
        ("out_mem", 2, 0x810, "buffer")]
    assert args[0]["memories"] == [f"HBM[{i}]" for i in range(8)]
    # v++ 2023.2 records the routed use of the dynamic region in the xclbin
    res = v["resources"]
    assert res["design_state"] == "routed"
    assert res["used"]["LUT"] == 93252 and res["used"]["DSP"] == 324
    assert res["available"]["LUT"] == 1133280


def test_the_synthetic_views_are_the_generators(tmp_path):
    """The committed ``syn_*`` files are what ``gen.py`` writes (so they are visibly ours
    and reproducible)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("xclbin_gen", DATA / "gen.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    gen.main(tmp_path)
    for stem in gen.STEMS:
        for suffix in (".info.txt", ".emb.xml", ".sys.json"):
            name = stem + suffix
            assert (tmp_path / name).read_text() == (DATA / name).read_text(), name


def test_foreign_scan_view():
    v = view("syn_scan")
    assert v["interface_uuids"] == [CARD_IF]
    assert v["xclbin_uuid"] == "c4a1e09b5d3f4e27a8b671f20d93ce58"
    assert v["generated_by"].startswith("v++ (2022.2)")
    kc = v["kernel_clock"]
    assert (kc["requested_mhz"], kc["achieved_mhz"]) == (250.0, 231.5)
    assert v["resources"] is None  # a 2022.2 link carries no utilisation
    (k,) = v["kernels"]
    assert k["name"] == "GridScan" and k["instances"][0]["name"] == "GridScan"
    assert k["instances"][0]["base_address"] == 0x1800000
    ports = {p["name"]: p for p in k["ports"]}
    assert len(ports) == 7 and ports["m_axi_src"]["width_bits"] == 512
    assert ports["m_axi_hist_hi"]["width_bits"] == 32 and ports["s_axi_control"]["mode"] == "slave"
    args = {a["name"]: a for a in k["instances"][0]["args"]}
    assert list(args) == ["cfg", "src", "dst", "hist_lo", "hist_hi", "trace", "n_rows", "mask"]
    assert args["cfg"]["memories"] == ["bank1"] and args["trace"]["memories"] == ["bank1"]
    assert args["src"]["memories"] == ["HBM[0]", "HBM[1]", "HBM[2]", "HBM[3]"]  # one line each
    assert args["hist_hi"]["offset"] == 0x10 + 4 * 12  # 12 bytes a pointer
    assert args["n_rows"] == {**args["n_rows"], "kind": "scalar", "index": 6,
                              "size": 4, "type": "int", "offset": 0x10 + 6 * 12}
    assert args["mask"] == {**args["mask"], "index": 7, "type": "unsigned int",
                            "offset": 0x10 + 6 * 12 + 8}
    mems = {m["tag"]: m for m in v["memories"]}
    assert {t for t, m in mems.items() if m["used"]} == {
        *(f"HBM[{b}]" for b in (0, 1, 2, 3, 4, 6, 7)), "bank1"}
    assert mems["HBM[5]"]["used"] is False and mems["bank0"]["used"] is False
    assert (mems["bank1"]["index"], mems["bank1"]["size"]) == (33, 0x400000000)
    assert (mems["HBM[6]"]["base"], mems["HBM[6]"]["size"]) == (6 << 28, 1 << 28)


def test_foreign_merge_view():
    v = view("syn_merge")
    args = v["kernels"][0]["instances"][0]["args"]
    assert [(a["name"], a["kind"], a["memories"]) for a in args] == [
        ("left", "buffer", ["HBM[10]"]), ("right", "buffer", ["HBM[11]"]),
        ("merged", "buffer", ["HBM[12]"]), ("pivots", "buffer", ["HBM[14]"]),
        ("n", "scalar", [])]
    assert v["kernel_clock"]["achieved_mhz"] == v["kernel_clock"]["requested_mhz"] == 250.0
    # a 2023.2 link: the routed use of the dynamic region is in SYSTEM_METADATA
    res = v["resources"]
    assert res["design_state"] == "routed" and res["used"]["LUT"] == 48211
    assert res["used"]["URAM"] == 8 and "URAM" not in res["available"]  # "" is no number
    assert {m["tag"]: m["used"] for m in v["memories"]}["bank1"] is False


def test_view_without_embedded_metadata_falls_back_on_the_signature():
    text = (DATA / "syn_scan.info.txt").read_text()
    v = xb.parse_info(text)  # no EMBEDDED_METADATA, no SYSTEM_METADATA
    args = v["kernels"][0]["instances"][0]["args"]
    assert args[6]["type"] == "int" and args[6]["kind"] == "scalar"
    assert args[7]["type"] == "unsigned int" and args[7]["kind"] == "scalar"
    assert args[1]["kind"] == "buffer" and args[1]["type"] == "void*"
    assert [a["index"] for a in args] == list(range(8))
    assert v["resources"] is None


def test_split_signature_keeps_template_commas():
    sig = "k (hls::vector<float, 8>* a, ap_uint<512>* b, int n, unsigned int m)"
    assert xb.split_signature(sig) == [("hls::vector<float, 8>*", "a"),
                                       ("ap_uint<512>*", "b"), ("int", "n"),
                                       ("unsigned int", "m")]


def test_format_info_prints_the_verdict_and_memories(tmp_path):
    v = view("syn_scan")
    text = xb.format_info(v, xb.compatibility(v, card(tmp_path)))
    assert "LOADABLE on 0000:41:00.1" in text and "names differ (not compared)" in text
    assert "achieved 231.5 MHz  <- kernel clock" in text
    assert "resources: not in the xclbin" in text
    assert "-> HBM[4]" in text and "-> bank1 (DDR[1])" in text


# ── loadable by interface UUID, names as information ────────────────────────────────


@pytest.mark.parametrize("name", ["opspa4", "syn_scan", "syn_merge"])
def test_all_three_load_although_the_names_differ(tmp_path, name):
    c = xb.compatibility(view(name), card(tmp_path))
    assert c["loadable"], c["why"]
    assert c["names_match"] is False  # the link platform and the installed shell differ
    assert c["card_shell"] == "xilinx_u280_gen3x16_xdma_base_1"
    assert c["interface_uuid"] == CARD_IF and c["device"] == BDF


def test_another_shell_is_refused_even_with_the_same_name(tmp_path):
    v = view("opspa4")
    state = card(tmp_path, interface="00" * 16)
    state["devices"][0]["shell"] = v["platform_vbnv"]  # a name check would accept it
    c = xb.compatibility(v, state)
    assert not c["loadable"] and c["names_match"] is True
    assert "a different shell" in c["why"]


def test_device_selection_and_missing_interface(tmp_path):
    v = view("opspa4")
    state = card(tmp_path)
    assert xb.compatibility(v, state, BDF)["loadable"]
    assert xb.compatibility(v, state, 0)["loadable"]
    assert not xb.compatibility(v, state, 3)["loadable"]
    assert not xb.compatibility(v, state, "0000:01:00.1")["loadable"]
    state["devices"][0]["interface_uuids"] = []
    assert "could not be read" in xb.compatibility(v, state)["why"]


def test_card_interfaces_from_the_installed_shell_metadata(tmp_path):
    fw = tmp_path / "fw" / "283bab8f654d8674968f4da57f7fa5d7"
    fw.mkdir(parents=True)
    (fw / "partition_metadata.json").write_text(json.dumps({"partition_metadata": {
        "logic_uuid": "283bab8f654d8674968f4da57f7fa5d7",
        "interfaces": [{"interface_uuid": CARD_IF}]}}))
    ids, src = xb.card_interfaces(BDF, "283BAB8F-654D-8674-968F-4DA57F7FA5D7",
                                  sysfs=tmp_path / "none", firmware=(tmp_path / "fw",))
    assert ids == [CARD_IF] and src.endswith("partition_metadata.json")


def test_examine_devices():
    (d,) = xb.parse_examine(json.loads((DATA / "xbutil_examine.json").read_text()))
    assert d == {"bdf": BDF, "shell": "xilinx_u280_gen3x16_xdma_base_1",
                 "logic_uuid": "283bab8f654d8674968f4da57f7fa5d7", "ready": True}


# ── the job and its plan ─────────────────────────────────────────────────────────────


def write_job(tmp_path: Path, body: str, name: str = "job.toml") -> Path:
    p = tmp_path / name
    p.write_text(f'xclbin = "{tmp_path / "k.xclbin"}"\n' + body)
    return p


def test_scalars_are_packed_by_declared_type():
    assert jobmod.pack_scalar(1931, "int", 4) == (1931).to_bytes(4, "little")
    assert jobmod.pack_scalar(-1, "int", 4) == b"\xff\xff\xff\xff"
    assert jobmod.pack_scalar(0x80000000, "unsigned int", 4) == b"\x00\x00\x00\x80"
    assert jobmod.pack_scalar(0.5, "float", 4) == b"\x00\x00\x00\x3f"
    assert jobmod.pack_scalar(1, "ulong", 8) == (1).to_bytes(8, "little")
    for bad in ((0x80000000, "int", 4), (-1, "unsigned int", 4), (1.5, "int", 4)):
        with pytest.raises(ValueError):
            jobmod.pack_scalar(*bad)


def test_plan_of_a_merge_job(tmp_path):
    v = view("syn_merge")
    (tmp_path / "left.bin").write_bytes(b"\x01" * 100)
    job = jobmod.load(write_job(tmp_path, '[buffers.left]\nsize = 4096\n'
                                'fill = [{file = "left.bin", at = 16}]\nread = "left_back.bin"\n'
                                '[buffers.right]\nsize = 4096\n[buffers.merged]\nsize = 8192\n'
                                '[buffers.pivots]\nsize = 12288\n[scalars]\nn = 176\n'))
    plan = jobmod.plan(job, v)
    assert plan.kernel == "TileMerge"
    assert [(b.name, b.index, b.size, b.memory) for b in plan.buffers] == [
        ("left", 0, 4096, "HBM[10]"), ("right", 1, 4096, "HBM[11]"),
        ("merged", 2, 8192, "HBM[12]"), ("pivots", 3, 12288, "HBM[14]")]
    assert plan.buffers[0].fills[0].length == 100
    assert plan.scalars == [("n", 4, (176).to_bytes(4, "little"), 176)]
    lines = plan.lines(job.xclbin, BDF, job.timeout_s, job.outdir)
    assert f"fill\tleft\t16\t0\t100\t{tmp_path / 'left.bin'}" in lines
    assert f"read\tleft\t0\t4096\t{job.outdir / 'left_back.bin'}" in lines
    assert "scalar\t4\tb0000000" in lines


def test_plan_of_a_job_on_a_bank_group_and_an_unsigned_scalar(tmp_path):
    v = view("syn_scan")
    body = "".join(f"[buffers.{n}]\nsize = 4096\n"
                   for n in ("cfg", "dst", "hist_lo", "hist_hi", "trace"))
    plan = jobmod.plan(jobmod.load(write_job(
        tmp_path, body + "[buffers.src]\nsize = 805306368\n"  # three banks' worth
        "[scalars]\nn_rows = 4096\nmask = 0x80000001\n")), v)
    src = next(b for b in plan.buffers if b.name == "src")
    assert (src.index, src.memory) == (1, "HBM[0:3]")
    assert next(b for b in plan.buffers if b.name == "trace").memory == "bank1"
    assert plan.scalars == [("n_rows", 6, (4096).to_bytes(4, "little"), 4096),
                            ("mask", 7, b"\x01\x00\x00\x80", 0x80000001)]
    assert "scalar\t7\t01000080" in plan.lines(Path("k.xclbin"), BDF, 1.0, tmp_path)


def test_plan_lists_every_problem(tmp_path):
    v = view("syn_scan")
    (tmp_path / "big.bin").write_bytes(b"\0" * 5000)
    job = jobmod.load(write_job(tmp_path, '[buffers.cfg]\nsize = 4096\nfile = "big.bin"\n'
                                '[buffers.dst]\nsize = 300000000\n'
                                '[buffers.src]\nsize = 1073741825\n'
                                '[buffers.hist_lo]\nsize = 64\n[buffers.hist_hi]\nsize = 64\n'
                                '[buffers.nope]\nsize = 1\n'
                                '[scalars]\nn_rows = 1.5\nmask = -1\n'))
    with pytest.raises(jobmod.JobError) as e:
        jobmod.plan(job, v)
    text = str(e.value)
    assert "fills reach byte 5000, past size 4096" in text
    assert "buffers.nope: not a buffer argument" in text
    assert "buffer argument 'trace' is not given" in text
    assert "scalars.n_rows" in text and "needs an integer" in text
    assert "scalars.mask" in text  # -1 is no unsigned int
    assert "memory HBM[4]: buffers need 300000000 bytes, the bank has 268435456" in text
    # the four banks of the group summed: 4 x 256 MiB, one byte short
    assert ("memory HBM[0:3]: buffers need 1073741825 bytes, the 4 banks have "
            "1073741824") in text


def test_job_structure_errors(tmp_path):
    with pytest.raises(jobmod.JobError) as e:
        jobmod.load(write_job(tmp_path, 'colour = 1\n[buffers.a]\nread = "/abs.bin"\n'
                              '[expect]\n"x.bin" = {equals = "r.bin"}\n'))
    text = str(e.value)
    assert "unknown key 'colour'" in text and "plain name" in text
    assert "no buffer reads into 'x.bin'" in text


# ── a run through a stand-in helper ──────────────────────────────────────────────────

LOOPBACK = """#!{py}
# stand-in for asp_xrun: buffers zeroed and filled per the plan; outputs = the reads
import json, sys
bufs, fills, reads, kern = {{}}, [], [], ""
for line in open(sys.argv[1]):
    f = line.rstrip("\\n").split("\\t")
    if f[0] == "buf": bufs[f[3]] = bytearray(int(f[2]))
    elif f[0] == "fill": fills.append(f)
    elif f[0] == "read": reads.append(f)
    elif f[0] == "kernel": kern = f[1]
for _, n, at, src, ln, path in fills:
    data = open(path, "rb").read()[int(src):int(src) + int(ln)]
    bufs[n][int(at):int(at) + len(data)] = data
for _, n, at, ln, path in reads:
    open(path, "wb").write(bufs[n][int(at):int(at) + int(ln)])
print("RESULT " + json.dumps({{"ok": True, "bdf": "{bdf}", "kernel": kern, "load_s": 1.5,
      "kernel_s": 0.25, "h2d_s": 0.01, "d2h_s": 0.02, "total_s": 2.0,
      "bytes_to_device": sum(map(len, bufs.values())), "bytes_from_device": 8192}}))
"""


@pytest.fixture
def loopback(tmp_path):
    exe = tmp_path / "fake_xrun"
    exe.write_text(LOOPBACK.format(py=sys.executable, bdf=BDF))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def op_job(tmp_path: Path, expect: str = "", record: str = "") -> jobmod.Job:
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "in.bin").write_bytes(bytes(range(256)) * 16)
    (data / "ref.bin").write_bytes(b"\xee" * 10 + bytes(range(256)) * 16)
    body = ('kernel = "op_krnl"\noutdir = "out/op"\n'
            '[buffers.in_mem]\nfile = "data/in.bin"\nread = "in_back.bin"\n'
            '[buffers.res_mem]\nsize = 8192\n'
            '[buffers.out_mem]\nsize = 4096\nread = {file = "out.bin", at = 0, length = 64}\n'
            + expect + record)
    return jobmod.load(write_job(tmp_path, body))


def test_run_writes_outputs_checks_and_one_fpga_record(tmp_path, loopback):
    job = op_job(tmp_path, '[expect]\n"in_back.bin" = {equals = "data/ref.bin", at = 10}\n')
    out = runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=loopback,
                     info={**view("opspa4"), "path": str(job.xclbin), "sha256": "ab" * 32},
                     card=card(tmp_path))
    assert out.ok and out.checks["in_back.bin"]["equal"]
    assert (job.outdir / "out.bin").read_bytes() == b"\0" * 64
    rows = rec_mod.load(job.outdir / "records.jsonl")
    (rec,) = rows
    # the loopback's output is what was filled into it: equal, but it shows nothing the
    # kernel did, so the record is behaviour
    assert (rec["tier"], rec["link"], rec["harness"], rec["ok"]) == (
        "fpga", "behaviour", "foreign", True)
    assert rec["metrics"]["outputs_changed"]["value"] == 0
    assert (rec["study"], rec["visibility"], rec["unit"]) == ("foreign", "private", "op_krnl")
    t = rec["tools"]
    assert t["foreign_run"] == "1" and t["backend"] == "card"
    assert t["xclbin_sha256"] == "ab" * 32 and t["interface_uuid"] == CARD_IF
    assert t["clk_mhz"] == "300" and t["device"] == BDF and t["job_sha256"] == job.sha256
    assert t["inputs_sha256"] == out.inputs_sha256 and t["xrt"] == "2.16.204"
    m = rec["metrics"]
    assert m["kernel_us"] == {"value": 250000.0, "unit": "us"}
    assert m["bit_exact"]["value"] is True and m["outputs_checked"]["value"] == 1
    assert rec["params"] == {"clk_mhz": 300.0}
    run_json = json.loads((job.outdir / "run.json").read_text())
    assert run_json["record"] == rec["id"] and run_json["compatibility"]["loadable"]
    assert run_json["inputs"]["in_mem@0"]


def test_a_differing_output_fails_the_record(tmp_path, loopback):
    job = op_job(tmp_path, '[expect]\n"in_back.bin" = {equals = "data/ref.bin"}\n')
    out = runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=loopback,
                     info=view("opspa4"), card=card(tmp_path))
    assert out.ran and not out.ok
    assert out.checks["in_back.bin"]["first_difference"] == 0
    (rec,) = rec_mod.load(job.outdir / "records.jsonl")
    assert rec["ok"] is False and rec["metrics"]["bit_exact"]["value"] is False


def test_record_into_a_named_records_file(tmp_path, loopback):
    target = tmp_path / "elsewhere" / "records.jsonl"
    job = op_job(tmp_path, record=f'[record]\nto = "{target}"\nstudy = "bringup"\n'
                                  'workload = "w1"\n')
    runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=loopback,
               info=view("opspa4"), card=card(tmp_path))
    (rec,) = rec_mod.load(target)
    assert rec["study"] == "bringup" and rec["workload"] == "w1"
    assert rec["link"] == "behaviour"  # nothing checked


def test_an_incompatible_card_is_refused_before_the_helper_runs(tmp_path, loopback):
    job = op_job(tmp_path)
    with pytest.raises(runner.RunError, match="refused before loading"):
        runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=loopback,
                   info=view("opspa4"), card=card(tmp_path, interface="11" * 16))
    assert not (job.outdir / "plan.tsv").exists()


def test_a_held_lock_is_waited_for_then_refused(tmp_path, loopback):
    import fcntl

    lock = tmp_path / "card.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(runner.RunError, match="still held"):
            runner.run(op_job(tmp_path), lock_path=str(lock), lock_timeout_s=0.6,
                       helper=loopback, info=view("opspa4"), card=card(tmp_path))
    finally:
        os.close(fd)


def test_outputs_never_go_into_the_framework_checkout(tmp_path, loopback):
    job = op_job(tmp_path)
    job.outdir = Path(runner.__file__).resolve().parents[2] / "out-test"
    with pytest.raises(runner.RunError, match="inside the agentsparse checkout"):
        runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=loopback,
                   info=view("opspa4"), card=card(tmp_path))
    assert not job.outdir.exists()


def test_info_takes_a_relative_path(tmp_path, monkeypatch):
    """xclbinutil runs in a temporary directory: a relative path must reach it absolute
    (``asp xclbin check op_krnl.xclbin`` from the build directory said "input file does
    not exist", package SQ4)."""
    from agentsparse.hwtools import launch

    (tmp_path / "k.xclbin").write_bytes(b"xclbin2\0")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(xb, "xclbinutil_path", lambda: "/bin/true")
    seen = []

    def tool(name, args, **kw):
        seen.append(list(map(str, args)))
        given = Path(args[args.index("--input") + 1])
        ok = (Path(kw["cwd"]) / given).is_file()  # resolved as xclbinutil resolves it
        if ok and any(str(a).startswith("--info=") for a in args):
            (Path(kw["cwd"]) / "info.txt").write_text(
                (DATA / "opspa4.info.txt").read_text())
        return launch.Run(tool=name, cmd=[], returncode=0 if ok else 1)

    monkeypatch.setattr(launch, "tool", tool)
    v = xb.info("k.xclbin")
    assert v["path"] == str(tmp_path / "k.xclbin") and Path(seen[0][1]).is_absolute()


def test_cli_registers_and_dry_run(tmp_path, monkeypatch, capsys):
    from agentsparse import cli

    job = op_job(tmp_path)
    monkeypatch.setattr(xb, "info", lambda path, **kw: view("opspa4"))
    assert cli.main(["xclbin", "run", str(job.path), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "[  0] in_mem" in text and "on HBM[0:7]" in text  # its eight banks (FX item 4)


@pytest.mark.skipif(not (shutil.which("g++") and xb.xrt_root()
                         and (xb.xrt_root() / "include" / "xrt" / "xrt_kernel.h").is_file()),
                    reason="needs g++ and the XRT headers")
def test_helper_compiles(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    exe = runner.build_helper()
    assert exe.is_file() and os.access(exe, os.X_OK)
    assert exe.parent.parent == tmp_path / "agentsparse" / "xrun"
    assert runner.build_helper() == exe  # built once


# ── one "what ran", foreign records in a study ───────────────────────────────────


def _own_build(tmp_path: Path, linked: str = "2026-11-23T18:16:21-05:00") -> Path:
    """One of our builds as ``asp deploy build`` leaves it (opspa4's xclbinutil view)."""
    build = tmp_path / "build" / "opspa4"
    build.mkdir(parents=True)
    x = build / "op_krnl.xclbin"
    x.write_bytes(b"stand-in xclbin")
    (build / "op_krnl.xclbin.info").write_text((DATA / "opspa4.info.txt").read_text())
    (build / "build.json").write_text(json.dumps({"build_dir": str(build), "clk_mhz": 300,
                                                  "units": ["op_spa"]}))
    (build / "link_finished.txt").write_text(linked + "\n")
    return x


def _job_at(where: Path, xclbin: Path, record: str = "") -> jobmod.Job:
    """``op_job``'s run of ``xclbin``, its job file in ``where``."""
    where.mkdir(parents=True, exist_ok=True)
    (where / "in.bin").write_bytes(bytes(range(256)) * 16)
    (where / "job.toml").write_text(
        f'xclbin = "{xclbin}"\nkernel = "op_krnl"\n'
        '[buffers.in_mem]\nfile = "in.bin"\nread = "in_back.bin"\n'
        '[buffers.res_mem]\nsize = 8192\n[buffers.out_mem]\nsize = 4096\n'
        '[expect]\n"in_back.bin" = {equals = "in.bin"}\n' + record)
    return jobmod.load(where / "job.toml")


def _run(tmp_path, job, loopback, xclbin):
    import hashlib

    info = {**view("opspa4"), "path": str(xclbin),
            "sha256": hashlib.sha256(xclbin.read_bytes()).hexdigest()}
    return runner.run(job, lock_path=str(tmp_path / "card.lock"), helper=loopback,
                      info=info, card=card(tmp_path))


def _git_study(root: Path, visibility: str = "open") -> Path:
    import subprocess

    root.mkdir(parents=True)
    (root / "study.toml").write_text(f'[study]\nname = "host"\nvisibility = "{visibility}"\n'
                                     'flavor = "rtl"\ntop = "host_top"\n')
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "hw" / "rtl" / "host_top.sv").write_text("module host_top; endmodule\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "start"]):
        subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t",
                        *args], check=True, capture_output=True)
    return root


def test_engine_and_foreign_records_name_what_ran_alike(tmp_path, loopback):
    """One identity helper for both makers of card-run records: the same keys with the
    same values for the same xclbin."""
    from agentsparse.bridge import engine_run

    x = _own_build(tmp_path)
    out = _run(tmp_path, _job_at(tmp_path / "jobs", x), loopback, x)
    foreign = out.record["tools"]
    engine = engine_run.identity("card", "op_spa", {"xclbin": str(x)})
    shared = ("backend", "bitstream", "xclbin_sha256", "xclbin_uuid", "xclbin_interface_uuids",
              "xclbin_platform", "clk_mhz", "requested_mhz", "bitstream_build",
              "bitstream_build_dir", "bitstream_linked", "identity_verified")
    # the record stores paths as results.md "Host paths" writes them; the identity helper
    # gives them as they are on this machine
    assert {k: foreign[k] for k in shared} == {
        k: rec_mod.neutral_text(engine[k]) for k in shared}
    assert foreign["xclbin_uuid"] == "63db0ca9eb87001ed0e7ff796ce63763"
    assert foreign["identity_verified"] == "true" and foreign["bitstream_build"] == "opspa4"
    assert foreign["interface_uuid"] == CARD_IF  # the card check the run made
    assert foreign["xclbin_info"] == "caller" and engine["xclbin_info"] == "info file"


def test_a_run_older_than_its_bitstream_is_unverified(tmp_path, loopback):
    x = _own_build(tmp_path, linked="2099-01-01T00:00:00+00:00")
    out = _run(tmp_path, _job_at(tmp_path / "jobs", x), loopback, x)
    t = out.record["tools"]
    assert t["identity_verified"] == "false" and "older than the bitstream" in \
        t["identity_unverified"]
    assert out.record["note"].startswith("IDENTITY UNVERIFIED")


def test_a_run_inside_a_study_records_into_it(tmp_path, loopback, monkeypatch):
    """``asp xclbin run`` of a job file inside a study writes that study's records, with its
    name and visibility; the unit is the kernel, never the study's top; the outputs go
    under the study's results/ (run outputs, not sources: no later record turns dirty)."""
    from agentsparse import results

    study = _git_study(tmp_path / "study")
    x = _own_build(tmp_path)
    job = _job_at(study / "jobs", x, '[record]\nworkload = "loopback"\n')
    assert job.study == study and job.outdir == study / "results" / "foreign" / "job"
    out = _run(tmp_path, job, loopback, x)
    (rec,) = results.load(study)
    assert rec["id"] == out.record["id"] and out.records_file == str(
        study / "results" / "records.jsonl")
    assert (rec["study"], rec["visibility"], rec["unit"], rec["harness"]) == (
        "host", "open", "op_krnl", "foreign")
    assert rec["artifacts"] == ["results/foreign/job/run.json"]
    # the job file's study wins; else the working directory's
    other = _job_at(tmp_path / "elsewhere", x)
    assert other.study is None and other.outdir == tmp_path / "elsewhere" / "out" / "job"
    monkeypatch.chdir(study)
    assert _job_at(tmp_path / "elsewhere2", x).study == study
    # `to` names the target: no study default
    assert _job_at(study / "j2", x, f'[record]\nto = "{tmp_path / "r.jsonl"}"\n').study is None


def test_a_record_that_contradicts_its_study_is_refused_before_the_card(tmp_path, loopback):
    study = _git_study(tmp_path / "study")
    x = _own_build(tmp_path)
    for bad, why in (('study = "other"', "is not the study it records into"),
                     ('visibility = "private"', "contradicts study 'host'")):
        job = _job_at(study / "jobs", x, f"[record]\n{bad}\n")
        with pytest.raises(jobmod.JobError, match=why):
            _run(tmp_path, job, loopback, x)
        assert not (job.outdir / "plan.tsv").exists()  # the card was not touched


def test_the_dossier_shows_foreign_records_in_their_own_table(tmp_path, loopback):
    """Before: a foreign run in a study sat in the study's function table as an `fpga`
    bit-exact check of its design, with no word of what ran, and the brief said nothing."""
    import subprocess

    from agentsparse import dossier, results
    from agentsparse.dossier import staleness

    study = _git_study(tmp_path / "study")
    x = _own_build(tmp_path)
    out = _run(tmp_path, _job_at(study / "jobs", x, '[record]\nworkload = "loopback"\n'),
               loopback, x)
    rid = out.record["id"]
    d = dossier.build(study, lint=False)
    audit, brief = dossier.markdown(d.audit), dossier.markdown(d.brief)
    sec = audit.split("## Card runs of other designs", 1)[1].split("\n## ", 1)[0]
    short = d.audit.short[rid]
    assert f"| `{short}` | ok | `op_krnl` | loopback | bitstream opspa4 (sha256 " in sec
    assert "UUID 63db0ca9), kernel clock 300 MHz, interface fb2b2c5a" in sec
    assert "| 1 of 1 equal | 250000 |" in sec
    func = audit.split("## 2. Function", 1)[1].split("\n## 3.", 1)[0]
    assert short not in func and "No evidence yet" in func
    assert "**Card runs of other designs:** 1 record(s) of `asp xclbin run`" in brief
    assert "(audit.md#foreign)" in brief
    # never stale: it consumed no study file
    (study / "hw" / "rtl" / "host_top.sv").write_text("module host_top; logic a; endmodule\n")
    subprocess.run(["git", "-C", str(study), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-qam", "the design moved on"], check=True, capture_output=True)
    check = staleness.Checker(study, results.load(study))
    assert not check.check(next(r for r in results.load(study) if r["id"] == rid)).stale
    check.close()


# ── what the card holds after the run ─────────────────────────────────────────────


def test_the_runner_compares_the_loaded_xclbin_with_the_record(tmp_path, loopback):
    """Read under the lock after the helper ran: the card's ``xclbinuuid`` must be the
    xclbin's UUID. Before, a record named the xclbin at the path whatever the card held."""
    import hashlib

    x = _own_build(tmp_path)
    out = _run(tmp_path, _job_at(tmp_path / "jobs", x), loopback, x)
    t = out.record["tools"]
    assert (t["card_xclbin_check"], t["card_xclbin_uuid"]) == (
        "match", "63db0ca9eb87001ed0e7ff796ce63763")
    assert t["identity_verified"] == "true"
    run_json = json.loads((out.job.outdir / "run.json").read_text())
    assert run_json["loaded_after_run"]["uuid"] == "63db0ca9eb87001ed0e7ff796ce63763"
    # the card holds another bitstream after the run (its sysfs file, read for real)
    before = card(tmp_path)
    (tmp_path / "sysfs" / BDF / "xclbinuuid").write_text(
        "0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9\n")
    info = {**view("opspa4"), "path": str(x),
            "sha256": hashlib.sha256(x.read_bytes()).hexdigest()}
    out = runner.run(_job_at(tmp_path / "jobs2", x), lock_path=str(tmp_path / "card.lock"),
                     helper=loopback, info=info, card=before, sysfs=tmp_path / "sysfs")
    t = out.record["tools"]
    assert t["card_xclbin_check"] == "MISMATCH" and t["identity_verified"] == "false"
    assert "held xclbin 0a1b2c3d4e5f60718293a4b5c6d7e8f9" in t["identity_unverified"]
    assert out.record["note"].startswith("IDENTITY UNVERIFIED (the card on 0000:41:00.1 held")


# ── grouped banks, one buffer on two arguments ────────────────────

MB256 = 0x10000000


def _grouped_view() -> dict:
    """A kernel as ``xclbinutil --info`` lists one linked with ``sp=K.tab:HBM[20:24]``
    (the argument has five memories), two ports on ``HBM[1]`` (``rd`` and ``wr``) and an
    argument on ``HBM[0]`` (written here, not a capture)."""
    def arg(i, name, mems):
        return {"name": name, "index": i, "offset": 0x10 + 12 * i, "port": f"m_axi_{name}",
                "kind": "buffer", "type": "void*", "size": 8, "memories": mems}

    args = [arg(0, "tab", [f"HBM[{b}]" for b in range(20, 25)]),
            arg(1, "rd", ["HBM[1]"]), arg(2, "wr", ["HBM[1]"]), arg(3, "io", ["HBM[0]"])]
    mems = [{"tag": f"HBM[{b}]", "index": b, "type": "MEM_DRAM", "base": b * MB256,
             "size": MB256, "used": b in (0, 1, 20, 21, 22, 23, 24)} for b in range(32)]
    return {"kernels": [{"name": "K", "signature": "", "ports": [],
                         "instances": [{"name": "K", "base_address": 0, "args": args}]}],
            "memories": mems}


def test_a_buffer_on_a_group_of_banks_is_checked_against_the_group(tmp_path):
    v = _grouped_view()
    body = ("[buffers.tab]\nsize = 1000000000\n[buffers.rd]\nsize = 4096\n"
            "[buffers.wr]\nsize = 4096\n[buffers.io]\nsize = 4096\n")
    plan = jobmod.plan(jobmod.load(write_job(tmp_path, body)), v)  # 1.0 GB in 1.25 GB
    tab = next(b for b in plan.buffers if b.name == "tab")
    assert tab.memory == "HBM[20:24]"
    job = jobmod.load(write_job(tmp_path, body.replace("1000000000", str(5 * MB256 + 1))))
    with pytest.raises(jobmod.JobError) as e:
        jobmod.plan(job, v)
    assert (f"memory HBM[20:24]: buffers need {5 * MB256 + 1} bytes, the 5 banks have "
            f"{5 * MB256}") in str(e.value)


def test_buffers_on_groups_that_share_a_bank_are_checked_together():
    use = {frozenset({"HBM[1]", "HBM[2]"}): 3 * MB256, frozenset({"HBM[2]"}): MB256 // 2}
    sizes = {f"HBM[{i}]": MB256 for i in range(4)}
    (msg,) = jobmod.capacity_problems(use, sizes)
    assert msg.startswith("memory HBM[1:2]: buffers need") and "HBM[1:2], HBM[2]" in msg
    assert jobmod.capacity_problems({frozenset({"HBM[1]", "HBM[2]"}): MB256}, sizes) == []
    assert jobmod.capacity_problems({frozenset({"?"}): 1 << 40}, sizes) == []  # unknown size


def test_two_arguments_name_one_buffer(tmp_path):
    v = _grouped_view()
    body = ("[buffers.tab]\nsize = 4096\n[buffers.rd]\nsize = 8192\nread = \"rd.bin\"\n"
            "[buffers.wr]\nsame_as = \"rd\"\n[buffers.io]\nsize = 4096\n")
    plan = jobmod.plan(jobmod.load(write_job(tmp_path, body)), v)
    rd = next(b for b in plan.buffers if b.name == "rd")
    assert [b.name for b in plan.buffers] == ["tab", "rd", "io"]  # allocated once
    assert rd.aliases == [("wr", 2)]
    lines = plan.lines(Path("k.xclbin"), BDF, 1.0, tmp_path)
    assert "buf\t1\t8192\trd" in lines and "arg\t2\trd" in lines
    assert not any(ln.startswith("buf\t2\t") for ln in lines)


def test_a_shared_buffer_must_be_reachable_and_named_once(tmp_path):
    v = _grouped_view()
    base = "[buffers.tab]\nsize = 4096\n[buffers.rd]\nsize = 4096\n"
    job = jobmod.load(write_job(tmp_path, base + '[buffers.wr]\nsize = 4096\n'
                                '[buffers.io]\nsame_as = "rd"\n'))
    with pytest.raises(jobmod.JobError) as e:  # io reaches HBM[0] only; rd sits in HBM[1]
        jobmod.plan(job, v)
    assert "buffers.io.same_as = 'rd': the buffer is allocated in HBM[1], which io cannot " \
           "reach (it is connected to HBM[0])" in str(e.value)
    with pytest.raises(jobmod.JobError) as e:
        jobmod.load(write_job(tmp_path, base + '[buffers.wr]\nsame_as = "rd"\nsize = 9\n'
                              '[buffers.io]\nsame_as = "wr"\n[buffers.x]\nsame_as = "y"\n'))
    text = str(e.value)
    assert "buffers.wr: same_as names another argument's buffer" in text
    assert "buffers.io.same_as: wr is itself same_as rd" in text
    assert "buffers.x.same_as: no [buffers.y] in the job" in text


def test_a_shared_buffer_on_a_bank_group_needs_every_bank_of_the_group(tmp_path):
    """``same_as`` from an argument on ``HBM[1]`` to a buffer allocated over ``HBM[1:2]``:
    the alias shares one bank of the group but cannot reach the other, so the plan refuses
    it (reachability is the whole group, not an overlap)."""
    v = _grouped_view()
    args = v["kernels"][0]["instances"][0]["args"]
    rd = next(a for a in args if a["name"] == "rd")
    rd["memories"] = ["HBM[1]", "HBM[2]"]
    for m in v["memories"]:
        if m["tag"] == "HBM[2]":
            m["used"] = True
    body = ("[buffers.tab]\nsize = 4096\n[buffers.rd]\nsize = 4096\n"
            '[buffers.wr]\nsame_as = "rd"\n[buffers.io]\nsize = 4096\n')
    with pytest.raises(jobmod.JobError) as e:  # wr is connected to HBM[1] only
        jobmod.plan(jobmod.load(write_job(tmp_path, body)), v)
    assert ("buffers.wr.same_as = 'rd': the buffer is allocated in HBM[1:2], which wr "
            "cannot reach (it is connected to HBM[1])") in str(e.value)
    rd["memories"] = ["HBM[1]"]  # the same job with rd on HBM[1] alone is accepted
    plan = jobmod.plan(jobmod.load(write_job(tmp_path, body)), v)
    assert next(b for b in plan.buffers if b.name == "rd").aliases == [("wr", 2)]
