"""What ran on the card: the one identity every card-run record carries
(``agentsparse.results.card_identity``; contract bridge.md, "What ran on the card").

Before: the engine-run importer and the foreign runner each wrote their own
``tools``: the engine's had no xclbin UUID, no interface UUID and no verified flag, the
foreign runner's no build directory facts, and neither compared a run's time with the
bitstream's ``link_finished.txt``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from agentsparse.dossier.brief import card_ran_text, engine_identity_text
from agentsparse.results import card_identity as ci

DATA = Path(__file__).parent / "data" / "xclbin"
UUID = "63db0ca9eb87001ed0e7ff796ce63763"
IINTF = "fb2b2c5a19ed63593fea95f51fbc8eb9"


def own_build(root: Path, linked: str = "2026-11-23T18:16:21-05:00") -> Path:
    """A stand-in for one of our builds: the xclbin, the ``.xclbin.info`` v++ writes
    beside it (a capture of opspa4's), ``build.json`` and ``link_finished.txt``."""
    root.mkdir(parents=True)
    x = root / "op_krnl.xclbin"
    x.write_bytes(b"stand-in xclbin")
    (root / "op_krnl.xclbin.info").write_text((DATA / "opspa4.info.txt").read_text())
    (root / "build.json").write_text(json.dumps({"build_dir": str(root), "clk_mhz": 300,
                                                 "units": ["op_spa"]}))
    if linked:
        (root / "link_finished.txt").write_text(linked + "\n")
    return x


def test_card_identity_reads_the_xclbin_its_info_and_its_build(tmp_path):
    x = own_build(tmp_path / "opspa4")
    t = ci.card_identity(x)
    assert set(t) <= set(ci.KEYS) | {"identity_error"}
    assert t["backend"] == "card" and t["bitstream"] == str(x)
    assert t["xclbin_sha256"] == hashlib.sha256(x.read_bytes()).hexdigest()
    assert (t["xclbin_uuid"], t["xclbin_interface_uuids"]) == (UUID, IINTF)
    assert t["xclbin_platform"] == "xilinx_u280_gen3x16_xdma_1_202211_1"
    assert (t["clk_mhz"], t["requested_mhz"], t["xclbin_info"]) == ("300", "300", "info file")
    assert (t["bitstream_build"], t["bitstream_build_dir"]) == ("opspa4", str(x.parent))
    assert t["bitstream_linked"] == "2026-11-23T18:16:21-05:00"
    assert t["identity_verified"] == "true" and "identity_unverified" not in t
    assert all(isinstance(v, str) for v in t.values())


def test_a_caller_view_and_card_check_win(tmp_path):
    x = own_build(tmp_path / "b")
    t = ci.card_identity(x, info={"xclbin_uuid": "aa" * 16, "interface_uuids": ["bb" * 16],
                                  "kernel_clock": {"requested_mhz": 300.0,
                                                   "achieved_mhz": 268.3}},
                         compat={"interface_uuid": "bb" * 16, "card_shell": "shell_1",
                                 "device": "0000:41:00.1", "xrt": "2.16.204"},
                         sha256="cd" * 32)
    assert (t["xclbin_uuid"], t["xclbin_info"], t["xclbin_sha256"]) == (
        "aa" * 16, "caller", "cd" * 32)
    assert (t["clk_mhz"], t["requested_mhz"]) == ("268.3", "300")
    assert (t["interface_uuid"], t["card_shell"], t["device"], t["xrt"]) == (
        "bb" * 16, "shell_1", "0000:41:00.1", "2.16.204")
    text = card_ran_text(t)
    assert "bitstream b (sha256 cdcdcdcdcdcd, UUID aaaaaaaa)" in text
    assert "kernel clock 268.3 MHz (300 requested)" in text
    assert "interface bbbbbbbb of shell shell_1" in text


def test_a_missing_bitstream_or_a_late_link_is_unverified(tmp_path, monkeypatch):
    from agentsparse.hwtools import xclbin as xb

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)  # no tool: nothing to read
    t = ci.card_identity(tmp_path / "gone.xclbin")
    assert t["identity_verified"] == "false" and "not readable" in t["identity_unverified"]
    assert "xclbin_sha256" not in t and "xclbin_info" not in t
    t = ci.card_identity(None)
    assert t["identity_verified"] == "false" and t["identity_unverified"] == "no bitstream named"
    x = own_build(tmp_path / "late")
    t = ci.card_identity(x, started="2026-11-23T18:00:00-05:00")
    assert t["identity_verified"] == "false"
    assert "older than the bitstream (link finished 2026-11-23T18:16:21-05:00)" in \
        t["identity_unverified"]
    assert ci.card_identity(x, started="2026-11-23T18:16:21-05:00")["identity_verified"] == \
        "true"
    # times in other zones and the injector's +HHMM form compare as instants
    assert ci.older_than_bitstream("2026-11-23T18:16:21-05:00", "2026-11-23T23:10:00+00:00")
    assert not ci.older_than_bitstream("2026-11-23T18:16:21-05:00", "2026-11-23T23:20:00Z")
    assert not ci.older_than_bitstream("2026-11-23T18:16:21-05:00", "2026-11-23T18:20:00-0500")
    assert ci.older_than_bitstream("garbage", "2026-11-23T18:20:00-0500") == ""
    assert ci.older_than_bitstream(None, "2026-11-23T18:20:00-0500") == ""


def test_run_started_from_the_documents_meta():
    started = ci.run_started({"_run_meta": {"timestamp": "2026-11-22T11:42:29-0500",
                                            "elapsed_s": 495.7}})
    assert started.isoformat(timespec="seconds") == "2026-11-22T11:34:13-05:00"
    assert ci.run_started({"_run_meta": {"timestamp": "2026-11-22T11:42:29-0500"}}) \
        .isoformat() == "2026-11-22T11:42:29-05:00"
    assert ci.run_started({}) is None and ci.run_started({"_run_meta": {}}) is None


@pytest.mark.parametrize("tools", [
    # an engine record imported before 2026-11-24: no UUIDs, no verified flag
    {"engine_run": "1", "backend": "card", "bitstream": "/b/opspa2/op_krnl.xclbin",
     "xclbin_sha256": "ab" * 32, "bitstream_build": "opspa2", "clk_mhz": "143",
     "requested_mhz": "300", "identity_read": "import", "unit_study_commit": "c2af683"},
    # a foreign record written by the first asp xclbin run
    {"foreign_run": "1", "backend": "card", "bitstream": "/x/decode.xclbin",
     "xclbin_sha256": "cd" * 32, "xclbin_uuid": "12" * 16, "clk_mhz": "268.3",
     "requested_mhz": "300", "interface_uuid": IINTF, "card_shell": "base_1"},
])
def test_old_records_still_read(tools):
    assert ci.verified(tools)
    text = card_ran_text(tools)
    assert "sha256" in text and "UNVERIFIED" not in text
    if "engine_run" in tools:
        assert engine_identity_text({"tools": tools}).startswith(
            "ran on bitstream opspa2 (sha256 abababababab), kernel clock 143 MHz (300 "
            "requested), unit study c2af683, identity read at import")
    assert not ci.verified({**tools, "identity_unverified": "no sha256 of the bitstream"})
    assert not ci.verified({**tools, "identity_verified": "false"})


def test_build_json_facts_fill_what_the_xclbin_does_not_say(tmp_path, monkeypatch):
    """A build since 2026-11-24 records its id and both clocks in build.json."""
    from agentsparse.hwtools import xclbin as xb

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    x = own_build(tmp_path / "b")
    (x.parent / "op_krnl.xclbin.info").unlink()
    (x.parent / "build.json").write_text(json.dumps({
        "build_dir": str(x.parent), "build_id": "op_krnl-1234", "clk_mhz": 300,
        "requested_mhz": 300, "achieved_mhz": 143.0}))
    t = ci.card_identity(x)
    assert (t["bitstream_build_id"], t["clk_mhz"], t["requested_mhz"]) == (
        "op_krnl-1234", "143", "300")
    assert "xclbin_info" not in t and t["identity_verified"] == "true"


# ── the bitstream the card has loaded, at run time ─────────────────────────────────


FLEX = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"


def fake_sysfs(root: Path, loaded: dict[str, str]) -> Path:
    """A stand-in ``/sys/bus/pci/devices``: ``xclbinuuid`` per BDF (dashed, as the driver
    writes it), and a management function without one."""
    (root / "0000:41:00.0").mkdir(parents=True)
    for bdf, uuid in loaded.items():
        (root / bdf).mkdir(parents=True, exist_ok=True)
        dashed = f"{uuid[:8]}-{uuid[8:12]}-{uuid[12:16]}-{uuid[16:20]}-{uuid[20:]}"
        (root / bdf / "xclbinuuid").write_text(dashed + "\n")
    return root


def test_loaded_on_card_by_index_and_bdf(tmp_path):
    sysfs = fake_sysfs(tmp_path / "sys", {"0000:41:00.1": UUID, "0000:c1:00.1": FLEX})
    assert ci.loaded_on_card(0, sysfs=sysfs) == {"device": "0000:41:00.1", "uuid": UUID}
    assert ci.loaded_on_card(1, sysfs=sysfs)["uuid"] == FLEX
    assert ci.loaded_on_card("0000:c1:00.1", sysfs=sysfs)["uuid"] == FLEX
    assert "no card device 2" in ci.loaded_on_card(2, sysfs=sysfs)["error"]
    assert "not readable" in ci.loaded_on_card("0000:41:00.0", sysfs=sysfs)["error"]


def test_a_card_holding_another_xclbin_makes_the_identity_unverified(tmp_path):
    """Before: neither card-run path asked the card what it had loaded; a record named the
    bitstream at the path, whatever the card ran."""
    x = own_build(tmp_path / "opspa4")
    same = ci.card_identity(x, loaded={"device": "0000:41:00.1", "uuid": UUID})
    assert same["card_xclbin_check"] == "match" and same["card_xclbin_uuid"] == UUID
    assert same["identity_verified"] == "true"
    other = ci.card_identity(x, loaded={"device": "0000:41:00.1", "uuid": FLEX})
    assert other["card_xclbin_check"] == "MISMATCH" and other["identity_verified"] == "false"
    assert other["identity_unverified"] == (
        f"the card on 0000:41:00.1 held xclbin {FLEX} when the run was recorded, not this "
        f"bitstream's {UUID}")
    assert set(other) <= set(ci.KEYS) | {"identity_error"}
    # a check asked for that could not be made is said and fails closed (before, it
    # left the verdict "true")
    blind = ci.card_identity(x, loaded={"error": "no card device 0"})
    assert blind["card_xclbin_check"] == "not made: no card device 0"
    assert blind["identity_verified"] == "false" and "card_xclbin_uuid" not in blind
    assert "asked for" in blind["identity_unverified"]
    # an import reads no card
    assert "card_xclbin_check" not in ci.card_identity(x)


def test_engine_identity_checks_the_card_only_at_run(tmp_path, monkeypatch):
    """``engine_run.identity`` compares the loaded xclbin when this process holds an open
    card session on the bitstream (the engine's call, right after the session opens),
    never at import."""
    from agentsparse.bridge import engine_run
    from agentsparse.hwtools import xclbin as xb
    from agentsparse.runtime import card as rcard

    x = own_build(tmp_path / "opspa4")
    monkeypatch.setattr(xb, "SYSFS_PCI", fake_sysfs(tmp_path / "sys", {"0000:41:00.1": FLEX}))
    opts = {"xclbin": str(x)}
    assert "card_xclbin_check" not in engine_run.identity("card", "op_spa", opts)
    monkeypatch.setattr(rcard._Card, "_open", {(str(x.resolve()), 0): object()})
    t = engine_run.identity("card", "op_spa", opts)
    assert t["card_xclbin_check"] == "MISMATCH" and t["identity_verified"] == "false"
    assert FLEX in t["identity_unverified"]
    assert "card_xclbin_check" not in engine_run.identity("card", "op_spa", opts,
                                                          at_run=False)
    # the record made from it at import keeps the reason
    doc = {"injector": {"spec": {"config": {"engine": {"backend": "card", "options": opts}}},
                        "summary": {}}}
    monkeypatch.setattr(engine_run, "run_identity", lambda d: t)
    monkeypatch.setattr(engine_run, "counters", lambda d: {"frames": 4, "mismatches": 0})
    (rec, *_) = engine_run.blocks(doc, {"tools": {}, "params": {}})
    assert rec["tools"]["identity_verified"] == "false"
    assert FLEX in rec["tools"]["identity_unverified"]


def test_what_ran_says_the_run_time_check():
    base = {"bitstream_build": "opspa4", "xclbin_sha256": "ab" * 32, "xclbin_uuid": UUID}
    assert "the card held it at run time" in card_ran_text({**base,
                                                           "card_xclbin_check": "match"})
    assert "loaded bitstream not made: x" in card_ran_text({**base,
                                                           "card_xclbin_check": "not made: x"})
    assert "held it" not in card_ran_text(base)
