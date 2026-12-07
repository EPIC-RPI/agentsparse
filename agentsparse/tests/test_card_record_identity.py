"""A card run that does not name its bitstream is not verified, and what refuses one
(``results.card_identity``: ``record_verified``, ``without_identity``, ``cutoff_problems``,
``simulator_refusal``; the decision of 2026-11-24 on card identity: fix the producers, a
dated cutoff, a health line for older records).

Before: ``verified()`` read a record with no identity keys as verified, so the 1,775
memory-path, stream and operator card records committed in the package (and every study
record of those runners) counted as clean card evidence in the dossier."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from agentsparse import dossier, results
from agentsparse.dossier.evidence import identity_unverified
from agentsparse.results import card_identity as ci

FIXTURE = Path(__file__).parent / "fixtures" / "dossier" / "study"
PACKAGE = Path(__file__).resolve().parents[1] / "agentsparse"

# a memory-path card record as `asp deploy run` wrote it before 2026-11-25
BARE = {"tier": "fpga", "link": "behaviour", "ok": True, "ts": "2026-11-20T10:00:00-0500",
        "tools": {"xrt": "2.16", "bitstream": "mp_krnl.xclbin", "clk_mhz": "300"}}


def test_an_old_card_run_without_a_digest_stays_evidence_a_new_one_does_not(monkeypatch):
    """The rule of 2026-11-24: older records are flagged, not dropped; from the
    dated cutoff on, a card run that names no bitstream is not verified."""
    assert not identity_unverified(BARE)  # before the cutoff (2999): evidence
    assert ci.without_identity([BARE]) == [BARE]  # and counted
    monkeypatch.setattr(ci, "CUTOFF", "2026-11-21")
    assert not identity_unverified(BARE)  # written on 11-20: still before it
    late = {**BARE, "ts": "2026-11-21T00:00:01-0500"}  # the cutoff day itself counts
    assert identity_unverified(late) and ci.without_identity([late]) == []
    assert "since the identity cutoff 2026-11-21" in ci.unverified_reason(late)
    named = {**late, "tools": {**late["tools"], "xclbin_sha256": "ab" * 32}}
    assert not identity_unverified(named)
    # other tiers ran on no card: no identity asked of them
    for tier in ("sim_rtl", "route_fpga", "model"):
        assert not identity_unverified({**late, "tier": tier})
    # a cost record at the card tier is Vivado on the routed checkpoint, not a card run
    assert not identity_unverified({**late, "link": "cost"})
    # a simulator's numbers at the card tier are never a card run, before the cutoff too
    sim = {**named, "ts": BARE["ts"], "tools": {**named["tools"], "backend": "fastsim"}}
    assert identity_unverified(sim) and "simulator" in ci.unverified_reason(sim)


def test_the_record_day_is_the_records_own(monkeypatch):
    """``record_day`` reads ``ts`` (not today): a record is judged by when it was written."""
    assert ci.record_day(BARE) == "2026-11-20"
    assert ci.record_day({"ts": "2031-02-03T04:05:06+0000"}) == "2031-02-03"
    monkeypatch.setattr(ci, "CUTOFF", "2030-01-01")
    assert not identity_unverified(BARE)
    assert identity_unverified({**BARE, "ts": "2031-02-03T04:05:06+0000"})
    assert ci.cutoff_problems(BARE, cutoff="2030-01-01") == []
    assert ci.cutoff_problems({**BARE, "ts": "2031-02-03T04:05:06+0000"},
                              cutoff="2030-01-01")


def test_verdict_without_a_digest_says_so():
    """The rule in ``verdict`` (a mutant that drops the digest check once survived the
    merge tier)."""
    t = ci.verdict({"backend": "card", "bitstream": "/b/x.xclbin"})
    assert t["identity_verified"] == "false"
    assert t["identity_unverified"] == "no sha256 of the bitstream"
    assert not ci.verified(t)


def test_the_package_card_records_count_as_carrying_no_identity():
    """The card records committed in the package (example and slices studies) stay as they
    are and stay evidence; every one of them lacks a bitstream digest, and the health
    count finds them."""
    rows = []
    for name in ("memory_path/example", "memory_path/slices", "stream/example",
                 "operator/example"):
        rows += results.load(PACKAGE / "harness" / name / "results" / "records.jsonl")
    card = [r for r in rows if r["tier"] == "fpga" and r["link"] != "cost"]
    bare = ci.without_identity(rows)
    assert len(card) == 1775 and len(bare) == len(card)
    assert not any(identity_unverified(r) for r in bare)


def test_a_retraction_of_a_card_run_is_not_a_card_run(tmp_path, monkeypatch):
    """Bookkeeping records copy the tier of what they retract or migrate: never card runs,
    so retracting an old card run still works once the cutoff is on."""
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    old = results.record(root, link="behaviour", tier="fpga", metrics={"time_us": 1.0},
                         tools={"xrt": "2.16"})
    results.append(root, old)
    for tag in ("retracts:", "migrates:"):
        assert not ci.is_card_run({**old, "artifacts": [tag + old["id"]]})
    monkeypatch.setattr(ci, "CUTOFF", old["ts"][:10])
    with pytest.raises(results.RecordError):  # a new bare card run is refused now
        results.append(root, results.record(root, link="behaviour", tier="fpga",
                                            metrics={"time_us": 1.0}, tools={"xrt": "2.16"}))
    results.retract(root, [old["id"]], "a test of the cutoff")
    assert any(str(a).startswith("retracts:") for r in results.load(root)
               for a in r.get("artifacts") or [])


def test_the_dossier_flags_old_card_records_without_identity(tmp_path, monkeypatch):
    """The fixture's four card runs carry no identity (written 2026-11-01): they stay in
    the tables and one health line in the audit and in the brief counts them. Dated after
    a cutoff, the same records are in no table."""
    from agentsparse.dossier.report import Builder

    bare = [r["id"] for r in results.load(FIXTURE) if r["tier"] == "fpga"]
    assert len(bare) == 4
    d = dossier.build(FIXTURE, lint=False)
    audit, brief = dossier.markdown(d.audit), dossier.markdown(d.brief)
    line = "4 card records carry no bitstream identity (made before the identity cutoff)"
    assert line in audit and line in brief
    assert "left out" not in brief.split(line)[1][:20]
    assert set(bare) <= {r["id"] for r in Builder(FIXTURE, lint=False).ok}
    root = tmp_path / "study"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(ci, "CUTOFF", "2026-10-01")
    b = Builder(root, lint=False)
    assert not set(bare) & {r["id"] for r in b.ok}
    assert {r["id"] for r in b.unverified} == set(bare)
    audit = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "carry no bitstream identity" not in audit
    assert "no bitstream sha256 on a card run written since the identity cutoff" in audit


def test_the_cutoff_is_off_until_set(tmp_path):
    """Part 2 of that rule: from ``CUTOFF`` on, the writer refuses a card run
    with no digest or with a simulator backend. Off (far in the future) until the card
    validation; switched on by the date alone."""
    assert ci.CUTOFF >= "2999-01-01"
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')

    def card(**tools):
        return results.record(root, link="behaviour", tier="fpga", metrics={"time_us": 1.0},
                              tools=tools)

    results.append(root, card(xrt="2.16"))  # off: accepted, as before
    today = card(xrt="2.16")["ts"][:10]
    assert ci.cutoff_problems(card(xrt="2.16"), cutoff=today)
    assert ci.cutoff_problems(card(xclbin_sha256="ab" * 32, backend="sim"), cutoff=today)
    assert not ci.cutoff_problems(card(xclbin_sha256="ab" * 32, backend="card"), cutoff=today)
    assert not ci.cutoff_problems(card(xrt="2.16"), cutoff="2999-01-01")
    cost = results.record(root, link="cost", tier="fpga", metrics={"lut": 1})
    assert not ci.cutoff_problems(cost, cutoff=today)  # Vivado on the checkpoint
    # switched on: the writer itself refuses
    ci_mod = pytest.MonkeyPatch()
    ci_mod.setattr(ci, "CUTOFF", today)
    try:
        with pytest.raises(results.RecordError, match="without the bitstream's sha256"):
            results.append(root, card(xrt="2.16"))
        with pytest.raises(results.RecordError, match="simulator backend 'fastsim'"):
            results.append(root, card(xclbin_sha256="ab" * 32, backend="fastsim"))
        results.append(root, card(xclbin_sha256="ab" * 32, backend="card"))
    finally:
        ci_mod.undo()
    assert len(results.load(root)) == 2


def test_a_simulator_backend_is_refused_at_the_card_tier():
    assert ci.simulator_refusal("fpga", {"backend": "fastsim"})
    assert ci.simulator_refusal("fpga", {"engine_backend": "sim"})
    assert not ci.simulator_refusal("sim_rtl", {"backend": "fastsim"})
    assert not ci.simulator_refusal("fpga", {"backend": "card"})
    assert ci.emulation_refusal({"XCL_EMULATION_MODE": "hw_emu"})
    assert not ci.emulation_refusal({})


def test_the_uuid_comes_from_the_binary_when_nothing_else_says(tmp_path, monkeypatch):
    """With no ``.xclbin.info`` and no ``xclbinutil``, the header still names the
    bitstream, so the card check compares UUIDs instead of being 'not made'."""
    from agentsparse.hwtools import xclbin as xb

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    uuid = "1234" * 8
    x = tmp_path / "k.xclbin"
    x.write_bytes(b"xclbin2\0" + bytes(408) + bytes.fromhex(uuid) + b"rest")
    t = ci.card_identity(x, loaded={"uuid": uuid, "device": "0000:01:00.1"})
    assert t["xclbin_uuid"] == uuid and t["card_xclbin_check"] == "match"
    assert t["xclbin_sha256"] == hashlib.sha256(x.read_bytes()).hexdigest()
    assert t["identity_verified"] == "true"
    t = ci.card_identity(x, loaded={"uuid": "99" * 16})
    assert t["card_xclbin_check"] == "MISMATCH" and t["identity_verified"] == "false"
