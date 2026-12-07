"""A model run with the engine in the loop becomes records at the backend's tier
(``agentsparse.bridge.engine_run`` through ``asp results import``).

Before: importing the ``tmi eval`` document of a card run gave one record, ``accuracy`` /
``eval``, with the policy's byte metrics only; the engine's frames, mismatches, cycles,
bytes and kernel time, the dense mode on the same frames and the bitstream that ran stayed
in the document's summary (found by a paged-attention study)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse.bridge import engine_run
from agentsparse.bridge.evidence import import_documents

INFO = """System Clocks
------
   Name:           ulp_ucs_aclk_kernel_00
   Type:           SCALABLE
   Default Freq:   300 MHz
   Requested Freq: 300 MHz
   Achieved Freq:  143 MHz

"""


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ASP_OP_XCLBIN", raising=False)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t",
                    *args], check=True, capture_output=True)


def _study(root: Path, baseline_variant: str | None = None) -> Path:
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    extra = f'variant = "{baseline_variant}"\n' if baseline_variant else ""
    (root / "study.toml").write_text(
        '[study]\nname = "eng"\nflavor = "rtl"\ntop = "op_spa"\n'
        '[harness]\nname = "operator"\nbaseline = "op_passthrough"\nunit = "op_spa"\n'
        f'[baseline]\nparams = {{ DENSE = 1 }}\n{extra}')
    (root / "model" / "config.py").write_text('PARAMS = {"D": 128, "DENSE": 0}\n')
    (root / "model" / "op_spa.py").write_text("# descriptor\n")
    (root / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; endmodule\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    _git(root, "tag", "linked-x")
    return root


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _bitstream(build: Path, built_from: Path) -> Path:
    build.mkdir(parents=True)
    xclbin = build / "op_krnl.xclbin"
    xclbin.write_bytes(b"not really a bitstream")
    (build / "op_krnl.xclbin.info").write_text(INFO)
    (build / "link_finished.txt").write_text("2026-11-23T18:16:21-05:00\n")
    desc, rtl = built_from / "model" / "op_spa.py", built_from / "hw" / "rtl" / "spa_top.sv"
    (build / "build.json").write_text(json.dumps({
        "build_dir": str(build), "clk_mhz": 300, "units": ["op_spa"],
        "study_units": {"op_spa": {"study": str(built_from), "descriptor": str(desc),
                                   "descriptor_sha256": _sha(desc),
                                   "sources_sha256": {str(rtl): _sha(rtl),
                                                      "/elsewhere/lib/asp_fifo.sv": "00"}}}}))
    return xclbin


SUMMARY = {"max_engine_calls": 40, "max_engine_frames": 2000, "max_engine_mismatches": 0,
           "max_engine_golden_checked": 0, "max_engine_bytes_read": 368000000,
           "max_engine_requests": 770000, "max_engine_cycles": 24000000,
           "max_engine_image_bytes": 9000000, "max_engine_rt_kernel_s": 0.17,
           "max_engine_dense_calls": 2, "max_engine_dense_frames": 100,
           "max_engine_dense_cycles": 9800000, "max_engine_dense_bytes_read": 190000000,
           "max_engine_dense_requests": 400000, "max_engine_dense_paired_cycles": 1200000,
           "max_engine_dense_paired_bytes_read": 18400000, "max_engine_dense_checked": 4,
           "max_engine_dense_mismatches": 0, "max_engine_dense_kernel_s": 0.05,
           "mean_ratio_vs_shared_dense": 0.1}


def _doc(path: Path, engine: dict | None, *, identity: dict | None = None,
         summary: dict | None = None, new: bool = False) -> Path:
    """A result document; ``new``: its record block as the injector writes it since
    2026-11-24 (the engine table in ``tools``, not in ``params`` or the variant)."""
    config = {"block": 16, "tiers": "4:65536", **({"engine": engine} if engine else {})}
    tools = {"torch_model_injector": "0.2.0"}
    if new and engine:
        tools |= {"engine": json.dumps(engine, sort_keys=True),
                  "engine_backend": engine.get("backend", "fastsim")}
    per_target = {f"model.layers.{i}.self_attn": {"stats": {
        "engine_frames": 2000, **({"engine_identity": identity} if identity else {})}}
        for i in range(2)}
    doc = {
        "schema_version": 1, "label": path.stem,
        "results": {"lbtf": {"ll,none": -3.5}},
        "injector": {"spec": {"policy": "scaled_page_attention", "config": config},
                     "summary": summary if summary is not None else
                     (SUMMARY if engine else {"mean_ratio_vs_shared_dense": 0.1}),
                     "per_target": per_target if engine else {}},
        "_run_meta": {"torch_model_injector_commit": "abc1234",
                      "torch_model_injector_dirty": False},
        "record": {"link": "accuracy", "tier": "eval", "estimated": False, "ok": True,
                   "role": "candidate", "variant": "spa-block16-tiers4_65536",
                   "params": ({k: v for k, v in config.items() if k != "engine"} if new
                              else config),
                   "workload": "m:lbtf:limit=4.0:max_length=8192",
                   "metrics": {"lbtf_ll": {"value": -3.5, "unit": "1"},
                               "bytes_per_token_kv_head": {"value": 184000.0,
                                                           "unit": "bytes"}},
                   "tools": tools, "artifacts": [],
                   "note": "floating-point policy evaluation"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


def _imported(done: list[dict]) -> list[dict]:
    return [d["record"] for d in done if d["status"] == "imported"]


def test_a_card_run_written_before_the_identity_imports_at_the_fpga_tier(tmp_path):
    study = _study(tmp_path / "study")
    unit = _study(tmp_path / "unit_clone")
    xclbin = _bitstream(tmp_path / "build", unit)
    eng = {"backend": "card", "check": "policy", "dense_layers": [16],
           "options": {"xclbin": str(xclbin)}, "unit": f"{unit}::op_spa"}
    doc = _doc(tmp_path / "out" / "card.json", eng)
    recs = _imported(import_documents(study, [doc]))
    assert [(r["link"], r["tier"], r["role"]) for r in recs] == [
        ("accuracy", "eval", "candidate"), ("function", "fpga", "candidate"),
        ("behaviour", "fpga", "candidate"), ("behaviour", "fpga", "baseline")]
    acc, run, cand, base = recs
    assert acc["params"]["engine"] == eng  # the accuracy record as before
    m = run["metrics"]
    assert (m["vectors"]["value"], m["mismatches"]["value"], m["bit_exact"]["value"]) == (
        2000, 0, True)
    # per frame, on the scale of the study's per-frame records
    assert m["cycles"]["value"] == 12000 == m["cycles_per_frame"]["value"]
    assert m["cycles_total"]["value"] == 24000000 and m["bytes_read"]["value"] == 184000
    assert m["bytes_read_per_frame"]["value"] == 184000 and m["kernel_us"]["value"] == 170000
    assert m["beats_per_request"]["value"] == pytest.approx(368000000 / 32 / 770000)
    assert m["lbtf_ll"]["value"] == -3.5  # the model quality beside the counters
    assert "engine" not in run["params"] and run["params"]["clk_mhz"] == 143.0
    t = run["tools"]
    assert t["xclbin_sha256"] == _sha(xclbin) and t["bitstream_build"] == "build"
    assert t["clk_mhz"] == "143" and t["requested_mhz"] == "300"
    assert t["unit_study_tag"] == "linked-x" and t["unit_study_dirty"] == "false"
    assert t["unit_matches_bitstream"] == "true" and t["unit_files_compared"] == "2"
    assert t["identity_read"] == "import" and t["injector_commit"] == "abc1234"
    assert "read when the document was imported" in run["note"]
    assert run["unit"] == "op_spa" and run["harness"] == "operator"
    # the dense mode on the same frames is the baseline beside the sparse candidate
    assert cand["workload"] == base["workload"] == "m:lbtf:limit=4.0:max_length=8192:layers=16"
    assert cand["params"] == base["params"] == run["params"]
    assert cand["metrics"]["cycles_total"]["value"] == 1200000
    assert cand["metrics"]["cycles"]["value"] == 12000
    assert cand["metrics"]["mismatches"]["value"] == 0  # a part of a bit-exact run
    assert base["metrics"]["cycles"]["value"] == 98000 and "variant" not in base
    assert base["metrics"]["kernel_us"]["value"] == 50000
    (pair,) = [p for p in results.vs_baseline(results.load(study), "cycles", tier="fpga")
               if p["baseline_id"]]  # the whole run's record has no dense twin
    assert (pair["candidate_id"], pair["baseline_id"]) == (cand["id"], base["id"])
    assert pair["ratio"] == pytest.approx(1200000 / 9800000)
    assert cli.main(["-C", str(study), "results", "validate"]) == 0
    # a second import adds nothing; the bitstream no longer matching the clone is said
    assert _imported(import_documents(study, [doc])) == []
    (unit / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic a; endmodule\n")
    again = engine_run.identity("card", f"{unit}::op_spa", {"xclbin": str(xclbin)})
    assert again["unit_matches_bitstream"] == "false: hw/rtl/spa_top.sv"
    assert again["unit_study_dirty"] == "true"


def test_the_identity_the_run_read_wins_and_fastsim_names_its_memory(tmp_path):
    study = _study(tmp_path / "study", baseline_variant="dense mode")
    ident = {"backend": "fastsim", "engine_unit": "op_spa", "memory": "hbm_u280_banks2",
             "unit_study_commit": "1234567"}
    eng = {"backend": "fastsim", "dense_layers": [0, 1]}
    doc = _doc(tmp_path / "out" / "fs.json", eng, identity=ident)
    acc, run, cand, base = _imported(import_documents(study, [doc]))
    assert run["tier"] == cand["tier"] == base["tier"] == "sim_rtl"
    assert run["tools"]["identity_read"] == "run"
    assert run["tools"]["unit_study_commit"] == "1234567"
    assert "clk_mhz" not in run["params"]
    assert cand["params"]["memory"] == base["params"]["memory"] == "hbm_u280_banks2"
    assert cand["workload"].endswith(":layers=0,1")
    assert base["variant"] == "dense mode"  # the study's [baseline] variant
    assert results.conventions.problems(cand) == [] == results.conventions.problems(base)


def test_documents_without_an_engine_import_as_before(tmp_path):
    study = _study(tmp_path / "study")
    plain = _doc(tmp_path / "out" / "policy.json", None)
    golden = _doc(tmp_path / "out" / "golden.json", {"backend": "golden"})
    recs = _imported(import_documents(study, [plain, golden]))
    assert [(r["link"], r["tier"]) for r in recs] == [("accuracy", "eval")] * 2


def test_an_engine_mismatch_fails_every_record_of_the_document(tmp_path):
    study = _study(tmp_path / "study")
    doc = _doc(tmp_path / "out" / "bad.json", {"backend": "fastsim", "dense_layers": [0]},
               identity={"backend": "fastsim", "memory": "hbm_u280_banks2"},
               summary={**SUMMARY, "max_engine_dense_mismatches": 1})
    recs = _imported(import_documents(study, [doc]))
    assert len(recs) == 4 and not any(r["ok"] for r in recs)


def test_a_document_carrying_its_engine_blocks_is_not_given_them_twice(tmp_path):
    study = _study(tmp_path / "study")
    doc_path = _doc(tmp_path / "out" / "own.json", {"backend": "fastsim"},
                    identity={"backend": "fastsim", "memory": "hbm_u280_banks2"})
    doc = json.loads(doc_path.read_text())
    blocks = engine_run.blocks(doc, doc["record"])
    doc["records"] = [doc["record"], blocks[0]]
    doc_path.write_text(json.dumps(doc))
    recs = _imported(import_documents(study, [doc_path]))
    assert [(r["link"], r["tier"]) for r in recs] == [("accuracy", "eval"),
                                                      ("function", "sim_rtl")]


def test_one_design_on_two_bitstreams_is_one_point_with_two_runs(tmp_path):
    """Documents written since 2026-11-24 keep the engine table out of the record's params
    and variant (injector ``RECORD_BACKEND``): the same design run on two bitstreams (same
    clock) gives one design point with two runs at each tier, told apart by ``tools``."""
    from agentsparse.results import query

    study = _study(tmp_path / "study")
    unit = _study(tmp_path / "unit_clone")
    docs = []
    for name in ("opspa_a", "opspa_b"):
        xclbin = _bitstream(tmp_path / name, unit)
        xclbin.write_bytes(name.encode())  # another bitstream
        eng = {"backend": "card", "check": "policy", "dense_layers": [16],
               "options": {"xclbin": str(xclbin)}, "unit": f"{unit}::op_spa"}
        docs.append(_doc(tmp_path / "out" / f"{name}.json", eng, new=True))
    recs = _imported(import_documents(study, docs))
    assert len(recs) == 8
    by_kind: dict[tuple, list[dict]] = {}
    for r in recs:
        by_kind.setdefault((r["link"], r["tier"], r["role"]), []).append(r)
    for kind, (a, b) in by_kind.items():
        assert query.point_key(a) == query.point_key(b), kind
        assert "engine" not in a["params"]
    acc_a, acc_b = by_kind[("accuracy", "eval", "candidate")]
    assert acc_a["tools"]["engine_backend"] == "card" and "opspa_a" in acc_a["tools"]["engine"]
    run_a, run_b = by_kind[("function", "fpga", "candidate")]
    assert run_a["tools"]["bitstream_build"] == "opspa_a"
    assert run_b["tools"]["bitstream_build"] == "opspa_b"
    assert run_a["tools"]["xclbin_sha256"] != run_b["tools"]["xclbin_sha256"]
    # an old document of the same run imports as before: the table in the accuracy params
    old = _doc(tmp_path / "out" / "old.json", json.loads(acc_a["tools"]["engine"]))
    (acc_old, *_rest) = _imported(import_documents(study, [old]))
    assert acc_old["params"]["engine"]["backend"] == "card"
    assert query.point_key(acc_old) != query.point_key(acc_a)


def test_the_whole_run_says_why_it_has_no_baseline(tmp_path, capsys):
    """vs-baseline lists the whole-run function record with the reason it is unpaired (no
    whole-model dense run exists), not as a missing baseline; records imported before the
    key existed (tools.engine_run only) get the same reason."""
    from agentsparse.results import query

    study = _study(tmp_path / "study")
    ident = {"backend": "fastsim", "engine_unit": "op_spa", "memory": "hbm_u280_banks2"}
    doc = _doc(tmp_path / "out" / "fs.json", {"backend": "fastsim", "dense_layers": [16]},
               identity=ident)
    acc, run, cand, base = _imported(import_documents(study, [doc]))
    assert "no whole-model dense run" in run["tools"]["no_baseline"]
    assert ":layers=16" in run["tools"]["no_baseline"]
    rows = {r["candidate_id"]: r for r in results.vs_baseline(results.load(study), "cycles")}
    assert rows[cand["id"]]["unpaired"] == "" and rows[cand["id"]]["baseline_id"]
    assert rows[run["id"]]["unpaired"] == run["tools"]["no_baseline"]
    older = {**run, "tools": {k: v for k, v in run["tools"].items() if k != "no_baseline"}}
    assert query.no_baseline(older) == query.ENGINE_RUN_NO_BASELINE
    assert query.no_baseline({"link": "cost", "tools": {}}) == ""
    capsys.readouterr()
    assert cli.main(["-C", str(study), "results", "vs-baseline", "--metric", "cycles"]) == 0
    out = capsys.readouterr().out
    assert "| unpaired |" in out and "no whole-model dense run exists" in out


# ── what ran, against the study that imports it ───────────────────────────────────────


def _clone(src: Path, dest: Path) -> Path:
    subprocess.run(["git", "clone", "-q", str(src), str(dest)], check=True, capture_output=True)
    return dest


def _card(xclbin: Path | None, unit: Path) -> dict:
    return {"backend": "card", "check": "policy", "dense_layers": [16],
            "options": {"xclbin": str(xclbin)} if xclbin else {}, "unit": f"{unit}::op_spa"}


def test_a_bitstream_of_an_older_design_is_not_fresh_evidence_for_the_study(tmp_path):
    """Finding 1: the record's commit is the unit's that ran, and a unit that differs from
    the importing study's design reads as stale (not as the check of the current design)."""
    from agentsparse.dossier import staleness
    from agentsparse.dossier.brief import engine_identity_text

    study = _study(tmp_path / "study")
    unit = _clone(study, tmp_path / "unit_clone")  # the design the bitstream was built from
    ran = subprocess.run(["git", "-C", str(unit), "rev-parse", "--short", "HEAD"],
                         check=True, capture_output=True, text=True).stdout.strip()
    xclbin = _bitstream(tmp_path / "build", unit)
    (study / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic b; endmodule\n")
    _git(study, "commit", "-qam", "the design moved on")
    doc = _doc(tmp_path / "out" / "card.json", _card(xclbin, unit))
    acc, run, cand, base = _imported(import_documents(study, [doc]))
    assert run["tools"]["unit_matches_bitstream"] == "true"
    assert run["tools"]["unit_matches_study"] == "false: hw/rtl/spa_top.sv"
    assert run["source"]["commit"] == ran == base["source"]["commit"]  # what ran
    assert run["tools"]["imported_at_commit"] != ran
    assert acc["source"]["commit"] != ran  # the accuracy record is the import's, as before
    assert "not evidence for the study's current design" in run["note"]
    rows = results.load(study)
    check = staleness.Checker(study, rows)
    f = check.check(next(r for r in rows if r["id"] == run["id"]))
    check.close()
    assert f.stale and ("the unit that ran",
                        "differs from this study's (hw/rtl/spa_top.sv)") in f.real
    text = engine_identity_text(run)
    assert "bitstream build (sha256" in text and "identity read at import" in text
    assert "matches this study: false: hw/rtl/spa_top.sv" in text
    # the same bitstream imported into the study it was built from matches
    acc2, run2, *_ = _imported(import_documents(unit, [doc]))
    assert run2["tools"]["unit_matches_study"] == "true"


def test_the_match_covers_unit_parameters_and_library_files(tmp_path):
    """Finding 9: unit_matches_bitstream compares the unit parameters the build used (what
    model/config.py and the generated headers derive from) and the library files."""
    import agentsparse

    unit = _study(tmp_path / "unit")
    built = {"study": str(unit), "descriptor": str(unit / "model" / "op_spa.py"),
             "descriptor_sha256": _sha(unit / "model" / "op_spa.py"),
             "sources_sha256": {str(unit / "hw" / "rtl" / "spa_top.sv"):
                                _sha(unit / "hw" / "rtl" / "spa_top.sv")},
             "unit_params": {"D": 128, "DENSE": 0}}
    assert engine_run.files_match(unit, built) == ("true", 4)
    assert engine_run.files_match(unit, {**built, "unit_params": {"D": 64}})[0] == \
        "false: params.D 128 != 64 built"
    pkg = Path(agentsparse.__file__).resolve().parent / "harness" / "lib" / "rtl"
    cell = next(iter(sorted(pkg.glob("*.sv"))))
    lib = {f"/elsewhere/agentsparse/harness/lib/rtl/{cell.name}": "00"}
    got = engine_run.files_match(unit, {**built, "sources_sha256": {
        **built["sources_sha256"], **lib}})
    assert got[0] == f"false: package harness/lib/rtl/{cell.name}"
    lib = {f"/elsewhere/agentsparse/harness/lib/rtl/{cell.name}": _sha(cell)}
    assert engine_run.files_match(unit, {**built, "sources_sha256": {
        **built["sources_sha256"], **lib}})[0] == "true"


def test_an_import_never_takes_the_importers_bitstream(tmp_path, monkeypatch):
    """A card document naming no bitstream is not given the importer's
    ASP_OP_XCLBIN (another bitstream, another clock); its records say the identity is
    unverified."""
    study = _study(tmp_path / "study")
    unit = _study(tmp_path / "unit_clone")
    other = _bitstream(tmp_path / "opspa4", unit)
    monkeypatch.setenv("ASP_OP_XCLBIN", str(other))
    doc = _doc(tmp_path / "out" / "card.json", _card(None, unit))
    acc, run, cand, base = _imported(import_documents(study, [doc]))
    t = run["tools"]
    assert "bitstream" not in t and "xclbin_sha256" not in t and "clk_mhz" not in run["params"]
    assert t["unit_matches_bitstream"] == "unknown"
    assert t["identity_unverified"].startswith("no bitstream named")
    assert "IDENTITY UNVERIFIED" in run["note"] and run["tier"] == "fpga"


def test_an_unverified_or_contradicting_identity_is_marked_or_refused(tmp_path):
    """Finding 3: an identity error at run is marked; a run identity naming another
    backend than the document's engine option refuses the document."""
    study = _study(tmp_path / "study")
    eng = {"backend": "card", "dense_layers": [16], "options": {"xclbin": "/gone.xclbin"}}
    err = _doc(tmp_path / "out" / "err.json", eng,
               identity={"backend": "card", "identity_error": "OSError: gone"})
    acc, run, *_ = _imported(import_documents(study, [err]))
    assert run["tools"]["identity_unverified"] == "OSError: gone"
    assert run["tools"]["identity_read"] == "run"
    lie = _doc(tmp_path / "out" / "lie.json", eng,
               identity={"backend": "fastsim", "memory": "hbm_u280_banks2"})
    (done,) = import_documents(study, [lie])
    assert done["status"] == "refused" and "'fastsim' backend" in done["error"]


def test_reimporting_a_document_does_not_bring_back_a_superseded_record(tmp_path):
    """Finding 4."""
    study = _study(tmp_path / "study")
    doc = _doc(tmp_path / "out" / "fs.json", {"backend": "fastsim", "dense_layers": [16]},
               identity={"backend": "fastsim", "memory": "hbm_u280_banks2"})
    recs = _imported(import_documents(study, [doc]))
    (study / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic c; endmodule\n")
    _git(study, "commit", "-qam", "next design")
    results.supersede(study, [r["id"] for r in recs], "HEAD", "the next design")
    again = import_documents(study, [doc])
    assert [d["status"] for d in again] == ["duplicate"] * 4
    assert results.active(results.load(study)) == []


def test_mismatch_paths_each_fail_the_records(tmp_path):
    """The review's surviving mutations: the summary's engine counters fail a document whose
    own blocks say nothing wrong; the dense baseline's own check sets its ok."""
    study = _study(tmp_path / "study")
    path = _doc(tmp_path / "out" / "own.json", {"backend": "fastsim"},
                identity={"backend": "fastsim", "memory": "hbm_u280_banks2"},
                summary={**SUMMARY, "max_engine_mismatches": 3})
    doc = json.loads(path.read_text())
    blocks = engine_run.blocks(doc, doc["record"])
    blocks[0]["metrics"]["mismatches"]["value"] = 0  # a block that hides the mismatch
    blocks[0]["ok"] = True
    blocks[0]["metrics"]["bit_exact"]["value"] = True
    doc["records"] = [doc["record"], blocks[0]]
    path.write_text(json.dumps(doc))
    recs = _imported(import_documents(study, [path]))
    assert len(recs) == 2 and not any(r["ok"] for r in recs)
    dense_bad = _doc(tmp_path / "out" / "d.json", {"backend": "fastsim", "dense_layers": [0]},
                     identity={"backend": "fastsim", "memory": "hbm_u280_banks2"},
                     summary={**SUMMARY, "max_engine_dense_mismatches": 1})
    d = json.loads(dense_bad.read_text())
    run, cand, base = engine_run.blocks(d, d["record"])
    assert run["ok"] and cand["ok"] and base["ok"] is False


def test_a_simulation_without_its_memory_preset_gives_no_pairing_and_zero_frames_none(
        tmp_path):
    study = _study(tmp_path / "study")
    nomem = _doc(tmp_path / "out" / "nomem.json", {"backend": "fastsim", "dense_layers": [0]},
                 identity={"backend": "fastsim", "identity_error": "no runtime"})
    assert [(r["link"], r["tier"]) for r in _imported(import_documents(study, [nomem]))] == [
        ("accuracy", "eval"), ("function", "sim_rtl")]
    zero = _doc(tmp_path / "out" / "zero.json", {"backend": "fastsim"},
                summary={**SUMMARY, "max_engine_frames": 0})
    assert [r["link"] for r in _imported(import_documents(study, [zero]))] == ["accuracy"]


def test_a_dense_pairing_without_the_sparse_counts_has_no_candidate(tmp_path):
    """``batch="forward"`` with ``dense_layers`` does not know the sparse
    counts of the dense layers' frames alone; the document leaves them out and the import
    makes the dense baseline only, never a candidate of 0 cycles and 0 bytes."""
    eng = {"backend": "fastsim", "batch": "forward", "dense_layers": [1]}
    ident = {"backend": "fastsim", "memory": "hbm_u280_banks2"}
    summary = {k: v for k, v in SUMMARY.items() if "_dense_paired_" not in k}
    d = json.loads(_doc(tmp_path / "out" / "f.json", eng, identity=ident,
                        summary=summary).read_text())
    got = [(b["link"], b["role"]) for b in engine_run.blocks(d, d["record"])]
    assert got == [("function", "candidate"), ("behaviour", "baseline")]


@pytest.mark.parametrize("key", ["max_engine_cycles", "max_engine_dense_cycles",
                                 "max_engine_dense_paired_cycles"])
def test_an_engine_block_of_zero_cycles_is_refused(tmp_path, key):
    """Frames that ran in 0 cycles are a lost count (the engine's 0 for "not known"), not
    a measurement: the import refuses the document rather than pair 0 against a baseline."""
    from agentsparse.bridge.errors import BridgeError

    eng = {"backend": "fastsim", "dense_layers": [0]}
    d = json.loads(_doc(tmp_path / "out" / "z.json", eng,
                        identity={"backend": "fastsim", "memory": "hbm_u280_banks2"},
                        summary={**SUMMARY, key: 0}).read_text())
    with pytest.raises(BridgeError, match="count is 0") as err:
        engine_run.blocks(d, d["record"])
    # the message says which counter was lost and what to do
    assert f"{key}: " in str(err.value) and "busy_cycles" in str(err.value)
    assert "re-run the evaluation" in str(err.value)


def test_the_zero_counts_of_nothing_run_are_not_refused(tmp_path):
    """0 cycles is refused only for frames that ran: a run of 0
    frames and 0 cycles imports as its accuracy record alone, and a run without dense
    layers (0 dense frames, 0 dense cycles) imports its function record."""
    study = _study(tmp_path / "study")
    ident = {"backend": "fastsim", "memory": "hbm_u280_banks2"}
    none = _doc(tmp_path / "out" / "none.json", {"backend": "fastsim"}, identity=ident,
                summary={**SUMMARY, "max_engine_frames": 0, "max_engine_cycles": 0})
    assert [r["link"] for r in _imported(import_documents(study, [none]))] == ["accuracy"]
    nodense = {k: v for k, v in SUMMARY.items() if "_dense_" not in k}
    nodense |= {"max_engine_dense_frames": 0, "max_engine_dense_cycles": 0,
                "max_engine_dense_paired_cycles": 0}
    plain = _doc(tmp_path / "out" / "plain.json", {"backend": "fastsim"}, identity=ident,
                 summary=nodense)
    assert [(r["link"], r["tier"]) for r in _imported(import_documents(study, [plain]))] == [
        ("accuracy", "eval"), ("function", "sim_rtl")]


@pytest.mark.parametrize("where", ["counters", "block"])
def test_a_document_carrying_a_zero_cycle_engine_block_is_refused(tmp_path, where):
    """A document that carries its engine blocks is not given them again (``blocks`` is
    not asked), so the refusal is made on that path too: a carried block with frames and
    0 cycles, or the document's own counters at 0, refuse the document; nothing is
    imported."""
    study = _study(tmp_path / "study")
    ident = {"backend": "fastsim", "memory": "hbm_u280_banks2"}
    p = _doc(tmp_path / "out" / "own0.json", {"backend": "fastsim"}, identity=ident)
    doc = json.loads(p.read_text())
    run = engine_run.blocks(doc, doc["record"])[0]
    if where == "block":
        run["metrics"]["cycles"]["value"] = run["metrics"]["cycles_total"]["value"] = 0
    else:
        doc["injector"]["summary"]["max_engine_cycles"] = 0
    doc["records"] = [doc["record"], run]
    p.write_text(json.dumps(doc))
    (got,) = import_documents(study, [p])
    assert got["status"] == "refused" and "not imported" in got["error"]
    assert "busy_cycles was lost" in got["error"] and "re-run the evaluation" in got["error"]
    assert results.load(study) == []


# ── a run older than its bitstream ────────────────────────────────────────────────────


@pytest.mark.parametrize(("ended", "elapsed", "older"), [
    ("2026-11-23T18:20:00-0500", 600.0, True),   # started 18:10, link finished 18:16
    ("2026-11-23T18:40:00-0500", 600.0, False),  # started 18:30
    ("2026-11-22T11:42:29-0500", None, True),    # a day before, no elapsed time given
])
def test_a_card_run_older_than_its_bitstream_is_unverified(tmp_path, ended, elapsed, older):
    """The document's run time is compared with the bitstream's
    ``link_finished.txt``; a run that started before the link finished cannot have run the
    xclbin now at that path (identity read at import from a later link)."""
    study = _study(tmp_path / "study")
    xclbin = _bitstream(tmp_path / "build", study)
    doc = _doc(tmp_path / "out" / "card.json", _card(xclbin, study))
    raw = json.loads(doc.read_text())
    raw["_run_meta"] |= {"timestamp": ended, **({"elapsed_s": elapsed} if elapsed else {})}
    doc.write_text(json.dumps(raw))
    acc, run, cand, base = _imported(import_documents(study, [doc]))
    for rec in (run, cand, base):
        t = rec["tools"]
        assert t["identity_verified"] == ("false" if older else "true")
        assert ("older than the bitstream" in t.get("identity_unverified", "")) is older
        assert ("IDENTITY UNVERIFIED" in rec["note"]) is older
    # the accuracy record carries the same identity (every record of the document does; it
    # was once left without one), its note unchanged
    assert acc["tools"]["identity_verified"] == run["tools"]["identity_verified"]
    assert acc["tools"].get("identity_unverified") == run["tools"].get("identity_unverified")
    assert "IDENTITY UNVERIFIED" not in acc["note"]


def test_a_run_identity_older_than_its_bitstream_is_unverified_too(tmp_path):
    """The identity the engine read when the run opened names the link it saw; a run that
    started before that link finished is marked as well."""
    from agentsparse.results import card_identity as ci

    study = _study(tmp_path / "study")
    xclbin = _bitstream(tmp_path / "build", study)
    ident = engine_run.identity("card", f"{study}::op_spa", {"xclbin": str(xclbin)})
    assert ident["identity_verified"] == "true" and ci.verified(ident)
    assert ident["bitstream_linked"] == "2026-11-23T18:16:21-05:00"
    doc = _doc(tmp_path / "out" / "card.json", _card(xclbin, study), identity=ident)
    raw = json.loads(doc.read_text())
    raw["_run_meta"]["timestamp"] = "2026-11-23T17:00:00-0500"
    doc.write_text(json.dumps(raw))
    _acc, run, *_ = _imported(import_documents(study, [doc]))
    assert run["tools"]["identity_read"] == "run"
    assert run["tools"]["identity_verified"] == "false" and not ci.verified(run["tools"])


def test_a_library_that_moved_on_since_the_build_keeps_the_commit_that_ran(tmp_path):
    """Found on a real study: every card record of one import read
    ``unit_matches_bitstream = false: package harness/lib/rtl/asp_mac_lanes.sv`` at import
    (the library cell changed after the link), so the record kept the import commit as its
    source, not the unit study's that ran, and ``supersede --by`` an earlier tag was
    refused. The unit's own files and parameters are compared first; a package-only
    difference keeps the commit that ran."""
    import agentsparse

    study = _study(tmp_path / "study")
    unit = _clone(study, tmp_path / "unit_clone")
    ran = subprocess.run(["git", "-C", str(unit), "rev-parse", "--short", "HEAD"],
                         check=True, capture_output=True, text=True).stdout.strip()
    xclbin = _bitstream(tmp_path / "build", unit)
    built = json.loads((xclbin.parent / "build.json").read_text())
    cell = sorted((Path(agentsparse.__file__).resolve().parent / "harness" / "lib" / "rtl")
                  .glob("*.sv"))[0]
    built["study_units"]["op_spa"]["sources_sha256"][
        f"/elsewhere/agentsparse/harness/lib/rtl/{cell.name}"] = "00"  # moved on since
    built["study_units"]["op_spa"]["unit_params"] = {"D": 64}  # and a parameter differs
    (xclbin.parent / "build.json").write_text(json.dumps(built))
    assert engine_run.files_match(unit, built["study_units"]["op_spa"])[0] == \
        "false: params.D 128 != 64 built"  # the unit's own difference comes first
    built["study_units"]["op_spa"]["unit_params"] = {"D": 128}
    (xclbin.parent / "build.json").write_text(json.dumps(built))
    (study / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic b; endmodule\n")
    _git(study, "commit", "-qam", "the design moved on")
    doc = _doc(tmp_path / "out" / "card.json", _card(xclbin, unit))
    _acc, run, *_ = _imported(import_documents(study, [doc]))
    assert run["tools"]["unit_matches_bitstream"] == f"false: package harness/lib/rtl/{cell.name}"
    assert run["source"]["commit"] == ran and run["tools"]["imported_at_commit"] != ran


def test_the_brief_names_runs_of_another_revision_per_bitstream(tmp_path):
    """Read on a whole engine study: a card run of an earlier revision sat in
    the trade-off table as the design point's ``fpga`` cell (marked only †), the scope
    line listed bare ids "of a unit that differs", and the engine table printed as a
    point label in JSON with paths. Now: out of the table, one line per bitstream with what
    ran, the frame check and the dense pairing, each cited; the engine as ``card <build>``."""
    from agentsparse import dossier
    from agentsparse.dossier.evidence import param_text

    study = _study(tmp_path / "study")
    unit = _clone(study, tmp_path / "unit_clone")
    ran = subprocess.run(["git", "-C", str(unit), "rev-parse", "--short", "HEAD"],
                         check=True, capture_output=True, text=True).stdout.strip()
    xclbin = _bitstream(tmp_path / "build", unit)
    (study / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic b; endmodule\n")
    _git(study, "commit", "-qam", "the design moved on")
    doc = _doc(tmp_path / "out" / "card.json", _card(xclbin, unit))
    _acc, run, cand, base = _imported(import_documents(study, [doc]))
    d = dossier.build(study, lint=False)
    brief = dossier.markdown(d.brief)
    short = d.brief.short if hasattr(d.brief, "short") else d.audit.short
    sec = brief.split("**Engine runs of other revisions of the unit**", 1)[1]
    line = sec.split("\n- ", 1)[1].split("\n", 1)[0]
    assert line.startswith(f"bitstream `build` (kernel clock 143 MHz of 300 requested; unit at "
                           f"`{ran}`, tag `linked-x`, an earlier commit of this study; "
                           "differs from this study first at `hw/rtl/spa_top.sv`;"
                           " identity read at import)")
    assert "1 model run(s) (lbtf): 2,000 frames compared with the policy, 0 mismatches" in line
    assert f"`{short[run['id']]}`" in line
    assert "the sparse run against the dense mode on the frames of layer(s) 16:" in line
    assert f"`{short[cand['id']]}` ÷ `{short[base['id']]}`" in line
    assert "**Scope & verification:**" not in brief or short[run["id"]] not in \
        brief.split("**Scope & verification:**", 1)[1].split("\n", 1)[0]
    trade = brief.split("## Trade-off", 1)[1].split("**Engine runs", 1)[0]
    assert "· `fpga`" not in trade
    audit = dossier.markdown(d.audit)
    func = audit.split("## 2. Function", 1)[1].split("\n## 3.", 1)[0]
    assert "| what ran |" in func and (f"build (143 MHz), unit `{ran}` · **other revision** "
                                       "(differs at `hw/rtl/spa_top.sv`)") in func
    assert param_text(_card(xclbin, unit)) == "card build"
    assert param_text({"a": 1}) == '{"a": 1}'


# ── the unit identity on every record of the document ───────────────────────────


def test_every_block_of_a_two_block_document_carries_the_unit_identity(tmp_path):
    """The identity of the unit that ran (and whether it is this study's) is on every
    record a document gives, not on the engine blocks alone: here a document with two
    blocks of its own (two tasks) and the engine run's blocks, imported into a study whose
    design moved on since the bitstream was built from it. Each record says the unit
    differs, and is stale for that by its own field (no look-up of the engine run of the
    same document)."""
    from agentsparse.dossier import staleness

    study = _study(tmp_path / "study")
    unit = _clone(study, tmp_path / "unit_clone")
    xclbin = _bitstream(tmp_path / "build", unit)
    (study / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic b; endmodule\n")
    _git(study, "commit", "-qam", "the design moved on")
    path = _doc(tmp_path / "out" / "two.json", _card(xclbin, unit), new=True)
    doc = json.loads(path.read_text())
    second = {**doc["record"], "workload": "m:qasper:limit=4.0:max_length=8192",
              "metrics": {"qasper_f1": {"value": 0.3, "unit": "1"}}}
    doc["records"] = [doc["record"], second]
    path.write_text(json.dumps(doc))
    recs = _imported(import_documents(study, [path]))
    assert [(r["link"], r["workload"].split(":")[1]) for r in recs[:2]] == [
        ("accuracy", "lbtf"), ("accuracy", "qasper")]
    assert len(recs) == 5  # the two blocks, the run, the dense pairing
    want = recs[2]["tools"]  # the engine run's identity
    assert want["unit_matches_study"] == "false: hw/rtl/spa_top.sv"
    for r in recs:
        t = r["tools"]
        for k in ("unit_matches_study", "engine_unit", "backend", "identity_read",
                  "identity_verified", "unit_matches_bitstream", "xclbin_sha256",
                  "unit_study_commit"):
            assert t.get(k) == want[k], (r["link"], r["workload"], k)
    rows = results.load(study)
    check = staleness.Checker(study, rows)
    check._engine_in_the_loop = lambda rec: []  # type: ignore[method-assign]
    try:
        for r in recs[:2]:
            f = check.check(next(x for x in rows if x["id"] == r["id"]))
            assert (staleness.UNIT_INPUT, "differs from this study's (hw/rtl/spa_top.sv)") \
                in f.real
    finally:
        check.close()


def test_a_document_carrying_its_engine_blocks_gives_their_identity_to_the_others(tmp_path):
    """A document whose engine blocks were written before the import (tools.engine_run)
    still has the match against the importing study computed, on every record."""
    study = _study(tmp_path / "study")
    path = _doc(tmp_path / "out" / "own.json", {"backend": "fastsim"},
                identity={"backend": "fastsim", "memory": "hbm_u280_banks2",
                          "engine_unit": "op_spa"})
    doc = json.loads(path.read_text())
    doc["records"] = [doc["record"], engine_run.blocks(doc, doc["record"])[0]]
    path.write_text(json.dumps(doc))
    acc, run = _imported(import_documents(study, [path]))
    assert "unit_matches_study" not in doc["records"][1]["tools"]  # written without a study
    assert run["tools"]["unit_matches_study"] == acc["tools"]["unit_matches_study"]
    assert acc["tools"]["engine_unit"] == "op_spa" and acc["tools"]["backend"] == "fastsim"
    assert "engine_run" not in acc["tools"]  # the accuracy record is no engine block


def test_a_document_with_engine_blocks_of_two_runs_keeps_each_identity(tmp_path, capsys):
    """A document carrying the engine blocks of two runs (card run A,
    fastsim run B) gave every block A's identity: B's blocks read A's bitstream hash and
    identity_verified true, the accuracy record backend card. Each engine block keeps its
    own identity (and gets its own match against the study); the other records get none
    when the engine blocks disagree, and the import says so."""
    study = _study(tmp_path / "study")
    unit = _clone(study, tmp_path / "unit_clone")
    xclbin = _bitstream(tmp_path / "build", unit)
    a = json.loads(_doc(tmp_path / "a.json", _card(xclbin, unit), new=True).read_text())
    b = json.loads(_doc(tmp_path / "b.json", {"backend": "fastsim"}, new=True,
                        identity={"backend": "fastsim", "memory": "hbm_u280_banks2",
                                  "engine_unit": "op_spa"}).read_text())
    ba = engine_run.blocks(a, a["record"], study)
    bb = engine_run.blocks(b, b["record"])
    doc = {**b, "records": [b["record"], *ba, *bb]}
    path = tmp_path / "out" / "mixed.json"
    path.parent.mkdir()
    path.write_text(json.dumps(doc))
    done = import_documents(study, [path])
    recs = _imported(done)
    acc, *engine = recs
    card = [r for r in engine if r["tier"] == "fpga"]
    fast = [r for r in engine if r["tier"] == "sim_rtl"]
    assert card and fast
    for r in fast:
        t = r["tools"]
        assert t["backend"] == "fastsim" and "xclbin_sha256" not in t, t
        assert "identity_verified" not in t and t["unit_matches_study"]  # its own match
    for r in card:
        assert r["tools"]["backend"] == "card" and r["tools"]["xclbin_sha256"]
    assert not set(engine_run.IDENTITY_KEYS) & set(acc["tools"])  # neither run's
    assert "2 different unit identities" in done[0]["warning"]
    assert sum("warning" in d for d in done) == 1
    capsys.readouterr()
    path2 = tmp_path / "out2" / "mixed.json"
    path2.parent.mkdir()
    path2.write_text(json.dumps({**doc, "label": "again"}))
    assert cli.main(["-C", str(study), "results", "import", "--dry-run", str(path2)]) == 0
    assert "WARNING: " in capsys.readouterr().out


def test_a_key_a_block_states_is_kept(tmp_path):
    """carry() fills in what a block does not state: a second block of the document that
    names its own memory preset keeps it."""
    study = _study(tmp_path / "study")
    path = _doc(tmp_path / "out" / "fs.json", {"backend": "fastsim", "dense_layers": [16]},
                identity={"backend": "fastsim", "memory": "hbm_u280_banks2"})
    doc = json.loads(path.read_text())
    second = {**doc["record"], "workload": "m:qasper:limit=4.0:max_length=8192",
              "metrics": {"qasper_f1": {"value": 0.3, "unit": "1"}},
              "tools": {**doc["record"]["tools"], "memory": "its_own"}}
    doc["records"] = [doc["record"], second]
    path.write_text(json.dumps(doc))
    first, mine, run, *_ = _imported(import_documents(study, [path]))
    assert first["tools"]["memory"] == run["tools"]["memory"] == "hbm_u280_banks2"
    assert mine["tools"]["memory"] == "its_own"
