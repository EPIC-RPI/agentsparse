"""Raw frame logs: a foreign simulation's per-frame input and output rows plus
the resident image it names, checked against the unit's golden model
(``bridge.framelog``, ``asp bridge frames check <stem>.framelog.json``). The framework
unit op_dense_small stands in for a study unit; the logs are written here."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agentsparse import cli
from agentsparse.bridge import framelog
from agentsparse.bridge.errors import BridgeError
from agentsparse.harness.operator import units
from agentsparse.runtime import layout

BEAT = 32


def _log(tmp_path: Path, frames: int = 5, seed: int = 0, raw_w: bool = False) -> Path:
    unit = units.get("op_dense_small")
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, (frames, 64)).astype(np.int8)
    w = rng.integers(-128, 128, (32, 64)).astype(np.int8)
    y = np.asarray(unit.golden(x, w, N_IN=64, N_OUT=32)).astype(np.int32)
    out = np.frombuffer(layout.to_bytes(y, "row", BEAT), dtype=np.uint8).reshape(frames, -1)
    if raw_w:  # the operand's bytes in C order, read back with dtype and shape
        w.tofile(tmp_path / "w.bin")
        res = {"w": "w.bin"}
    else:
        np.save(tmp_path / "w.npy", w)
        res = {"w": "w.npy"}
    path = framelog.write(tmp_path / "ds", unit="op_dense_small", stream=x.view(np.uint8),
                          out=out, resident=res, writer="test")
    if raw_w:
        m = json.loads(path.read_text())
        m["resident"]["w"] = {"path": "w.bin", "shape": ["N_OUT", "N_IN"]}
        path.write_text(json.dumps(m))
    return path


@pytest.mark.parametrize("raw_w", [False, True])
def test_a_log_of_golden_frames_checks_equal(tmp_path, raw_w):
    path = _log(tmp_path, raw_w=raw_w)
    log = framelog.read(path)
    assert (log.unit, log.n_frames, log.stream.shape[1], log.out.shape[1]) == \
        ("op_dense_small", 5, 64, 128)
    res = framelog.check(log, units.get("op_dense_small"))
    assert (res["equal"], res["mismatched"]) == (5, 0)


def test_a_changed_output_byte_is_found(tmp_path, capsys):
    path = _log(tmp_path)
    rec = tmp_path / "ds.frames.bin"
    raw = np.fromfile(rec, dtype=np.uint8).reshape(5, -1)
    raw[3, 64 + 9] ^= 0x10
    raw.tofile(rec)
    res = framelog.check(framelog.read(path), units.get("op_dense_small"))
    assert res["mismatched"] == 1 and res["first"][0]["frame"] == 3
    assert res["first"][0]["byte"] == 9
    assert cli.main(["bridge", "frames", "check", str(path)]) == 1
    assert "4 of 5 logged frames equal op_dense_small's golden model" in capsys.readouterr().out


def test_cli_passes_a_clean_log_and_takes_the_stem(tmp_path, capsys):
    _log(tmp_path)
    assert cli.main(["bridge", "frames", "check", str(tmp_path / "ds"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["equal"] == 5


def test_npz_records(tmp_path):
    path = _log(tmp_path)
    log = framelog.read(path)
    np.savez(tmp_path / "ds_rec.npz", stream=log.stream, out=log.out)
    m = json.loads(path.read_text())
    m["records"] = "ds_rec.npz"
    (tmp_path / "npz.framelog.json").write_text(json.dumps(m))
    res = framelog.check(framelog.read(tmp_path / "npz.framelog.json"),
                         units.get("op_dense_small"))
    assert res["equal"] == 5


def test_calls_split_the_frames(tmp_path):
    path = _log(tmp_path)
    m = json.loads(path.read_text())
    m["calls"] = [{"frames": [0, 2]}, {"frames": [2, 5]}]
    path.write_text(json.dumps(m))
    assert framelog.check(framelog.read(path), units.get("op_dense_small"))["equal"] == 5
    m["calls"] = [{"frames": [0, 2]}, {"frames": [3, 5]}]
    path.write_text(json.dumps(m))
    with pytest.raises(BridgeError, match="do not continue at 2"):
        framelog.read(path)


def test_problems_are_named(tmp_path):
    path = _log(tmp_path)
    rec = tmp_path / "ds.frames.bin"
    rec.write_bytes(rec.read_bytes()[:-7])
    with pytest.raises(BridgeError, match="truncated"):
        framelog.read(path)
    m = json.loads(path.read_text())
    m.pop("in_row_bytes")
    path.write_text(json.dumps(m))
    with pytest.raises(BridgeError, match="lacks"):
        framelog.read(path)
    (tmp_path / "b").mkdir()
    path2 = _log(tmp_path / "b")
    m = json.loads(path2.read_text())
    m["resident"] = {}
    path2.write_text(json.dumps(m))
    with pytest.raises(BridgeError, match="names no resident 'w'"):
        framelog.check(framelog.read(path2), units.get("op_dense_small"))
    m["params"] = {"NOT_A_PARAM": 1}
    path2.write_text(json.dumps(m))
    with pytest.raises(BridgeError, match="not op_dense_small's"):
        framelog.check(framelog.read(path2), units.get("op_dense_small"))


def test_a_capture_still_reads_as_a_capture(tmp_path):
    assert not framelog.is_log(tmp_path / "captures" / "l3h1")
    assert framelog.is_log(_log(tmp_path))
