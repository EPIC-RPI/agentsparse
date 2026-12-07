"""hls_compat_apint.h: the exact-width ap_int / ap_uint a portable HLS core gets under plain
g++. Hand-checked values with g++ alone, and a differential run against Vitis HLS's own
<ap_int.h>: the same program compiled once with Vitis' headers and once with the shim (both
by g++; no vendor tool runs) must print the same bits for every result."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agentsparse.hwtools.site import tool_path

PKG_ROOT = Path(__file__).resolve().parents[1]
SHIM_DIR = PKG_ROOT / "agentsparse" / "flow" / "data" / "hls"
FIX = Path(__file__).parent / "fixtures" / "hls_compat"
VITIS_INCLUDE_FALLBACK = Path("/opt/xilinx/Vitis_HLS/2023.2/include")
PARTS = 16  # the differential program is compiled in this many parts, in parallel
DIV_BUG = "vitis-div-bug"  # a line the Vitis build could not trust (see apint_diff.cpp)


def _gxx() -> str | None:
    return tool_path("g++") or shutil.which("g++")


def _vitis_include() -> Path | None:
    candidates = []
    exe = tool_path("vitis_hls")
    if exe:
        for e in (Path(exe), Path(exe).resolve()):
            candidates.append(e.parent.parent / "include")
    candidates.append(VITIS_INCLUDE_FALLBACK)
    for c in candidates:
        if (c / "ap_int.h").is_file():
            return c
    return None


GXX = _gxx()
VITIS_INCLUDE = _vitis_include()


def _compile(args: list[str], out: Path) -> None:
    proc = subprocess.run([GXX, *args, "-o", str(out)], capture_output=True, text=True,
                          timeout=600)
    assert proc.returncode == 0, f"g++ {' '.join(args)} failed:\n{proc.stderr[-3000:]}"


def _run(exe: Path) -> str:
    proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"{exe.name} exited {proc.returncode}:\n{proc.stderr[-2000:]}"
    return proc.stdout


@pytest.mark.skipif(GXX is None, reason="g++ not found")
def test_hand_checked_values(tmp_path):
    exe = tmp_path / "apint_basic"
    _compile(["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{SHIM_DIR}",
              str(FIX / "apint_basic.cpp")], exe)
    out = _run(exe)
    assert out.strip().splitlines()[-1].startswith("PASS"), out


@pytest.mark.skipif(GXX is None, reason="g++ not found")
def test_header_needs_no_vendor_header(tmp_path):
    src = tmp_path / "solo.cpp"
    src.write_text('#include "hls_compat_apint.h"\n'
                   "int main() { ap_uint<17> m = 0x1FFFF; m += 1; return m.to_int(); }\n")
    _compile(["-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", f"-I{SHIM_DIR}",
              str(src)], tmp_path / "solo")
    text = (SHIM_DIR / "hls_compat_apint.h").read_text()
    assert "#include <ap_" not in text and "#include \"ap_" not in text


@pytest.mark.skipif(GXX is None or VITIS_INCLUDE is None,
                    reason="Vitis HLS headers (vitis_hls install include/ap_int.h) not found")
def test_bit_exact_with_vitis_ap_int(tmp_path):
    src = FIX / "apint_diff.cpp"
    jobs = []
    for k in range(PARTS):
        common = ["-std=c++17", "-O0", "-w", f"-DNPARTS={PARTS}", f"-DPART={k}", str(src)]
        jobs.append((["-I" + str(VITIS_INCLUDE), *common], tmp_path / f"vitis_{k}"))
        jobs.append((["-DUSE_SHIM", "-I" + str(SHIM_DIR), *common], tmp_path / f"shim_{k}"))
    workers = max(1, min(2 * PARTS, os.cpu_count() or 1))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda j: _compile(*j), jobs))
        outputs = list(pool.map(_run, [exe for _, exe in jobs]))

    compared = skipped = 0
    for k in range(PARTS):
        vitis = outputs[2 * k].splitlines()
        shim = outputs[2 * k + 1].splitlines()
        for n, (v, s) in enumerate(zip(vitis, shim, strict=False)):
            if v.endswith(" " + DIV_BUG):
                # Vitis' own long division was inconsistent on these operands; the shim
                # divides exactly. Same operation on both sides, value not compared.
                assert s.split()[:2] == v.split()[:2], f"part {k} line {n + 1}: {v!r} / {s!r}"
                skipped += 1
                continue
            assert v == s, (f"part {k} line {n + 1} differs:\n  vitis: {v}\n  shim:  {s}")
            compared += 1
        assert len(vitis) == len(shim), (
            f"part {k}: vitis printed {len(vitis)} lines, shim {len(shim)}; first extra: "
            f"{(vitis[len(shim):] or shim[len(vitis):])[0]!r}")
    assert compared > 50_000, compared
    assert skipped < compared / 1000, (skipped, compared)


# ── hls::burst_maxi (hls_compat.h): Vitis' manual-burst master, the byte enables' way ─────


@pytest.mark.skipif(GXX is None, reason="g++ not found")
def test_burst_maxi_model(tmp_path):
    """The g++ model: reads, writes with byte-enable masks (ap and plain elements), a
    port passed by value into a function is the same port, two requests answered after
    both; every misuse stops the program (exit 3, a message)."""
    src = FIX / "burst_maxi.cpp"
    exe = tmp_path / "bm"
    _compile(["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{SHIM_DIR}",
              str(src)], exe)
    out = _run(exe).splitlines()
    assert out[-1] == "PASS"
    assert "word 1 22bb22dd" in out and "word 3 44444444" in out  # mask 0x5: bytes 0 and 2
    for k, why in ((1, "past its length"), (2, "no request fully written"),
                   (3, "read without a read request"), (4, "not yet answered")):
        bad = tmp_path / f"bad{k}"
        _compile(["-std=c++17", f"-DMISUSE={k}", f"-I{SHIM_DIR}", str(src)], bad)
        proc = subprocess.run([str(bad)], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 3 and why in proc.stderr, (k, proc.returncode, proc.stderr)


@pytest.mark.skipif(GXX is None or VITIS_INCLUDE is None
                    or not (VITIS_INCLUDE or Path("/")).joinpath("hls_burst_maxi.h").is_file(),
                    reason="Vitis HLS headers (include/hls_burst_maxi.h) not found")
def test_burst_maxi_same_as_vitis_model(tmp_path):
    """The same program against Vitis' own C model (its hls_burst_maxi.h and ap_int.h,
    compiled by g++; no vendor tool runs) prints the same memory, byte for byte."""
    src = FIX / "burst_maxi.cpp"
    _compile(["-std=c++17", "-O0", "-w", "-DUSE_VITIS", f"-I{VITIS_INCLUDE}", str(src)],
             tmp_path / "vitis")
    _compile(["-std=c++17", "-O0", "-w", f"-I{SHIM_DIR}", str(src)], tmp_path / "shim")
    vitis, shim = _run(tmp_path / "vitis"), _run(tmp_path / "shim")
    assert vitis == shim and vitis.count("\n") > 10
