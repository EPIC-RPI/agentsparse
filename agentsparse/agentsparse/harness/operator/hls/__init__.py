"""An HLS unit in the operator slot: the frame starter's unit written in C++ for Vitis HLS.

The operator harness's frame starter (``asp harness init UNIT --starter frame``, in
``harness/operator/starter_frame/``) writes a working frame unit in RTL. This module turns
such a study of the **hls** flavor into the same unit written in C++ (templates in
``frame/``): the descriptor, golden model, captures, points and unit testbench the
starter wrote are kept; its RTL modules, their testbenches and property files are
replaced by

- ``hw/hls/<unit>.cpp``, ``<unit>.h``, ``<unit>_stages.h``, ``directives.tcl``: the core,
  stage by stage, and its interface pragmas (``ap_ctrl_hs`` for the slot's start/done,
  ``axis`` streams, an ``m_axi`` read master for the key image, ``ap_none`` control words);
- ``hw/hls/gen/slot.h``: the slot's widths, rendered from the harness's parameters;
- ``hw/rtl/<unit>.sv``: the hand-written wrapper with the slot's ports: start held as
  ``ap_start`` until ``ap_ready``, the AXI read address and data channels mapped onto the
  slot's request/response port (a read address is a request of ``ARLEN + 1`` beats tagged
  ``ARID``; Vitis' ``max_read_burst_length=16`` and the AXI 4 KiB rule keep it inside the
  slot's request rules), the write channels idle;
- ``hw/fv/<unit>_props.sv``: the stream checkers at the wrapper's ports;
- ``tb/hls/tb_<unit>.cpp``, ``model/gen_vectors.py``: the C model checked against the
  golden vectors; ``walkthrough.md``.

Then ``asp regress --through hls`` generates the RTL, and ``asp regress --through
harness`` runs the unit through the whole kernel on fastsim, beside its dense baseline
(``units.from_study`` takes an hls study's generated RTL itself; the harness records carry
``tools.rtl_origin``)::

    asp new fdh --flavor hls --harness operator
    asp -C fdh harness init fdot_hls --starter frame --flavor hls
    asp -C fdh regress --regen --through hls
    asp -C fdh regress --through harness

(``python -m agentsparse.harness.operator.hls frame|sources`` are the two steps by hand:
the conversion, and listing the generated files in ``[harness] sources``, no longer needed.)
The directives may read the point's parameters (``$P(NAME)``, ``flow.hls``), so
``asp sweep`` can vary a pipeline or partition directive.

**The write variant** (``asp harness init UNIT --starter frame --flavor hls --writes``):
the same unit with the slot's write port. A call with ``STORE`` (``cfg_user`` bit 1, a
run-time parameter) also writes each frame's output beat into a resident log (operand 2,
optional), only the bytes of the frame's g lanes enabled (a strobed write: the key image
port is a manual-burst master, ``hls::burst_maxi``, modelled for g++ in ``hls_compat.h``),
through the core's AXI write channels, which the wrapper maps onto the write
port (an address is a burst of ``AWLEN + 1`` beats, a W beat a data beat with its
``WSTRB``) and whose B channel ``hw/rtl/<unit>_wr_b.sv`` answers from ``wr_pending``, one
response per acknowledged burst (its property file ``hw/fv/<unit>_wr_b_props.sv``, proven
once in the package's tests). The descriptor gains the log operand, ``golden_resident``
(the log after the call) and the workload's read-back of the log, so the harness judges
the written memory; the unit bench gains a ``WritePort`` call, the C testbench a STORE
case. Lines between ``//@wr`` (``#@wr``) and ``//@end`` in the templates belong to the
write variant, those between ``//@ro`` and ``//@end`` to the read-only unit
(:func:`variant`).

Each point runs its own generated RTL: the default point ``build/default/hls/rtl``, a
point whose build parameters differ (a ``--set`` point of the harness step, a ``[baseline]
params`` point such as one divider lane) ``build/<point>/hls/rtl``
(``units.from_study``'s ``sources_at``; its records carry that RTL's digests). A point
whose RTL was never generated, or is stale, is refused with the command that generates
it (``asp regress --set NAME=VALUE --through hls``, or ``--role baseline`` for the
baseline point); the harness never runs another point's RTL in its place.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from agentsparse.study import build_root

TEMPLATES = Path(__file__).parent / "frame"
WR_TEMPLATES = Path(__file__).parent / "frame_wr"  # the write variant's own files and blocks
WR_APPEND = {"model/store.py.tmpl": "model/{u}.py", "model/test_store.py.tmpl":
             "model/test_{u}.py", "tb/bench_store.py.tmpl": "tb/{u}/test_{u}.py"}
UNIT_TOKEN = "fdot_hls"  # the unit name the templates are written with


def renamed(text: str, unit: str) -> str:
    """A template's text for ``unit``: the unit token, its upper-case form (include guards
    ``FDOT_HLS_H``) and the templates' own ``FDOT_`` macros and ``fdot_`` helpers, so a new
    unit keeps no name of the attention starter."""
    up = unit.upper()
    # the unit token first, held aside, so a unit whose name starts with the helpers'
    # prefix (fdot_hls itself) is not renamed twice (fdot_hls_hls, as before 2026-11-24)
    held, held_up = "\x00unit\x00", "\x00UNIT\x00"
    text = text.replace(UNIT_TOKEN.upper(), held_up).replace(UNIT_TOKEN, held)
    text = re.sub(r"\bfdot_(?=\w)", f"{unit}_", re.sub(r"\bFDOT_(?=\w)", f"{up}_", text))
    return text.replace(held_up, up).replace(held, unit)
# What the starter and the hls template wrote that the C++ unit replaces.
STARTER_RTL = ("{u}.sv", "{u}_acc.sv", "{u}_fetch.sv", "{u}_front.sv")
STARTER_FV = ("{u}_props.sv", "{u}_acc_props.sv", "{u}_fetch_props.sv", "{u}_front_props.sv")
STARTER_TB = ("{u}_acc", "{u}_fetch", "{u}_front")
EXAMPLE = ("hw/hls/sparsify_hls.cpp", "hw/hls/sparsify_hls.h", "hw/hls/sparsify_stages.h",
           "hw/rtl/sparsify_hls.sv", "hw/fv/sparsify_hls_props.sv", "tb/sparsify_hls",
           "tb/hls/tb_sparsify_hls.cpp")
SLOT_KEYS = ("BEAT_W", "BEAT_BYTES", "ADDR_W", "MAX_BURST", "CFG_W", "FRAMES_W", "PAGE_BYTES",
             "WR_PEND_W", "WR_MAX_PEND")


_MARK = re.compile(r"^\s*(?://|#)@(wr|ro|end)\s*$")


def variant(text: str, writes: bool) -> str:
    """A template's text for the read-only unit or the write variant: the lines between
    a ``//@wr`` (or ``#@wr``) line and ``//@end`` kept only with ``writes``, those between
    ``//@ro`` and ``//@end`` only without; the marker lines dropped."""
    out, mode = [], None
    for line in text.splitlines(keepends=True):
        m = _MARK.match(line)
        if m:
            mode = None if m.group(1) == "end" else m.group(1)
            continue
        if (mode == "wr" and not writes) or (mode == "ro" and writes):
            continue
        out.append(line)
    return "".join(out)


class HlsSlotError(ValueError):
    """The study is not one this module can convert."""


def slot_header() -> str:
    """``hw/hls/gen/slot.h``: the slot's widths for the C++ core (``SLOT_<key>``)."""
    from agentsparse.harness.operator.model import config

    p = config.params()
    lines = ["// GENERATED by asp from the operator harness's slot parameters "
             "(agentsparse.harness.operator.hls). Do not edit by hand.",
             "#ifndef SLOT_H", "#define SLOT_H"]
    lines += [f"#define SLOT_{k} {int(p[k])}" for k in SLOT_KEYS]
    return "\n".join([*lines, "#endif"]) + "\n"


def slot_headers(root: str | Path) -> dict[str, str]:
    """The generated slot headers a study holds or its sources need, with the text they
    must have now (relative path -> text): ``hw/hls/gen/slot.h`` when the study has it or
    a core under ``hw/hls`` includes ``slot.h``; ``hw/rtl/gen/op_wr_params.svh`` when the
    study has it or a source under ``hw/`` includes it or names an ``OP_WR_`` macro (a
    writing unit's wrapper). ``asp regress``'s mirror step checks them, ``--regen``
    writes them (a KV-writer study found it: a study converted before the slot gained
    ``WR_PEND_W`` kept a stale ``slot.h`` and no ``op_wr_params.svh``)."""
    from agentsparse.harness.operator.model import config

    root = Path(root)

    def uses(sub: str, pattern: str) -> bool:
        d = root / sub
        if not d.is_dir():
            return False
        rx = re.compile(pattern)
        return any(rx.search(f.read_text(errors="replace"))
                   for f in d.rglob("*") if f.is_file() and f.suffix in
                   (".h", ".hpp", ".cpp", ".sv", ".svh", ".v") and "gen" not in f.parts)

    out: dict[str, str] = {}
    slot = "hw/hls/gen/slot.h"
    if (root / slot).is_file() or uses("hw/hls", r'#include\s+"(gen/)?slot\.h"'):
        out[slot] = slot_header()
    wr = "hw/rtl/gen/op_wr_params.svh"
    if (root / wr).is_file() or uses("hw", r'op_wr_params\.svh|`OP_WR_'):
        out[wr] = config.wr_header_text(config.params())
    return out


def stale_headers(root: str | Path) -> list[str]:
    """The slot headers (:func:`slot_headers`) missing or different from their text."""
    root = Path(root)
    return sorted(rel for rel, text in slot_headers(root).items()
                  if not (root / rel).is_file() or (root / rel).read_text() != text)


def regen_headers(root: str | Path) -> list[str]:
    """Write the stale slot headers; returns them."""
    root = Path(root)
    want = slot_headers(root)
    stale = stale_headers(root)
    for rel in stale:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(want[rel])
    return stale


def _remove(path: Path, removed: list[str], root: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    else:
        return
    removed.append(path.relative_to(root).as_posix())


def frame(root: str | Path, unit: str, writes: bool = False) -> dict[str, Any]:
    """Convert the frame starter's RTL unit ``unit`` of the hls study at ``root`` into the
    C++ unit (module doc); ``writes``: its write variant. Returns ``{"written",
    "removed"}``."""
    from agentsparse import study as study_mod

    root = Path(root).resolve()
    st = study_mod.load(root)
    if st.flavor != "hls":
        raise HlsSlotError(f"{root}: flavor {st.flavor!r}; the C++ unit needs an hls study "
                           "(asp new DIR --flavor hls --harness operator)")
    if not (root / "model" / f"{unit}.py").is_file():
        raise HlsSlotError(f"{root}/model/{unit}.py missing: run `asp harness init {unit} "
                           "--starter frame` first")
    removed: list[str] = []
    for rel in EXAMPLE:
        _remove(root / rel, removed, root)
    for pat, sub in ((STARTER_RTL, "hw/rtl"), (STARTER_FV, "hw/fv"), (STARTER_TB, "tb")):
        for name in pat:
            _remove(root / sub / name.format(u=unit), removed, root)
    written: list[str] = []
    for src in sorted(p for p in TEMPLATES.rglob("*") if p.is_file()):
        rel = src.relative_to(TEMPLATES).as_posix().replace(UNIT_TOKEN, unit)
        if rel.endswith(".tmpl"):
            rel = rel[: -len(".tmpl")]
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(renamed(variant(src.read_text(), writes), unit))
        written.append(rel)
    if writes:
        written += _write_variant(root, unit)
    gen = root / "hw" / "hls" / "gen" / "slot.h"
    gen.parent.mkdir(parents=True, exist_ok=True)
    gen.write_text(slot_header())
    written.append(gen.relative_to(root).as_posix())
    toml = root / "study.toml"
    text = toml.read_text()
    text = re.sub(r'(?m)^(top\s*=\s*)"[^"]*"', rf'\g<1>"{unit}"', text, count=1)
    text = re.sub(r"(?m)^units\s*=\s*\[[^\]]*\]\s*\n", "", text)  # one unit: the C++ one
    toml.write_text(text)
    return {"written": written, "removed": removed}


def _write_variant(root: Path, unit: str) -> list[str]:
    """The write variant's own files, the blocks appended to the descriptor, its tests and
    the unit bench, STORE among the run-time parameters, a STORE point and the write
    port's header (module doc)."""
    import json

    from agentsparse.harness.operator.model import config as op_config

    written: list[str] = []
    for src in sorted(p for p in WR_TEMPLATES.rglob("*.tmpl") if p.is_file()):
        rel = src.relative_to(WR_TEMPLATES).as_posix()
        text = renamed(src.read_text(), unit)
        if rel in WR_APPEND:
            dst = root / WR_APPEND[rel].format(u=unit)
            if not dst.is_file():
                raise HlsSlotError(f"{dst}: the starter's file the write variant extends")
            dst.write_text(dst.read_text().rstrip("\n") + "\n" + text)
        else:
            dst = root / rel[: -len(".tmpl")].replace(UNIT_TOKEN, unit)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text)
        written.append(dst.relative_to(root).as_posix())
    cfg = root / "model" / "config.py"
    text = cfg.read_text()
    new = re.sub(r'(?m)^(\s*"DENSE": 0,.*\n)',
                 r'\1    "STORE": 0,  # per call: cfg_user[1], each output beat also into the '
                 r'resident log\n', text, count=1)
    new = re.sub(r'(?m)^PER_CALL: tuple\[str, \.\.\.\] = \("DENSE",\)',
                 'PER_CALL: tuple[str, ...] = ("DENSE", "STORE")', new, count=1)
    if new.count('"STORE"') < 2:
        raise HlsSlotError(f"{cfg}: no DENSE parameter and PER_CALL line to add STORE to")
    cfg.write_text(new)
    written.append("model/config.py")
    pts = root / "harness_points.json"
    if pts.is_file():
        points = json.loads(pts.read_text())
        points.append({"unit": unit, "params": {"DENSE": 0, "STORE": 1}, "frames": 5,
                       "n_pages": 16, "seed": 3, "with_baseline": True})
        pts.write_text(json.dumps(points, indent=1) + "\n")
        written.append("harness_points.json")
    hdr = root / "hw" / "rtl" / "gen" / "op_wr_params.svh"
    hdr.parent.mkdir(parents=True, exist_ok=True)
    hdr.write_text(op_config.wr_header_text(op_config.params()))
    written.append(hdr.relative_to(root).as_posix())
    return written


def generated_sources(root: Path) -> list[str]:
    """The default point's generated files, relative to the study (``flow.hls``)."""
    from agentsparse.flow import hls

    build = build_root(root) / "default"
    if hls.read_manifest(build) is None:
        raise HlsSlotError(f"no generated RTL under {hls.rtl_dir(build)}: run `asp regress "
                           "--through hls` first")
    return [p.relative_to(root).as_posix() for p in hls.generated_files(build)]


def set_sources(text: str, sources: list[str]) -> str:
    """``study.toml`` text with ``[harness] sources`` set to ``sources``."""
    value = "[" + ", ".join(f'"{s}"' for s in sources) + "]"
    lines = text.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "[harness]"), None)
    if start is None:
        return text.rstrip("\n") + f"\n\n[harness]\nsources = {value}\n"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
               len(lines))
    for i in range(start + 1, end):
        if re.match(r"\s*sources\s*=", lines[i]):
            lines[i] = f"sources  = {value}\n"
            return "".join(lines)
    k = end
    while k > start + 1 and not lines[k - 1].strip():
        k -= 1
    lines.insert(k, "# the RTL Vitis generated (agentsparse.harness.operator.hls sources)\n"
                    f"sources  = {value}\n")
    return "".join(lines)


def sources(root: str | Path) -> list[str]:
    """Write the generated files into ``study.toml [harness] sources``; returns them."""
    root = Path(root).resolve()
    found = generated_sources(root)
    toml = root / "study.toml"
    toml.write_text(set_sources(toml.read_text(), found))
    return found


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m agentsparse.harness.operator.hls",
                                description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frame", help="turn the frame starter's RTL unit into the C++ unit")
    f.add_argument("dir")
    f.add_argument("--unit", default=UNIT_TOKEN)
    f.add_argument("--writes", action="store_true", help="the write variant (module doc)")
    s = sub.add_parser("sources", help="list the generated RTL in [harness] sources")
    s.add_argument("dir")
    args = p.parse_args(argv)
    try:
        if args.cmd == "frame":
            out = frame(args.dir, args.unit, writes=args.writes)
            for rel in out["removed"]:
                print(f"removed {rel}")
            for rel in out["written"]:
                print(f"wrote {rel}")
            print(f"next: asp -C {args.dir} regress --regen --through hls; then "
                  f"python -m agentsparse.harness.operator.hls sources {args.dir}")
        else:
            for rel in sources(args.dir):
                print(f"[harness] sources: {rel}")
            print(f"next: asp -C {args.dir} regress --through harness")
    except (HlsSlotError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    return 0
