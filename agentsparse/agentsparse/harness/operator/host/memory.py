"""The card's memory banks as XRT numbers them: ``HBM[k]`` -> memory index (the value
``xrtBOAlloc`` takes) and base address, read once from the xclbin's memory topology with
``xclbinutil`` and cached in the user's cache directory (never in the build directory:
:func:`cache_path`).

Why not ``xrtKernelArgGroupId``: on a user-managed kernel ``xrtPLKernelOpen`` fails
("AP_CTRL_NONE is only supported by XRT native API xrt::ip"), prints an XRT ERROR line and
costs about 13 ms. The memory topology is the same information, read without the card.
"""

from __future__ import annotations

import contextlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path


def _xclbinutil() -> str | None:
    tool = tool_path("xclbinutil")
    if not tool and tool_path("xbutil"):
        cand = Path(tool_path("xbutil")).parent / "xclbinutil"
        tool = str(cand) if cand.exists() else None
    return tool


def parse_topology(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{"HBM[0]": {"index", "base", "size", "used"}, ...}`` from MEM_TOPOLOGY JSON."""
    out = {}
    for idx, m in enumerate(doc["mem_topology"]["m_mem_data"]):
        tag = m.get("m_tag", "")
        out[tag] = {"index": idx, "base": int(str(m.get("m_base_address", "0")), 0),
                    "size": int(str(m.get("m_sizeKB", "0")), 0) * 1024,
                    "used": int(str(m.get("m_used", "0")), 0) != 0,
                    "type": m.get("m_type")}
    return out


def cache_path(xclbin: str | Path) -> Path:
    """Where the topology of ``xclbin`` is cached: the user's cache directory
    (``$XDG_CACHE_HOME`` or ``~/.cache``, ``agentsparse/xclbin/``), keyed by the file's
    path, size and modification time. A run never writes into a build directory."""
    import hashlib
    import os

    st = Path(xclbin).stat()
    key = hashlib.sha256(f"{Path(xclbin).resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()
                         ).hexdigest()[:24]
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "agentsparse" / "xclbin" / f"{key}.memory.json"


def banks(xclbin: str | Path) -> dict[str, dict[str, Any]]:
    """The bitstream's memory banks: read from ``<xclbin>.memory.json`` beside it when one
    is there and newer (older runs left it), else from the user cache
    (:func:`cache_path`), else dumped with xclbinutil and cached there."""
    xclbin = Path(xclbin)
    beside = xclbin.with_suffix(".memory.json")
    if beside.exists() and beside.stat().st_mtime >= xclbin.stat().st_mtime:
        return json.loads(beside.read_text())
    cache = cache_path(xclbin)
    if cache.exists():
        return json.loads(cache.read_text())
    tool = _xclbinutil()
    if not tool:
        raise RuntimeError("xclbinutil not found (XRT bin directory): cannot read the "
                           "memory topology")
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "mem.json"
        run = launch.tool("xclbinutil", ["--input", str(xclbin), "--dump-section",
                                         f"MEM_TOPOLOGY:JSON:{dump}"], exe=tool, timeout=300)
        if not run.ok or not dump.exists():
            raise RuntimeError(f"xclbinutil could not dump MEM_TOPOLOGY: "
                               f"{(run.stderr or run.why())[-400:]}")
        out = parse_topology(json.loads(dump.read_text()))
    with contextlib.suppress(OSError):  # an unwritable cache: read again next time
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out, indent=1))
    return out


def channel(banks_: dict[str, dict[str, Any]], k: int) -> dict[str, Any]:
    """Bank ``HBM[k]`` (channels 32, 33: DDR[0], DDR[1], which the topology names
    ``bank0``, ``bank1``; ``memory_plan.py``); refuses one the bitstream does not use (an
    allocation there would return NULL, or memory no master reaches)."""
    from .. import memory_plan

    tag = memory_plan.topology_tag(k)
    if tag not in banks_ and memory_plan.is_ddr(k) and memory_plan.name_of(k) in banks_:
        tag = memory_plan.name_of(k)  # a platform that names them DDR[i]
    if tag not in banks_:
        have = sorted((t for t in banks_ if re.match(r"HBM\[\d+\]$", t)),
                      key=lambda t: int(t[4:-1]))
        raise ValueError(f"{tag} is not in the bitstream's memory topology ({have[:4]}...)")
    b = banks_[tag]
    if not b["used"]:
        raise ValueError(f"{tag} is not connected to the kernel in this bitstream")
    return b
