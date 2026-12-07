"""What an ``.xclbin`` holds and whether it can load on the card as the card is now: a
wrapper of ``xclbinutil --info`` and ``xbutil examine`` (``docs/foreign-xclbin.md``).

Any xclbin, ours or someone else's: the kernels, each argument with its register offset,
its kind (buffer or scalar), its C type and size, and the memory it is connected to
(``HBM[5]``, ``bank1`` = DDR[1]); the clocks requested and achieved; the memory banks; and
the routed resource use of the dynamic region when the xclbin carries it (``SYSTEM_METADATA``
``platform.dynamic_used``: v++ 2023.2 writes it, older links do not).

**Can it load** (:func:`compatibility`): an xclbin loads on a card when one of the interface
UUIDs it was linked against (``UUID (IINTF)``, from the platform's partition metadata) is
an interface UUID the card's shell exposes. The platform and shell NAMES are information
only: ``xilinx_u280_gen3x16_xdma_1_202211_1`` (the link platform) and
``xilinx_u280_gen3x16_xdma_base_1`` (the installed shell) differ although the bitstream
loads; a check by name would refuse it. The card's interface UUIDs are read from the
driver (``/sys/bus/pci/devices/<bdf>/interface_uuids``, what the driver compares on a
load), else from the installed shell's ``partition_metadata.json`` found by the card's
logic UUID; the device list (BDF, shell name, logic UUID, ready) comes from
``xbutil examine``.

One ``xclbinutil`` call reads the xclbin (``--info`` plus the ``SYSTEM_METADATA`` and
``EMBEDDED_METADATA`` sections; about 0.4 s for an 80 MB file); it never touches the card.
``xbutil examine`` opens no device context and loads nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import launch
from .site import tool_path
from .vivado import kernel_clock, parse_xclbin_clocks

SYSFS_PCI = Path("/sys/bus/pci/devices")
# Where XRT installs a shell's partition metadata, by logic (and interface) UUID.
FIRMWARE_DIRS = (Path("/lib/firmware/xilinx"), Path("/opt/xilinx/firmware"))
INFO_TIMEOUT_S = 300.0
EXAMINE_TIMEOUT_S = 120.0
_HEX32 = re.compile(r"[0-9a-fA-F]{32}")


class XclbinError(RuntimeError):
    """The xclbin could not be read (not a file, ``xclbinutil`` missing or failing)."""


def norm_uuid(text: str) -> str:
    """A UUID as 32 lower-case hex digits (``63db0ca9-eb87-...`` and ``63DB0CA9EB87...``
    compare equal)."""
    return re.sub(r"[^0-9a-f]", "", str(text).lower())


# ── locating the XRT tools ───────────────────────────────────────────────────────────


def xrt_root() -> Path | None:
    """The XRT install: ``$XILINX_XRT``, else two levels above the site's ``xbutil``."""
    import os

    env = os.environ.get("XILINX_XRT")
    if env and Path(env).is_dir():
        return Path(env)
    xb = tool_path("xbutil")
    return Path(xb).resolve().parents[1] if xb else None


def xclbinutil_path() -> str | None:
    """``xclbinutil`` from the site config or PATH, else beside ``xbutil``."""
    found = tool_path("xclbinutil")
    if found:
        return found
    root = xrt_root()
    cand = root / "bin" / "xclbinutil" if root else None
    return str(cand) if cand and cand.is_file() else None


def xrt_env() -> dict[str, str]:
    """The site environment plus what XRT's ``setup.sh`` sets (``XILINX_XRT``, its ``bin``
    on PATH, its ``lib`` on LD_LIBRARY_PATH), without sourcing it (it fails under
    ``set -u``)."""
    from .site import subprocess_env

    env = subprocess_env()
    root = xrt_root()
    if root:
        env["XILINX_XRT"] = str(root)
        env["PATH"] = f"{root / 'bin'}:{env.get('PATH', '')}"
        lib = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{root / 'lib'}:{lib}" if lib else str(root / "lib")
    return env


# ── parsing (pure: tested on captured tool output) ───────────────────────────────────


def _field(text: str, label: str) -> str | None:
    m = re.search(rf"^\s*{re.escape(label)}:[ \t]*(.*)$", text, re.M)
    return m.group(1).strip() if m and m.group(1).strip() else None


def _section(text: str, title: str) -> str:
    """The body of a ``--info`` section (from its title line to the next ``====`` rule)."""
    m = re.search(rf"^{re.escape(title)}\s*\n-+\s*\n", text, re.M)
    if not m:
        return ""
    end = text.find("\n=====", m.end())
    return text[m.end():end if end >= 0 else len(text)]


def _blocks(body: str, key: str) -> list[dict[str, list[str]]]:
    """``Key: value`` groups that start at each ``key:`` line; a label may repeat
    (``Memory:`` once per bank), so every value is a list."""
    out: list[dict[str, list[str]]] = []
    for line in body.splitlines():
        m = re.match(r"^\s*([A-Za-z][\w ()]*?):\s*(.*?)\s*$", line)
        if not m:
            continue
        label, value = m.group(1).strip(), m.group(2)
        if label == key:
            out.append({})
        if out:
            out[-1].setdefault(label, []).append(value)
    return out


def _int(text: str | None) -> int | None:
    try:
        return int(str(text).split()[0], 0) if text not in (None, "") else None
    except (ValueError, IndexError):
        return None


def split_signature(sig: str) -> list[tuple[str, str]]:
    """``kernel (T1 a, hls::vector<float, 2>* b, int n)`` -> ``[(type, name), ...]``,
    splitting at the commas outside angle brackets and parentheses."""
    m = re.search(r"\((.*)\)\s*$", sig.strip())
    if not m:
        return []
    parts, depth, cur = [], 0, ""
    for ch in m.group(1):
        depth += ch in "<(" and 1 or 0
        depth -= ch in ">)" and 1 or 0
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    out = []
    for p in parts:
        p = p.strip()
        n = re.search(r"(\w+)\s*$", p)
        if n:
            out.append((p[:n.start()].strip(), n.group(1)))
    return out


def parse_embedded_args(xml_text: str) -> dict[str, dict[str, dict[str, Any]]]:
    """``EMBEDDED_METADATA``: ``{kernel: {arg: {"index", "size", "offset", "type",
    "buffer"}}}``; the index is what the XRT native API's ``set_arg`` takes."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not xml_text.strip():
        return out
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for k in root.iter("kernel"):
        args = out.setdefault(k.get("name", ""), {})
        for a in k.iter("arg"):
            args[a.get("name", "")] = {
                "index": _int(a.get("id")), "size": _int(a.get("size")),
                "offset": _int(a.get("offset")), "type": a.get("type"),
                "buffer": a.get("addressQualifier") == "1"}
    return out


def parse_resources(sysmeta: dict[str, Any] | None) -> dict[str, Any] | None:
    """The routed resource use of the dynamic region (kernels plus the platform's dynamic
    part) from ``SYSTEM_METADATA``, with what the user region has available; None when
    the xclbin does not carry it."""
    if not isinstance(sysmeta, dict):
        return None
    x = (sysmeta.get("system_diagram_metadata") or {}).get("xclbin") or {}
    used = ((x.get("platform") or {}).get("dynamic_used") or [None])[0]
    regions = x.get("user_regions") or [{}]
    avail = {k: _num(v) for k, v in (regions[0].get("available_resources") or {}).items()
             if k != "by_SLR" and _num(v) is not None}
    per_cu = {cu.get("cu_name"): cu.get("actual_resources")
              for cu in regions[0].get("compute_units") or [] if cu.get("actual_resources")}
    if not used and not per_cu:
        return None
    out: dict[str, Any] = {"scope": "dynamic region (kernels and the platform's dynamic "
                                    "part), SYSTEM_METADATA platform.dynamic_used"}
    if used:
        out["design_state"] = used.get("design_state")
        out["used"] = {k: _num(v) for k, v in used.items()
                       if k != "design_state" and _num(v) is not None}
    if avail:
        out["available"] = avail
    if per_cu:
        out["per_cu"] = per_cu
    return out


def _num(v: Any) -> float | int | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() else f


def parse_info(text: str, sysmeta: dict[str, Any] | None = None,
               embedded: str = "") -> dict[str, Any]:
    """The view of one xclbin from ``xclbinutil --info`` text, its ``SYSTEM_METADATA``
    (JSON) and ``EMBEDDED_METADATA`` (XML) sections (module docstring)."""
    head = _section(text, "xclbin Information")
    shell = _section(text, "Hardware Platform (Shell) Information")
    intf = _field(head, "UUID (IINTF)") or ""
    kernels_line = _field(head, "Kernels") or ""
    out: dict[str, Any] = {
        "xclbin_uuid": norm_uuid(_field(head, "UUID (xclbin)") or ""),
        "interface_uuids": sorted({norm_uuid(u) for u in _HEX32.findall(intf.replace("-", ""))}),
        "generated_by": _field(head, "Generated by"),
        "content": _field(head, "Content"),
        "platform_vbnv": _field(shell, "Platform VBNV"),
        "shell": {k: _field(shell, k) for k in ("Vendor", "Board", "Name", "Version")},
        "static_uuid": norm_uuid(_field(shell, "Static UUID") or ""),
    }
    sec = re.search(r"Sections:(.*)", head, re.S)  # the last field; wraps over lines
    out["sections"] = [s.strip() for s in (sec.group(1) if sec else "").split(",")
                       if s.strip()]
    clocks = parse_xclbin_clocks(text)
    out["clocks"] = clocks
    kc = kernel_clock([c for c in clocks if c.get("achieved_mhz") is not None])
    out["kernel_clock"] = kc
    mems = []
    for b in _blocks(_section(text, "Memory Configuration"), "Name"):
        mems.append({"tag": b["Name"][0], "index": _int((b.get("Index") or [""])[0]),
                     "type": (b.get("Type") or [""])[0],
                     "base": _int((b.get("Base Address") or [""])[0]),
                     "size": _int((b.get("Address Size") or [""])[0]),
                     "used": (b.get("Bank Used") or ["No"])[0].lower().startswith("y")})
    out["memories"] = mems
    emb = parse_embedded_args(embedded)
    kernels = []
    for m in re.finditer(r"^Kernel: (\S+)\s*\n(.*?)(?=^=====|\Z)", text, re.M | re.S):
        name, body = m.group(1), m.group(2)
        sig = _field(body, "Signature") or ""
        types = {n: t for t, n in split_signature(sig)}
        order = [n for _, n in split_signature(sig)]
        ports = [{"name": p["Port"][0], "mode": (p.get("Mode") or [""])[0],
                  "width_bits": _int((p.get("Data Width") or [""])[0]),
                  "type": (p.get("Port Type") or [""])[0]}
                 for p in _blocks(body.split("Instance:")[0], "Port")]
        instances = []
        for im in re.finditer(r"^Instance:\s*(\S+)\s*\n(.*?)(?=^Instance:|\Z)", body,
                              re.M | re.S):
            ibody = im.group(2)
            args = []
            for a in _blocks(ibody, "Argument"):
                an = a["Argument"][0]
                memories = [re.sub(r"\s*\(.*\)$", "", v) for v in a.get("Memory", [])
                            if v and not v.startswith("<")]
                e = emb.get(name, {}).get(an, {})
                port = (a.get("Port") or [""])[0]
                is_buf = e.get("buffer") if e else (port != "s_axi_control" or bool(memories))
                args.append({
                    "name": an,
                    "index": e.get("index") if e.get("index") is not None else (
                        order.index(an) if an in order else len(args)),
                    "offset": _int((a.get("Register Offset") or [""])[0]),
                    "port": port, "kind": "buffer" if is_buf else "scalar",
                    "type": e.get("type") or types.get(an), "size": e.get("size"),
                    "memories": memories})
            instances.append({"name": im.group(1),
                              "base_address": _int(_field(ibody, "Base Address")),
                              "args": args})
        kernels.append({"name": name, "signature": sig, "ports": ports,
                        "instances": instances})
    if not kernels and kernels_line:
        kernels = [{"name": k.strip(), "signature": "", "ports": [], "instances": []}
                   for k in kernels_line.split(",") if k.strip()]
    out["kernels"] = kernels
    out["resources"] = parse_resources(sysmeta)
    out["warnings"] = interface_warnings(out)
    return out


# ── what the metadata gets wrong (asp xclbin info's warnings) ────────────────────────

CONTROL_BLOCK = 0x10  # ap_ctrl, GIE, IER, ISR of an XRT-managed kernel


def _names(names: list[str]) -> str:
    return ", ".join(names) if len(names) <= 4 else \
        f"{names[0]}, {names[1]} .. {names[-1]} ({len(names)})"


def interface_warnings(inf: dict[str, Any]) -> list[str]:
    """What in an xclbin's kernel description a pointer-argument run would trip on: register
    declarations that overlap (one write clobbers another), scalars declared in the
    control block, buffer arguments with no address register (offset 0), the port list of
    the embedded kernel description listing a port twice or missing one an argument names,
    and buffer arguments connected to every bank of a kind (XRT then places each buffer in
    the first bank with room, whatever bank the kernel addresses)."""
    out: list[str] = []
    fam: dict[str, set[str]] = {}
    for m in inf.get("memories") or []:
        mm = re.fullmatch(r"([A-Za-z]+)\[\d+\]", str(m.get("tag")))
        if mm:
            fam.setdefault(mm.group(1), set()).add(m["tag"])
    for k in inf.get("kernels") or []:
        kn = k["name"]
        ports = [p["name"] for p in k.get("ports") or []]
        twice = sorted({p for p in ports if ports.count(p) > 1})
        if twice:
            out.append(f"{kn}: the kernel description lists port(s) {', '.join(twice)} more "
                       "than once")
        for ins in k.get("instances") or []:
            args = ins.get("args") or []
            missing = sorted({a["port"] for a in args if a.get("port") and ports
                              and a["port"] not in ports})
            if missing:
                out.append(f"{kn}: argument port(s) {', '.join(missing)} missing from the "
                           "kernel description's port list")
            ctl = [a["name"] for a in args if a["kind"] == "scalar"
                   and a.get("offset") is not None and a["offset"] < CONTROL_BLOCK]
            if ctl:
                out.append(f"{kn}: scalar argument(s) {_names(ctl)} declared in the control "
                           f"block (0x0-0x{CONTROL_BLOCK - 1:x}): control registers, not "
                           "arguments; leave them unset or drive them in raw mode")
            regs = []
            for a in args:
                off = a.get("offset")
                if off is None or (a["kind"] == "buffer" and off == 0):
                    continue
                size = a.get("size") or (8 if a["kind"] == "buffer" else 4)
                regs.append((off, off + size, a["name"]))
            regs.sort()
            pairs = [f"{n1} @0x{o1:x}+{e1 - o1} and {n2} @0x{o2:x}"
                     for i, (o1, e1, n1) in enumerate(regs) for (o2, _e2, n2) in regs[i + 1:]
                     if o2 < e1]
            if pairs:
                out.append(f"{kn}: overlapping register declarations: {'; '.join(pairs)} "
                           "(setting one argument overwrites the other)")
            zero = [a["name"] for a in args if a["kind"] == "buffer" and not a.get("offset")]
            if zero:
                out.append(f"{kn}: buffer argument(s) {_names(zero)} have no address "
                           "register (offset 0): the kernel cannot be told where they are; "
                           "it addresses that memory itself")
            every: dict[str, list[str]] = {}
            for a in args:
                mems = set(a.get("memories") or [])
                for f, tags in fam.items():
                    if a["kind"] == "buffer" and len(tags) > 1 and tags <= mems:
                        every.setdefault(f, []).append(a["name"])
            for f, names in every.items():
                out.append(f"{kn}: buffer argument(s) {_names(names)} are connected to "
                           f"every {f} bank ({len(fam[f])}): XRT allocates each such buffer "
                           f"in the first {f} bank with room; right for a kernel that follows "
                           "its pointer arguments, wrong for one that addresses a bank itself")
    return out


def parse_examine(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The devices of ``xbutil examine --format JSON`` (system report): ``[{"bdf",
    "shell", "logic_uuid", "ready"}]``."""
    devs = ((doc.get("system") or {}).get("host") or {}).get("devices") or []
    return [{"bdf": d.get("bdf"), "shell": d.get("vbnv"),
             "logic_uuid": norm_uuid(d.get("id") or ""),
             "ready": str(d.get("is_ready", "")).lower() == "true"} for d in devs]


def card_interfaces(bdf: str, logic_uuid: str = "", *, sysfs: Path = SYSFS_PCI,
                    firmware: tuple[Path, ...] = FIRMWARE_DIRS) -> tuple[list[str], str]:
    """The interface UUIDs the card at ``bdf`` exposes and where they were read: the
    driver's ``interface_uuids`` file, else the installed shell's partition metadata
    with ``logic_uuid``."""
    f = sysfs / bdf / "interface_uuids"
    try:
        found = [norm_uuid(u) for u in _HEX32.findall(f.read_text())]
        if found:
            return sorted(set(found)), str(f)
    except OSError:
        pass
    want = norm_uuid(logic_uuid)
    for base in firmware:
        cands = [base / want / "partition_metadata.json"] if want else []
        cands += sorted(base.glob("*/*/*/partition_metadata.json")) if base.is_dir() else []
        for p in cands:
            try:
                pm = json.loads(p.read_text()).get("partition_metadata") or {}
            except (OSError, ValueError):
                continue
            if want and norm_uuid(pm.get("logic_uuid", "")) != want:
                continue
            ids = [norm_uuid(i.get("interface_uuid", "")) for i in pm.get("interfaces", [])]
            if ids:
                return sorted(set(ids)), str(p)
    return [], ""


def loaded_xclbin(bdf: str, *, sysfs: Path = SYSFS_PCI) -> str | None:
    """The UUID of the xclbin the card holds now (the driver's ``xclbinuuid``)."""
    try:
        return norm_uuid((sysfs / bdf / "xclbinuuid").read_text().strip()) or None
    except OSError:
        return None


def compatibility(info: dict[str, Any], card: dict[str, Any],
                  device: str | int | None = None) -> dict[str, Any]:
    """Whether the xclbin of ``info`` can load on a device of ``card`` (:func:`card_state`)
    as it is now: some interface UUID of the xclbin is one the device's shell exposes.
    ``device``: a BDF or an index into the device list (default: the first). Names are
    reported, never compared."""
    devices = card.get("devices") or []
    dev = None
    if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
        i = int(device)
        dev = devices[i] if 0 <= i < len(devices) else None
    elif device:
        dev = next((d for d in devices if d.get("bdf") == device), None)
    elif devices:
        dev = devices[0]
    want = list(info.get("interface_uuids") or [])
    out: dict[str, Any] = {"xclbin_interface_uuids": want,
                           "xclbin_platform": info.get("platform_vbnv"),
                           "names_match": None}
    if dev is None:
        out.update(loadable=False, why=f"no card device {device!r} (xbutil examine lists "
                   f"{[d.get('bdf') for d in devices]})")
        return out
    have = list(dev.get("interface_uuids") or [])
    out.update(device=dev.get("bdf"), card_shell=dev.get("shell"),
               card_interface_uuids=have, card_interface_source=dev.get("interface_source"),
               loaded_xclbin=dev.get("loaded_xclbin"))
    plat = str(info.get("platform_vbnv") or "")
    out["names_match"] = bool(plat) and plat == dev.get("shell")
    common = sorted(set(want) & set(have))
    if not want:
        out.update(loadable=False, why="the xclbin names no interface UUID")
    elif not have:
        out.update(loadable=False, why="the card's interface UUIDs could not be read")
    elif not dev.get("ready", True):
        out.update(loadable=False, why=f"device {dev.get('bdf')} is not ready")
    elif common:
        out.update(loadable=True, interface_uuid=common[0],
                   why=f"interface UUID {common[0]} is the card's")
    else:
        out.update(loadable=False, why=f"xclbin interface {want} is not among the card's "
                   f"{have}: a different shell")
    return out


# ── running the tools ────────────────────────────────────────────────────────────────


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def info(xclbin: str | Path, *, timeout: float = INFO_TIMEOUT_S,
         digest: bool = True) -> dict[str, Any]:
    """:func:`parse_info` of ``xclbin`` (one ``xclbinutil`` launch), with its path, size
    and sha256. Raises :class:`XclbinError` when it cannot be read."""
    path = Path(xclbin).resolve()  # xclbinutil runs in a temporary directory (cwd)
    if not path.is_file():
        raise XclbinError(f"no such xclbin: {path}")
    exe = xclbinutil_path()
    if exe is None:
        raise XclbinError("xclbinutil not found (site config, PATH, or beside xbutil)")
    with tempfile.TemporaryDirectory(prefix="asp-xclbin-") as tmp:
        t = Path(tmp)
        run = launch.tool("xclbinutil", [
            "--input", str(path), "--info=" + str(t / "info.txt"),
            "--dump-section", f"SYSTEM_METADATA:RAW:{t / 'sys.json'}",
            "--dump-section", f"EMBEDDED_METADATA:RAW:{t / 'emb.xml'}", "--force"],
            exe=exe, timeout=timeout, cwd=tmp)
        text = (t / "info.txt").read_text(errors="replace") if (t / "info.txt").exists() else ""
        if not text:  # an xclbin without one of the sections: --info alone
            run = launch.tool("xclbinutil", ["--input", str(path), "--info"], exe=exe,
                              timeout=timeout, cwd=tmp)
            text = run.stdout if run.ok else ""
        if not text:
            raise XclbinError(f"xclbinutil could not read {path}: {run.why()}\n{run.tail(8)}")
        try:
            sysmeta = json.loads((t / "sys.json").read_text())
        except (OSError, ValueError):
            sysmeta = None
        emb = (t / "emb.xml").read_text(errors="replace") if (t / "emb.xml").exists() else ""
    out = parse_info(text, sysmeta, emb)
    out = {"path": str(path.resolve()), "size_bytes": path.stat().st_size,
           **({"sha256": sha256(path)} if digest else {}), **out}
    return out


def card_state(*, timeout: float = EXAMINE_TIMEOUT_S, sysfs: Path = SYSFS_PCI,
               firmware: tuple[Path, ...] = FIRMWARE_DIRS) -> dict[str, Any]:
    """The cards as they are now: ``{"devices": [{"bdf", "shell", "logic_uuid", "ready",
    "interface_uuids", "interface_source", "loaded_xclbin"}], "xrt": version}`` from
    ``xbutil examine`` and the driver's files. ``{"devices": [], "error": why}`` when
    ``xbutil`` is missing or fails."""
    with tempfile.TemporaryDirectory(prefix="asp-examine-") as tmp:
        out_json = Path(tmp) / "examine.json"
        run = launch.tool("xbutil", ["examine", "--format", "JSON", "-o", str(out_json),
                                     "--force"], env=xrt_env(), timeout=timeout, cwd=tmp)
        if not out_json.exists():
            return {"devices": [], "error": run.why() or "xbutil examine wrote no report"}
        doc = json.loads(out_json.read_text())
    devices = parse_examine(doc)
    for d in devices:
        ids, src = card_interfaces(d["bdf"], d["logic_uuid"], sysfs=sysfs, firmware=firmware)
        d.update(interface_uuids=ids, interface_source=src,
                 loaded_xclbin=loaded_xclbin(d["bdf"], sysfs=sysfs))
    xrt = ((doc.get("system") or {}).get("host") or {}).get("xrt") or {}
    return {"devices": devices, "xrt": xrt.get("version")}


# ── printing ─────────────────────────────────────────────────────────────────────────


def _size(n: int | None) -> str:
    if n is None:
        return "?"
    for unit, div in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div:
            return f"{n / div:g} {unit}"
    return f"{n} B"


def memory_label(tag: str) -> str:
    """``bank1`` -> ``bank1 (DDR[1])``: the link's ``sp=`` name of an Alveo DDR bank."""
    m = re.fullmatch(r"bank(\d+)", tag)
    return f"{tag} (DDR[{m.group(1)}])" if m else tag


def format_info(inf: dict[str, Any], compat: dict[str, Any] | None = None) -> str:
    """The human view of :func:`info` (and :func:`compatibility` when given)."""
    lines = [f"xclbin   {inf.get('path', '?')}"]
    if inf.get("sha256"):
        lines.append(f"sha256   {inf['sha256']}  ({_size(inf.get('size_bytes'))})")
    lines += [f"uuid     {inf.get('xclbin_uuid')}",
              f"platform {inf.get('platform_vbnv')} (interface "
              f"{', '.join(inf.get('interface_uuids') or ['none'])})",
              f"built by {inf.get('generated_by')}"]
    if compat is not None:
        verdict = "LOADABLE" if compat.get("loadable") else "NOT LOADABLE"
        lines.append(f"card     {verdict} on {compat.get('device', '?')}: {compat.get('why')}")
        if compat.get("card_shell"):
            same = "same name" if compat.get("names_match") else "names differ (not compared)"
            lines.append(f"         card shell {compat.get('card_shell')}, xclbin platform "
                         f"{compat.get('xclbin_platform')}: {same}")
    lines.append("clocks")
    for c in inf.get("clocks") or []:
        ach = c.get("achieved_mhz")
        mark = "  <- kernel clock" if inf.get("kernel_clock") and \
            c["name"] == inf["kernel_clock"].get("name") else ""
        lines.append(f"  {c['name']:<36} requested {c.get('requested_mhz')} MHz, achieved "
                     f"{'-' if ach is None else f'{ach:g} MHz'}{mark}")
    res = inf.get("resources")
    if res and res.get("used"):
        avail = res.get("available") or {}
        parts = []
        for k, v in res["used"].items():
            a = avail.get(k)
            parts.append(f"{k} {v:,}" + (f" ({100 * v / a:.1f} % of {a:,})" if a else ""))
        lines.append(f"resources ({res.get('design_state')}, dynamic region): "
                     + ", ".join(parts))
    else:
        lines.append("resources: not in the xclbin (no SYSTEM_METADATA dynamic_used)")
    for k in inf.get("kernels") or []:
        lines.append(f"kernel {k['name']}")
        for ins in k.get("instances") or []:
            lines.append(f"  instance {ins['name']} at {hex(ins['base_address'] or 0)}")
            for a in ins["args"]:
                where = ", ".join(map(memory_label, a["memories"])) if a["memories"] else "-"
                lines.append(f"    [{a['index']:>2}] {a['name']:<40} {a['kind']:<6} "
                             f"{(a.get('type') or '?')[:28]:<28} size {a.get('size') or '?'}"
                             f"  @{hex(a['offset'] or 0)}  -> {where}")
    used = [m for m in inf.get("memories") or [] if m.get("used")]
    lines.append("memories used: " + ", ".join(
        f"{memory_label(m['tag'])} ({_size(m.get('size'))})" for m in used))
    warns = inf.get("warnings") or []
    if warns:
        lines.append(f"warnings ({len(warns)}; a pointer-argument run may not drive this "
                     "kernel: docs/foreign-xclbin.md, \"Closed kernels\")")
        lines += [f"  ! {w}" for w in warns]
    return "\n".join(lines)


__all__ = ["XclbinError", "card_interfaces", "card_state", "compatibility", "format_info",
           "info", "interface_warnings", "loaded_xclbin", "memory_label", "norm_uuid",
           "parse_embedded_args",
           "parse_examine",
           "parse_info", "parse_resources", "sha256", "split_signature", "xclbinutil_path",
           "xrt_env", "xrt_root"]
