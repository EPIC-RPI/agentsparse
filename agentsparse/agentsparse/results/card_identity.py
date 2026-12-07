"""What ran on the card: one identity for every card-run record (contract bridge.md, "What
ran on the card").

The two makers of card-run records use it, so the records read alike and one query finds
both: the engine-run importer (:func:`agentsparse.bridge.engine_run.identity`, an engine
in a model run) and the foreign runner's record (:mod:`agentsparse.foreign.record`,
``asp xclbin run``). :func:`card_identity` returns ``tools`` entries, all strings:

==========================  ===========================================================
``backend``                 ``card``
``bitstream``               the xclbin's path, as named
``xclbin_sha256``           its sha256 (absent when it cannot be read: ``identity_error``)
``xclbin_uuid``             the xclbin's own UUID
``xclbin_interface_uuids``  the interface UUID(s) it was linked against, comma-separated
``xclbin_platform``         the platform it was linked against (names are not compared)
``interface_uuid``          the one the card check matched (a run that checked the card)
``card_shell``, ``device``,  the card as that check found it
``xrt``
``clk_mhz``                 the achieved kernel clock the xclbin carries (a link that
                            fails timing scales it down)
``requested_mhz``           the requested kernel clock (else ``build.json``'s
                            ``requested_mhz`` or ``clk_mhz``; ``clk_mhz`` falls back on its
                            ``achieved_mhz``)
``xclbin_info``             where the UUIDs and clocks were read: ``caller`` (the run's
                            own ``xclbinutil`` read), ``info file`` (the
                            ``<name>.xclbin.info`` v++ writes beside it), ``xclbinutil``
                            (read now), ``header`` (neither: the UUID from the xclbin's
                            own header, :func:`header_uuid`); absent when none could be
``bitstream_build``         the build directory's name, when ``build.json`` is beside the
                            xclbin (``asp deploy build``); ``bitstream_build_dir`` its path,
                            ``bitstream_build_id`` its ``build_id`` (builds since 2026-11-24)
``bitstream_linked``        ``link_finished.txt`` beside it: when the link finished
``card_xclbin_uuid``        the UUID of the xclbin the card held when the run was
                            recorded (the driver's ``xclbinuuid``), read at run time only
``card_xclbin_check``       ``match``, ``MISMATCH``, or ``not made: <why>`` (run time
                            only; absent on an identity read at import)
``identity_verified``       ``true`` or ``false``
``identity_unverified``     why not, when ``false``
``link_check``              ``not made: ...`` when the run's start was given but the
                            link's finish is not known (no ``link_finished.txt``)
==========================  ===========================================================

**Verified** means: the xclbin's sha256 was read, nothing failed while reading the
identity (a ``.xclbin.info`` whose UUID is not the one in the xclbin's own header,
:func:`header_uuid`, is such a failure: the file beside it describes another bitstream),
and the run did not start before the bitstream's link finished. A run older
than ``link_finished.txt`` (:func:`older_than_bitstream`) cannot have run the xclbin now at
that path: a later link replaced it, and the sha256 read at import is not the one that ran.

**The loaded bitstream** (since 2026-11-24): a run reads, while it still holds the card,
which xclbin the card has loaded (:func:`loaded_on_card`) and passes it as ``loaded``; an
xclbin UUID other than the one the record names makes the identity UNVERIFIED with both
UUIDs in the reason (the file at the path is not what the card ran: replaced since the
load, or another process loaded another bitstream). A check that was asked for and could
not be made says why in ``card_xclbin_check`` and makes the identity UNVERIFIED too
(since 2026-11-24). An import reads no card:
the card holds whatever was loaded last, long after the run.

Records written before 2026-11-24 lack ``identity_verified`` (and the UUIDs); readers
take such a record as verified when it carries the bitstream's sha256 (an engine record
imported before then does). **A card run with no identity** (amended 2026-11-25: a
record of :func:`is_card_run` without ``xclbin_sha256``, as every memory-path and stream
card record written before this date is): written before :data:`CUTOFF`, it stays
evidence and the dossier counts it in its record health ("N card records carry no
bitstream identity (made before the identity cutoff)", :func:`without_identity`);
written on or after the cutoff it is NOT verified (:func:`record_verified`) and is in no
table, answer, pairing or check (the writer refuses to write one then).

**A simulator is not the card** (amended 2026-11-25): a producer never writes a card-tier
record of a run a simulator made (:func:`simulator_refusal`, :func:`emulation_refusal`);
from :data:`CUTOFF` on, the record writer also refuses a card run without the bitstream's
sha256 or with a simulator backend (:func:`cutoff_problems`). The cutoff is set far in
the future until each producer has been validated by one card run; it is switched on by
setting the date.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

#: every key :func:`card_identity` may write (the contract's list, in its order)
KEYS = ("backend", "bitstream", "xclbin_sha256", "xclbin_uuid", "xclbin_interface_uuids",
        "xclbin_platform", "interface_uuid", "card_shell", "device", "xrt", "clk_mhz",
        "requested_mhz", "xclbin_info", "bitstream_build", "bitstream_build_dir",
        "bitstream_build_id",
        "bitstream_linked", "card_xclbin_uuid", "card_xclbin_check", "identity_verified",
        "identity_unverified", "link_check")


def _sha256(path: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _mhz(v: Any) -> str:
    return f"{float(v):g}"


def read_info(xclbin: Path) -> tuple[dict[str, Any] | None, str]:
    """The xclbin's view (:func:`agentsparse.hwtools.xclbin.parse_info`) and where it came
    from: the ``.xclbin.info`` v++ wrote beside it when there is one (no tool launched),
    else one ``xclbinutil`` read; ``(None, "")`` when neither works."""
    from agentsparse.hwtools import xclbin as xb

    beside = xclbin.with_name(xclbin.name + ".info")
    try:
        text = beside.read_text(errors="replace")
    except OSError:
        text = ""
    if text.strip():
        view = xb.parse_info(text)
        if view.get("xclbin_uuid") or view.get("clocks"):
            return view, "info file"
    if not xclbin.is_file() or xb.xclbinutil_path() is None:
        return None, ""
    try:
        return xb.info(xclbin, digest=False), "xclbinutil"
    except xb.XclbinError:
        return None, ""


# The xclbin's own UUID sits in its header (XRT's ``struct axlf``: magic, signature length,
# reserved, key block, unique id, then ``axlf_header`` whose ``uuid`` follows the
# interface UUID and the platform VBNV): bytes 416..432 of an ``xclbin2`` file.
_MAGIC = b"xclbin2\0"
_UUID_AT = 416


def header_uuid(xclbin: Path) -> str | None:
    """The UUID the xclbin file itself carries (32 lower-case hex digits), read from its
    header without a tool; ``None`` when the file is not readable or not an ``xclbin2``."""
    try:
        with Path(xclbin).open("rb") as f:
            head = f.read(_UUID_AT + 16)
    except OSError:
        return None
    if len(head) < _UUID_AT + 16 or not head.startswith(_MAGIC):
        return None
    raw = head[_UUID_AT:_UUID_AT + 16]
    return raw.hex() if any(raw) else None


def _parse_ts(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        ts = value
    else:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            ts = datetime.fromisoformat(text)
        except ValueError:
            return None
    return ts if ts.tzinfo is not None else ts.astimezone()  # naive: this host's zone


def run_started(doc: dict[str, Any]) -> datetime | None:
    """When a ``tmi eval`` document's run started: ``_run_meta.timestamp`` (written at the
    end) less ``_run_meta.elapsed_s``; ``None`` when the document does not say."""
    meta = doc.get("_run_meta") if isinstance(doc, dict) else None
    if not isinstance(meta, dict):
        return None
    end = _parse_ts(meta.get("timestamp"))
    if end is None:
        return None
    try:
        return end - timedelta(seconds=float(meta.get("elapsed_s") or 0.0))
    except (TypeError, ValueError):
        return end


def older_than_bitstream(linked: Any, started: Any) -> str:
    """Why a run that started at ``started`` cannot have run the bitstream whose link
    finished at ``linked`` (``link_finished.txt``), or ``""`` when it can or either time is
    unknown."""
    lk, st = _parse_ts(linked), _parse_ts(started)
    if lk is None or st is None or st >= lk:
        return ""
    return (f"the run (started {st.isoformat(timespec='seconds')}) is older than the "
            f"bitstream (link finished {lk.isoformat(timespec='seconds')}): a later link "
            f"replaced the xclbin at this path")


def loaded_on_card(device: str | int | None = 0, *, sysfs: Path | None = None
                   ) -> dict[str, str]:
    """Which xclbin the card holds now: ``{"uuid": ..., "device": BDF}``, or ``{"error":
    why}``. ``device``: a BDF (``0000:41:00.1``) or XRT's device index; an index is the
    position among the PCI functions that have the driver's ``xclbinuuid`` file, in BDF
    order (the order ``xbutil examine`` lists user functions in)."""
    from agentsparse.hwtools import xclbin as xb

    base = sysfs if sysfs is not None else xb.SYSFS_PCI
    bdf = str(device) if isinstance(device, str) and ":" in device else None
    if bdf is None:
        try:
            index = int(device or 0)
        except (TypeError, ValueError):
            return {"error": f"device {device!r} is neither a BDF nor an index"}
        found = sorted(p.parent.name for p in base.glob("*/xclbinuuid"))
        if not 0 <= index < len(found):
            return {"error": f"no card device {index} ({len(found)} with an xclbinuuid "
                    f"file under {base})"}
        bdf = found[index]
    uuid = xb.loaded_xclbin(bdf, sysfs=base)
    if not uuid:
        return {"device": bdf, "error": f"{base / bdf / 'xclbinuuid'} not readable or empty"}
    return {"device": bdf, "uuid": uuid}


def loaded_check(ident: dict[str, str], loaded: dict[str, Any]) -> dict[str, str]:
    """``ident`` with the run-time check of the loaded bitstream (module docstring, "The
    loaded bitstream"): ``card_xclbin_uuid``, ``card_xclbin_check`` and, on a mismatch,
    the reason in ``identity_unverified`` (:func:`verdict` keeps it)."""
    from agentsparse.hwtools.xclbin import norm_uuid

    out = dict(ident)
    held = norm_uuid(str(loaded.get("uuid") or ""))
    want = norm_uuid(out.get("xclbin_uuid", ""))
    if held:
        out["card_xclbin_uuid"] = held
    where = f" on {loaded['device']}" if loaded.get("device") else ""
    if not held:
        out["card_xclbin_check"] = f"not made: {loaded.get('error') or 'nothing read'}"
    elif not want:
        out["card_xclbin_check"] = "not made: the bitstream's own UUID is not known"
    elif held == want:
        out["card_xclbin_check"] = "match"
    else:
        out["card_xclbin_check"] = "MISMATCH"
        why = (f"the card{where} held xclbin {held} when the run was recorded, not this "
               f"bitstream's {want}")
        prior = out.get("identity_unverified", "")
        out["identity_unverified"] = f"{prior}; {why}" if prior else why
    if out["card_xclbin_check"].startswith("not made"):
        # the run asked which bitstream the card held and could not tell: what ran is not
        # established (fail closed; an import, which never asks, is judged without it)
        why = f"the card check was asked for and {out['card_xclbin_check']}"
        prior = out.get("identity_unverified", "")
        out["identity_unverified"] = f"{prior}; {why}" if prior else why
    return out


def card_identity(xclbin: str | Path | None, *, info: dict[str, Any] | None = None,
                  compat: dict[str, Any] | None = None, sha256: str | None = None,
                  started: Any = None, loaded: dict[str, Any] | None = None
                  ) -> dict[str, str]:
    """What ran on the card (module docstring): the xclbin ``xclbin`` names, read now.
    ``info``: the caller's own view of it (``hwtools.xclbin.info``), else it is read
    (:func:`read_info`); ``compat``: the card check the run made
    (``hwtools.xclbin.compatibility``); ``sha256``: the digest the caller already has;
    ``started``: when the run started, for :func:`older_than_bitstream`; ``loaded``: what
    the card held at run time (:func:`loaded_on_card`), for :func:`loaded_check` (never
    at import)."""
    from agentsparse.hwtools.xclbin import norm_uuid

    out: dict[str, str] = {"backend": "card"}
    errors: list[str] = []
    if not xclbin:
        out["identity_error"] = "no bitstream named"
        return verdict(out)
    path = Path(str(xclbin))
    out["bitstream"] = str(xclbin)
    digest = sha256 or _sha256(path)
    if digest:
        out["xclbin_sha256"] = str(digest)
    else:
        errors.append(f"bitstream {path} not readable")
    source = "caller" if info else ""
    if info is None:
        info, source = read_info(path)
    if info:
        out["xclbin_info"] = source
        for key, val in (("xclbin_uuid", info.get("xclbin_uuid")),
                         ("xclbin_platform", info.get("platform_vbnv"))):
            if val:
                out[key] = str(val)
        if info.get("interface_uuids"):
            out["xclbin_interface_uuids"] = ",".join(str(u) for u in info["interface_uuids"])
        kc = info.get("kernel_clock") or {}
        if kc.get("achieved_mhz") is not None:
            out["clk_mhz"] = _mhz(kc["achieved_mhz"])
        if kc.get("requested_mhz") is not None:
            out["requested_mhz"] = _mhz(kc["requested_mhz"])
    own = header_uuid(path)
    if own and out.get("xclbin_uuid") and norm_uuid(out["xclbin_uuid"]) != own:
        # a stale or foreign .xclbin.info beside the file: its UUID and clocks are not
        # this bitstream's, and a card check against it would compare the wrong UUID
        where = (f"the {path.name}.info beside it, which is not this bitstream's"
                 if source == "info file" else f"the {source or 'info'} read")
        errors.append(f"the xclbin's own header carries UUID {own}, not "
                      f"{out['xclbin_uuid']} as {where} says")
        out["xclbin_uuid"] = own
    elif own and not out.get("xclbin_uuid"):
        # no info file and no xclbinutil: the binary's own header still names it, so the
        # card check can compare the UUID the card holds with this file's
        out["xclbin_uuid"] = own
        out.setdefault("xclbin_info", "header")
    for key, val in (("interface_uuid", (compat or {}).get("interface_uuid")),
                     ("card_shell", (compat or {}).get("card_shell")),
                     ("device", (compat or {}).get("device")),
                     ("xrt", (compat or {}).get("xrt"))):
        if val is not None:
            out[key] = str(val)
    try:
        build = json.loads(path.with_name("build.json").read_text())
    except (OSError, json.JSONDecodeError):
        build = {}
    if isinstance(build, dict) and build:
        bdir = str(build.get("build_dir") or path.parent)
        out["bitstream_build"] = Path(bdir).name
        out["bitstream_build_dir"] = bdir
        if build.get("build_id"):
            out["bitstream_build_id"] = str(build["build_id"])
        req = build.get("requested_mhz", build.get("clk_mhz"))
        if "requested_mhz" not in out and req is not None:
            out["requested_mhz"] = _mhz(req)
        if "clk_mhz" not in out and build.get("achieved_mhz") is not None:
            out["clk_mhz"] = _mhz(build["achieved_mhz"])
    linked = path.with_name("link_finished.txt")
    if linked.is_file():
        out["bitstream_linked"] = linked.read_text().strip()
    if errors:
        out["identity_error"] = "; ".join(errors)
    if loaded is not None:
        out = loaded_check(out, loaded)
    return verdict(out, started=started)


def verdict(ident: dict[str, str], *, started: Any = None) -> dict[str, str]:
    """``ident`` with ``identity_verified`` and, when false, ``identity_unverified``
    (module docstring, "Verified"), from its ``identity_error``, its ``xclbin_sha256`` and
    the run's start against ``bitstream_linked``. A reason already there is kept."""
    out = dict(ident)
    why = [w for w in (out.get("identity_unverified", ""), out.get("identity_error", ""))
           if w]
    if not out.get("xclbin_sha256") and not out.get("identity_error"):
        why.append("no sha256 of the bitstream")
    late = older_than_bitstream(out.get("bitstream_linked"), started)
    if late:
        why.append(late)
    elif started is not None and not _parse_ts(out.get("bitstream_linked")):
        # whether the run is older than the link cannot be told: said, not failed
        out["link_check"] = "not made: no link_finished.txt beside the bitstream"
    why = list(dict.fromkeys(why))
    out["identity_verified"] = "false" if why else "true"
    if why:
        out["identity_unverified"] = "; ".join(why)
    else:
        out.pop("identity_unverified", None)
    return out


def verified(tools: dict[str, Any]) -> bool:
    """Whether a record's ``tools`` establish what ran on the card: no
    ``identity_unverified`` and ``identity_verified`` not ``false`` (old records carry
    neither)."""
    return not tools.get("identity_unverified") and str(
        tools.get("identity_verified", "true")) != "false"


# ── card runs: which records need an identity, and what refuses one ──────────────────────

#: the card tier (results.md, "Tiers": ``fpga``, on the card)
CARD_TIER = "fpga"
#: backends that are simulators, never the card (engine runs, scenarios, the runtime:
#: ``golden``, ``sim``, ``fastsim``; XRT's emulation modes; the simulators themselves)
SIM_BACKENDS = ("golden", "sim", "fastsim", "hw_emu", "sw_emu", "emu", "cocotb",
                "verilator", "icarus")
#: ``tools`` keys that name the backend a run used
BACKEND_KEYS = ("backend", "engine_backend")
#: XRT runs a bitstream on its emulator, not the card, when this is set
EMULATION_ENV = "XCL_EMULATION_MODE"
#: From this day on (local date of the record's ``ts``) ``results.append`` refuses a card
#: run without the bitstream's sha256 or with a simulator backend (:func:`cutoff_problems`).
#: Far in the future until the producers were each validated
#: by one card run; switch it on by setting the day after that validation.
CUTOFF = "2999-01-01"


def is_card_run(rec: dict[str, Any]) -> bool:
    """A record of a run on the card: tier ``fpga`` and not a ``cost`` record (``asp deploy
    cost`` reads the routed checkpoint in Vivado, at the card tier: it ran nothing on the
    card), nor a retraction, supersession or migration record."""
    if rec.get("tier") != CARD_TIER or rec.get("link") == "cost":
        return False
    return not any(str(a).startswith(("retracts:", "migrates:"))
                   for a in rec.get("artifacts") or [])


def has_identity(tools: dict[str, Any]) -> bool:
    """``tools`` name the bitstream by its digest (``xclbin_sha256``)."""
    return bool(str(tools.get("xclbin_sha256") or "").strip())


def simulator_backend(tools: dict[str, Any]) -> str:
    """The simulator backend ``tools`` name (:data:`SIM_BACKENDS`), or ``""``."""
    for key in BACKEND_KEYS:
        val = str(tools.get(key) or "").strip().lower()
        if val in SIM_BACKENDS:
            return val
    return ""


def record_verified(rec: dict[str, Any]) -> bool:
    """Whether a record establishes what it ran on: :func:`verified` of its ``tools`` and,
    for a card run (:func:`is_card_run`), no simulator backend and the bitstream's sha256,
    or else a record written before :data:`CUTOFF` (module docstring, "A card run with no
    identity": an older record is flagged by the health line, not dropped). Records of the
    other tiers ran on no card and are verified here."""
    tools = rec.get("tools") or {}
    if not verified(tools):
        return False
    if not is_card_run(rec):
        return True
    if simulator_backend(tools):
        return False
    return has_identity(tools) or record_day(rec) < CUTOFF


def unverified_reason(rec: dict[str, Any]) -> str:
    """Why :func:`record_verified` is false for ``rec`` (``""`` when it is true)."""
    if record_verified(rec):
        return ""
    tools = rec.get("tools") or {}
    if tools.get("identity_unverified"):
        return str(tools["identity_unverified"])
    if not verified(tools):
        return "identity_verified = false"
    sim = simulator_backend(tools)
    if sim:
        return f"a run on the simulator backend {sim!r} at the card tier"
    return f"no bitstream sha256 on a card run written since the identity cutoff {CUTOFF}"


def without_identity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The card runs among ``rows`` written before :data:`CUTOFF` that carry no bitstream
    identity (no ``xclbin_sha256``): the record-health count (module docstring, "A card run
    with no identity"). They stay evidence; the count says what they lack."""
    return [r for r in rows if is_card_run(r) and not has_identity(r.get("tools") or {})
            and record_day(r) < CUTOFF]


def simulator_refusal(tier: str, tools: dict[str, Any]) -> str:
    """Why a producer must not write a record at ``tier`` with ``tools`` (``""``: it may):
    a card-tier record whose tools name a simulator backend."""
    sim = simulator_backend(tools)
    if tier == CARD_TIER and sim:
        return (f"a run on the {sim!r} backend is a simulation, not a card run: it is never "
                f"recorded at the card tier ({CARD_TIER}); record it at sim_rtl (or model)")
    return ""


def emulation_refusal(env: dict[str, str] | None = None) -> str:
    """Why a card host must not run (``""``: it may): XRT is set to run its emulator
    (:data:`EMULATION_ENV`), and what it reports would be recorded at the card tier."""
    import os

    mode = (os.environ if env is None else env).get(EMULATION_ENV, "").strip()
    if mode:
        return (f"{EMULATION_ENV}={mode}: XRT would run the {mode} emulator, not the card, "
                f"and its results would be recorded at the card tier ({CARD_TIER}); unset "
                "it to run on the card")
    return ""


def record_day(rec: dict[str, Any]) -> str:
    """The local date the record was written (its ``ts``, ``YYYY-MM-DDT...``), else today."""
    day = str(rec.get("ts") or "")[:10]
    if len(day) == 10 and day[4] == "-" and day[7] == "-":
        return day
    return datetime.now().astimezone().date().isoformat()


def cutoff_problems(rec: dict[str, Any], cutoff: str | None = None) -> list[str]:
    """What the record writer refuses in ``rec`` from :data:`CUTOFF` (or ``cutoff``) on: a
    card run (:func:`is_card_run`) written that day or later without the bitstream's sha256
    or with a simulator backend. Before the cutoff, and for every other record, ``[]``."""
    day = cutoff or CUTOFF
    if not is_card_run(rec) or record_day(rec) < day:
        return []
    tools = rec.get("tools") or {}
    out = []
    if not has_identity(tools):
        out.append(f"a card run ({CARD_TIER}) without the bitstream's sha256 "
                   f"(tools.xclbin_sha256; results.card_identity) is refused since {day}")
    sim = simulator_backend(tools)
    if sim:
        out.append(f"a card run ({CARD_TIER}) on the simulator backend {sim!r} is refused "
                   f"since {day}")
    return out


__all__ = ["CARD_TIER", "CUTOFF", "EMULATION_ENV", "KEYS", "SIM_BACKENDS", "card_identity",
           "cutoff_problems", "emulation_refusal", "has_identity", "header_uuid",
           "is_card_run", "loaded_check", "loaded_on_card", "older_than_bitstream",
           "read_info", "record_day", "record_verified", "run_started", "simulator_backend",
           "simulator_refusal", "unverified_reason", "verdict", "verified",
           "without_identity"]
