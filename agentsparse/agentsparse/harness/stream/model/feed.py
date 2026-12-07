"""Golden model of ``rtl/st_mp_feed.sv``: a stream unit placed in the memory-path kernel.

The feed reads ``cfg_len`` beats from ``cfg_base`` exactly as the memory-path baseline does
(``mp_passthrough``: maximum-length requests, never across a page), offers them by the
job's pattern (``st_source``), re-cuts them into the unit's ``IN_W``-bit input frames (one
every ``frame_beats`` beats, side-table word ``TBL_FRAME``; 0 = the whole job is one frame)
and re-cuts each of the unit's ``OUT_W``-bit output frames into ``BEAT_W``-bit output beats
for the kernel's consumer (a frame's partial last beat is zero-filled).
"""

from __future__ import annotations

from typing import Any

from agentsparse.harness.memory_path.model import passthrough as mp_passthrough

from .words import from_bytes, recut, to_bytes


def check_widths(mp: dict[str, Any], st: dict[str, Any]) -> None:
    """The kernel geometry the feed supports."""
    if mp["OUT_BEATS"] != 1:
        raise ValueError("the stream kernel runs at OUT_BEATS = 1 (the feed re-cuts the "
                         "unit's output to one read beat per output beat)")
    for key in ("IN_W", "OUT_W"):
        if mp["BEAT_W"] % st[key] and st[key] % mp["BEAT_W"]:
            raise ValueError(f"{key}={st[key]}: the kernel needs it to divide BEAT_W="
                             f"{mp['BEAT_W']} or be a multiple of it")
    if st["CFG_W"] > mp["CFG_W"]:
        raise ValueError(f"CFG_W={st['CFG_W']} wider than the kernel's cfg_user")


def frame_sizes(cfg_len: int, frame_beats: int) -> list[int]:
    """Read beats per input frame: ``frame_beats`` each (0: one frame of the whole job),
    the last frame taking what is left."""
    if cfg_len <= 0:
        return []
    if frame_beats <= 0 or frame_beats >= cfg_len:
        return [cfg_len]
    sizes = [frame_beats] * (cfg_len // frame_beats)
    return sizes + ([cfg_len % frame_beats] if cfg_len % frame_beats else [])


def unit_frames(image: bytes, cfg_len: int, mp: dict[str, Any], st: dict[str, Any],
                frame_beats: int = 0) -> list[list[int]]:
    """The input frames the unit sees for ``cfg_len`` beats of ``image``."""
    bb = mp["BEAT_BYTES"]
    beats = from_bytes([image[i * bb:(i + 1) * bb] for i in range(cfg_len)])
    out, at = [], 0
    for n in frame_sizes(cfg_len, frame_beats):
        out.append(recut(beats[at:at + n], mp["BEAT_W"], st["IN_W"]))
        at += n
    return out


def unit_input(image: bytes, cfg_len: int, mp: dict[str, Any], st: dict[str, Any]
               ) -> list[int]:
    """The input frame the unit sees for ``cfg_len`` beats of ``image`` (one frame)."""
    frames = unit_frames(image, cfg_len, mp, st)
    return frames[0] if frames else []


def kernel_output(unit_out: list[int] | list[list[int]], mp: dict[str, Any],
                  st: dict[str, Any]) -> bytes:
    """The unit's output frame(s) as the kernel's output stream: each frame re-cut into
    read beats on its own (a frame's partial last beat is zero-filled)."""
    frames = unit_out if unit_out and isinstance(unit_out[0], list) else [unit_out]
    return b"".join(b"".join(to_bytes(recut(list(f), st["OUT_W"], mp["BEAT_W"]),
                                      mp["BEAT_W"])) for f in frames)


def run(image: bytes, cfg_len: int, unit_out: list[int] | list[list[int]],
        mp: dict[str, Any], st: dict[str, Any], base: int = 0, frame_beats: int = 0
        ) -> tuple[list[tuple[int, int]], list[list[int]] | list[int], bytes]:
    """(requests, the unit's input frame(s), the kernel's output stream) for one job whose
    unit answers ``unit_out`` (one list per frame when ``frame_beats`` is set)."""
    check_widths(mp, st)
    requests, _ = mp_passthrough.run(image, cfg_len, mp, base)
    frames = unit_frames(image, cfg_len, mp, st, frame_beats)
    unit_in = frames if frame_beats else (frames[0] if frames else [])
    return requests, unit_in, kernel_output(unit_out, mp, st)


def source(cycles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Golden model of ``rtl/st_source.sv``, cycle by cycle. Each input cycle has ``start``,
    ``b_valid``, ``g_ready`` and ``tbl_data`` (what the side table returns this cycle);
    each output, as the hardware shows it before the edge: ``g_valid``, ``b_ready``,
    ``tbl_addr`` and ``frame_beats``. After start the source asks for word ``TBL_FRAME``,
    then ``TBL_PATTERN`` (the table answers a cycle later); then a new offer may start only
    where bit 0 of the pattern, rotated right every cycle, is set (pattern 0: always), and
    an offer not taken stays open."""
    from .config import FIXED

    state, frame, pat, held = "idle", 0, 0, False
    out = []
    for ev in cycles:
        opn = state == "run" and (held or bool(pat & 1) or pat == 0)
        g_valid = bool(ev.get("b_valid")) and opn
        out.append({"g_valid": g_valid, "b_ready": bool(ev.get("g_ready")) and opn,
                    "frame_beats": frame,
                    "tbl_addr": FIXED["TBL_PATTERN"] if state == "frame" else FIXED["TBL_FRAME"]})
        held = g_valid and not ev.get("g_ready")
        if ev.get("start"):
            state = "frame"
        elif state == "frame":
            frame, state = int(ev.get("tbl_data", 0)), "pattern"
        elif state == "pattern":
            pat, state = int(ev.get("tbl_data", 0)) & 0xFFFFFFFF, "run"
        elif state == "run":
            pat = (pat >> 1) | ((pat & 1) << 31)
    return out
