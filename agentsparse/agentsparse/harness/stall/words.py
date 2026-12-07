"""Stream files of the stall check: one hexadecimal word a line (an optional ``0x``; blank
lines and lines starting with ``#`` or ``//`` are skipped), the whole port word (a TAPA
stream's end-of-transaction bit is its top bit). Read and checked against the stream's
width here, and written back normalised for the bench's ``$readmemh``."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .ports import StallError


def read(path: Path, width: int, what: str) -> list[int]:
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise StallError(f"{what}: cannot read {path}: {exc}") from exc
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith(("#", "//")):
            continue
        s = s[2:] if s.lower().startswith("0x") else s
        try:
            v = int(s.replace("_", ""), 16)
        except ValueError:
            raise StallError(f"{what}: {path}:{n}: {line.strip()!r} is not a hex word") from None
        if v >> width:
            raise StallError(f"{what}: {path}:{n}: {s} does not fit {width} bits")
        out.append(v)
    return out


def write(path: Path, words: list[int], width: int) -> None:
    digits = max(1, (width + 3) // 4)
    Path(path).write_text("".join(f"{w:0{digits}x}\n" for w in words))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
