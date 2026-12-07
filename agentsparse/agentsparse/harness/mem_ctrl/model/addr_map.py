"""Golden model of ``rtl/mc_addr_map.sv``: a byte address inside one channel to its bank
group, bank, row and column (the field positions come from ``config.field_lsbs``).

Design follows the address mappers of Ramulator 2.1 (``IAddrMapper``, for example
``controller/addr_mapper/impl/ro_ba_ra_co_ch.cpp``: fixed bit slices, no hashing) with the
U280's deployed map as data (HBMxci ``USER_MC0_ADDR_BIT``)."""

from __future__ import annotations

from typing import Any, NamedTuple


class Fields(NamedTuple):
    bg: int  # bank group
    ba: int  # bank inside its group
    row: int
    col: int  # transaction inside the row

    def bank(self, p: dict[str, Any]) -> int:
        """Flat bank index ``bg * NBA + ba`` (the order of the per-bank arrays)."""
        return self.bg * p["NBA"] + self.ba


def _bits(x: int, lsb: int, width: int) -> int:
    return (x >> lsb) & ((1 << width) - 1)


def decode(addr: int, p: dict[str, Any]) -> Fields:
    """Fields of byte address ``addr`` (bits above the channel's ``DEV_AW`` are ignored)."""
    a = addr & ((1 << p["DEV_AW"]) - 1)
    lo = _bits(a, p["BG_LO_LSB"], 1)
    hi = _bits(a, p["BG_HI_LSB"], p["BG_W"] - 1)
    return Fields(bg=(hi << 1) | lo, ba=_bits(a, p["BA_LSB"], p["BA_W"]),
                  row=_bits(a, p["ROW_LSB"], p["ROW_W"]),
                  col=_bits(a, p["COL_LSB"], p["COL_W"]))


def encode(f: Fields, p: dict[str, Any]) -> int:
    """The transaction-aligned byte address of ``f`` (inverse of :func:`decode`)."""
    return ((f.bg & 1) << p["BG_LO_LSB"] | (f.bg >> 1) << p["BG_HI_LSB"]
            | f.ba << p["BA_LSB"] | f.row << p["ROW_LSB"] | f.col << p["COL_LSB"])
