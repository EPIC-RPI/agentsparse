"""DRAM device model of one channel, with a timing checker (simulation only, never
synthesised).

The model holds per-bank state (closed, or open with a row; a bank is "activating" while
RCD has not elapsed and "precharging" while RP has not), stores data per (bank, row,
column), and accepts the commands ACT, PRE, PREA (all banks), REF (all banks), RD and WR.
Every command is checked against the timing set before it takes effect; a violation
raises :class:`TimingViolation`, which fails the cocotb test that drives the model.

Checked constraints, with the scope each applies at (the table follows Ramulator 2.1's
HBM2 constraint list, ``python/ramulator/dram/hbm2.py:60-118``, read only; this is our own
code):

- bank: ACT->RD/WR ``RCD``, ACT->ACT ``RC``, ACT->PRE ``RAS``, PRE->ACT ``RP``,
  RD->PRE ``RTP``, end of write data->PRE ``WR``; ACT needs the bank closed, RD/WR and a
  bank's PRE need it open (a PRE to a closed bank is a legal no-op and is counted);
- bank group: RD->RD and WR->WR ``CCD_L``, ACT->ACT ``RRD_L``, end of write data->RD
  ``WTR_L``;
- channel: RD->RD ``CCD_S`` (and the data bus: ``CCD_S >= BL``), ACT->ACT ``RRD_S``, at
  most four ACTs in any ``FAW`` window, end of write data->RD ``WTR_S``, RD->WR
  ``CL + BL + 2 - CWL``, REF->ACT/REF ``RFC``; REF needs every bank closed with ``RP``
  and ``RC`` elapsed;
- refresh interval: after cycle ``c`` at least ``c // REFI - postpone`` REFs must have
  issued (``postpone`` refreshes may be owed at once; JEDEC allows postponing some);
- command bus: per cycle one row command (ACT/PRE/PREA/REF) and one column command
  (RD/WR) when the set has two buses (``dual_cmd``, HBM), else one command in all.

Read data: a RD in cycle ``c`` returns its transaction ``CL + BL`` cycles later, as one beat
(Ramulator's ``read_latency = nCL + nBL``, ``python/ramulator/dram/spec.py:81``).

Not modelled: tFAW variants per page size beyond the set's value, per-bank refresh,
power-down, ZQ, ECC, the PHY's own latency. Writes are modelled for the checker and the
backdoor; the controller in this harness issues reads only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from . import addr_map
from .timing import TimingSet

NEVER = -(10**9)  # "no such command yet": every constraint against it is met
ROW_CMDS = ("ACT", "PRE", "PREA", "REF")
COL_CMDS = ("RD", "WR")


class TimingViolation(AssertionError):
    """A command broke a timing constraint or the protocol (the test fails)."""


@dataclass
class Bank:
    open: bool = False
    row: int = 0
    t_act: int = NEVER
    t_pre: int = NEVER
    t_rd: int = NEVER
    t_wr_end: int = NEVER  # first cycle after the last write's data


@dataclass
class Dram:
    ts: TimingSet
    p: dict[str, Any]  # the controller parameters (geometry, address map)
    refresh_required: bool = True
    postpone: int = 1
    banks: list[Bank] = field(default_factory=list)
    data: dict[tuple[int, int, int], bytes] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        g = self.ts.geometry
        self.nba = g["banks_per_group"]
        self.banks = [Bank() for _ in range(self.ts.banks)]
        self.t_act_bg = [NEVER] * g["bankgroups"]
        self.t_rd_bg = [NEVER] * g["bankgroups"]
        self.t_wr_bg = [NEVER] * g["bankgroups"]
        self.t_wrc_bg = [NEVER] * g["bankgroups"]  # last WR command per bank group
        self.t_wrc_any = NEVER
        self.t_act_any = self.t_rd_any = self.t_wr_any = self.t_ref = NEVER
        self.acts: deque[int] = deque(maxlen=4)
        self.refs = 0
        self.pending: deque[tuple[int, bytes]] = deque()  # (due cycle, data) in RD order
        self.counts = {c: 0 for c in (*ROW_CMDS, *COL_CMDS, "PRE_closed", "RD_unwritten")}
        self.bus_cycle = NEVER
        self.bus_row = self.bus_col = False

    # -- helpers ----------------------------------------------------------------------------

    def _need(self, ok: bool, cycle: int, cmd: str, what: str) -> None:
        if not ok:
            raise TimingViolation(f"cycle {cycle}: {cmd}: {what}")

    def _since(self, cycle: int, t: int, n: str, cmd: str, what: str, extra: int = 0) -> None:
        need = self.ts.ck[n] + extra if n else extra
        self._need(cycle - t >= need, cycle, cmd,
                   f"{n or what} = {need} not met ({what} at cycle {t}, {cycle - t} ago)")

    def _bus(self, cycle: int, kind: str) -> None:
        if cycle != self.bus_cycle:
            self.bus_cycle, self.bus_row, self.bus_col = cycle, False, False
        if kind == "row":
            self._need(not self.bus_row, cycle, "bus", "two row commands in one cycle")
            self.bus_row = True
        else:
            self._need(not self.bus_col, cycle, "bus", "two column commands in one cycle")
            self.bus_col = True
        if not self.ts.dual_cmd:
            self._need(not (self.bus_row and self.bus_col), cycle, "bus",
                       "row and column command in one cycle on a single command bus")

    def _bank(self, bank: int) -> tuple[Bank, int]:
        if not 0 <= bank < len(self.banks):
            raise TimingViolation(f"bank {bank} out of range")
        return self.banks[bank], bank // self.nba

    # -- commands ---------------------------------------------------------------------------

    def act(self, cycle: int, bank: int, row: int) -> None:
        b, bg = self._bank(bank)
        self._bus(cycle, "row")
        c = f"ACT b{bank} r{row}"
        self._need(not b.open, cycle, c, f"bank already open (row {b.row})")
        self._since(cycle, b.t_pre, "RP", c, "PRE")
        self._since(cycle, b.t_act, "RC", c, "ACT same bank")
        self._since(cycle, self.t_act_any, "RRD_S", c, "ACT")
        self._since(cycle, self.t_act_bg[bg], "RRD_L", c, "ACT same bank group")
        if len(self.acts) == 4:
            self._since(cycle, self.acts[0], "FAW", c, "fourth-last ACT")
        self._since(cycle, self.t_ref, "RFC", c, "REF")
        b.open, b.row, b.t_act = True, row, cycle
        self.t_act_any = self.t_act_bg[bg] = cycle
        self.acts.append(cycle)
        self.counts["ACT"] += 1

    def _pre_one(self, cycle: int, bank: int, c: str) -> None:
        b, _ = self._bank(bank)
        if not b.open:
            return
        self._since(cycle, b.t_act, "RAS", c, f"ACT b{bank}")
        self._since(cycle, b.t_rd, "RTP", c, f"RD b{bank}")
        self._since(cycle, b.t_wr_end, "WR", c, f"end of write data b{bank}")
        b.open, b.t_pre = False, cycle

    def pre(self, cycle: int, bank: int) -> None:
        self._bus(cycle, "row")
        b, _ = self._bank(bank)
        if not b.open:
            self.counts["PRE_closed"] += 1
        self._pre_one(cycle, bank, f"PRE b{bank}")
        self.counts["PRE"] += 1

    def prea(self, cycle: int) -> None:
        self._bus(cycle, "row")
        for k in range(len(self.banks)):
            self._pre_one(cycle, k, "PREA")
        self.counts["PREA"] += 1

    def ref(self, cycle: int) -> None:
        self._bus(cycle, "row")
        for k, b in enumerate(self.banks):
            self._need(not b.open, cycle, "REF", f"bank {k} open")
            self._since(cycle, b.t_pre, "RP", "REF", f"PRE b{k}")
            self._since(cycle, b.t_act, "RC", "REF", f"ACT b{k}")
        self._since(cycle, self.t_ref, "RFC", "REF", "REF")
        self.t_ref = cycle
        self.refs += 1
        self.counts["REF"] += 1

    def rd(self, cycle: int, bank: int, col: int) -> None:
        b, bg = self._bank(bank)
        self._bus(cycle, "col")
        c = f"RD b{bank} c{col}"
        self._need(b.open, cycle, c, "bank closed")
        self._since(cycle, b.t_act, "RCD", c, "ACT")
        self._since(cycle, self.t_rd_any, "CCD_S", c, "RD")
        self._since(cycle, self.t_rd_bg[bg], "CCD_L", c, "RD same bank group")
        self._since(cycle, self.t_wr_any, "WTR_S", c, "end of write data")
        self._since(cycle, self.t_wr_bg[bg], "WTR_L", c, "end of write data same group")
        b.t_rd = self.t_rd_any = self.t_rd_bg[bg] = cycle
        key = (bank, b.row, col)
        if key not in self.data:
            self.counts["RD_unwritten"] += 1
        beat = self.data.get(key, bytes(self.ts.geometry["tx_bytes"]))
        self.pending.append((cycle + self.ts.ck["CL"] + self.ts.ck["BL"], beat))
        self.counts["RD"] += 1

    def wr(self, cycle: int, bank: int, col: int, data: bytes) -> None:
        b, bg = self._bank(bank)
        self._bus(cycle, "col")
        c = f"WR b{bank} c{col}"
        k = self.ts.ck
        self._need(b.open, cycle, c, "bank closed")
        self._since(cycle, b.t_act, "RCD", c, "ACT")
        self._since(cycle, self.t_wrc_any, "CCD_S", c, "WR")
        self._since(cycle, self.t_wrc_bg[bg], "CCD_L", c, "WR same bank group")
        self._since(cycle, self.t_rd_any, "", c, "RD (RD->WR turnaround)",
                    k["CL"] + k["BL"] + 2 - k["CWL"])
        end = cycle + k["CWL"] + k["BL"]  # first cycle after the write data
        b.t_wr_end = self.t_wr_any = self.t_wr_bg[bg] = end
        self.t_wrc_any = self.t_wrc_bg[bg] = cycle
        self.data[(bank, b.row, col)] = bytes(data)
        self.counts["WR"] += 1

    # -- per cycle --------------------------------------------------------------------------

    def tick(self, cycle: int) -> bytes | None:
        """End of ``cycle``: check the refresh interval; return the read beat due in this
        cycle, if any (reads return in RD order, ``CL + BL`` after their command)."""
        if self.refresh_required:
            owed = cycle // self.ts.ck["REFI"] - self.refs
            self._need(owed <= self.postpone, cycle, "refresh",
                       f"{owed} refreshes owed (REFI {self.ts.ck['REFI']}, at most "
                       f"{self.postpone} may be postponed)")
        if self.pending and self.pending[0][0] == cycle:
            return self.pending.popleft()[1]
        if self.pending and self.pending[0][0] < cycle:
            raise TimingViolation(f"cycle {cycle}: read data missed its cycle")
        return None

    # -- backdoor ---------------------------------------------------------------------------

    def load(self, base: int, image: bytes) -> None:
        """Place ``image`` at byte address ``base`` (transaction aligned), through the
        controller's address map."""
        tx = self.ts.geometry["tx_bytes"]
        if base % tx or len(image) % tx:
            raise ValueError("the image must be whole, aligned transactions")
        for off in range(0, len(image), tx):
            f = addr_map.decode(base + off, self.p)
            self.data[(f.bank(self.p), f.row, f.col)] = image[off:off + tx]

    def read_back(self, addr: int) -> bytes:
        f = addr_map.decode(addr, self.p)
        return self.data.get((f.bank(self.p), f.row, f.col),
                             bytes(self.ts.geometry["tx_bytes"]))
