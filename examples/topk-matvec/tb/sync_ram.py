"""Behavioural synchronous read port shared by the testbenches (not a testbench itself).

The unit drives an enable and an address in cycle t; the word appears on the data input
in cycle t+1, as `asp_ram_sdp`'s read port does. Outside a read the data input carries a
random poison word, so a design that uses data it did not ask for fails the comparison.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from cocotb.triggers import FallingEdge, RisingEdge


class SyncRam:
    def __init__(self, dut, en: str, addr: str, data: str, word: Callable[[int], int],
                 width: int, seed: int = 99) -> None:
        self.en, self.addr, self.data = getattr(dut, en), getattr(dut, addr), getattr(dut, data)
        self.clk = dut.clk
        self.word, self.width = word, width
        self.reads: list[int] = []
        self.rng = np.random.default_rng(seed)

    def poison(self) -> int:
        return int.from_bytes(self.rng.bytes((self.width + 7) // 8), "little") & (
            (1 << self.width) - 1)

    async def run(self) -> None:
        self.data.value = self.poison()
        while True:
            await FallingEdge(self.clk)
            pending = int(self.addr.value) if int(self.en.value) else None
            await RisingEdge(self.clk)
            if pending is None:
                self.data.value = self.poison()
            else:
                self.reads.append(pending)
                self.data.value = self.word(pending)
