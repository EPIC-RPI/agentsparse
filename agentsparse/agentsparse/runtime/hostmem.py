"""Host-memory stand-in for card memory (``golden``, ``sim`` and ``fastsim`` backends):
buffers are host arrays at addresses laid out as on the card (channel ``c`` from
``c * 256 MiB``, 4 KiB aligned), so a simulated unit sees the same kind of addresses as on
the card.

The arena allocates first fit, lowest address first, per channel, and takes memory back:
:meth:`HostArena.free` returns a buffer's range (coalesced with its free neighbours), so a
tensor freed, dropped or left in a closed session no longer holds its channel (before
2026-11-23 the arena only bumped a pointer: a run of 72 sessions of 16k-token frames
filled channel 5 and died after its time was spent). Placement is deterministic: the same
sequence of allocations and frees gives the same addresses, so a call's simulated timing
(the HBM model's banks depend on addresses) no longer depends on how many sessions ran
before it in the process.

:meth:`HostArena.fits` answers whether a set of allocations would fit now, without making
them (``Session.check_fit`` and ``runtime.check_fit`` use it to refuse a plan before it
runs).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from agentsparse.harness.operator import memory_plan as mplan

from .session import Buffer, check_channel

CHANNEL_BYTES = mplan.HBM_PC_BYTES  # one HBM pseudo-channel on the U280
ALIGN = 4096


def aligned(nbytes: int) -> int:
    """The bytes an allocation of ``nbytes`` takes (whole 4 KiB, at least one)."""
    return max(ALIGN, -(-int(nbytes) // ALIGN) * ALIGN)


class _Channel:
    """One channel's free ranges (sorted, coalesced) and live allocations."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.free: list[list[int]] = [[0, capacity]]  # [offset, size], ascending offsets
        self.live: dict[int, int] = {}  # offset -> size

    def take(self, size: int) -> int | None:
        for i, (off, n) in enumerate(self.free):
            if n >= size:
                if n == size:
                    del self.free[i]
                else:
                    self.free[i] = [off + size, n - size]
                self.live[off] = size
                return off
        return None

    def give(self, off: int) -> None:
        size = self.live.pop(off)
        i = 0
        while i < len(self.free) and self.free[i][0] < off:
            i += 1
        self.free.insert(i, [off, size])
        if i + 1 < len(self.free) and off + size == self.free[i + 1][0]:  # next
            self.free[i][1] += self.free.pop(i + 1)[1]
        if i > 0 and self.free[i - 1][0] + self.free[i - 1][1] == off:  # previous
            self.free[i - 1][1] += self.free.pop(i)[1]

    @property
    def in_use(self) -> int:
        return sum(self.live.values())

    @property
    def largest(self) -> int:
        return max((n for _, n in self.free), default=0)

    def high_water(self) -> int:
        return max((o + n for o, n in self.live.items()), default=0)


class _Marks(dict):
    """``arena.next``, kept for callers of the bump allocator (channel -> end of the
    highest live allocation); ``clear()`` resets the arena (:meth:`HostArena.reset`)."""

    def __init__(self, arena: HostArena) -> None:
        super().__init__()
        self._arena = arena

    def clear(self) -> None:
        self._arena.reset()


class HostArena:
    def __init__(self, capacity: int = CHANNEL_BYTES) -> None:
        self.capacity = capacity
        self._ch: dict[int, _Channel] = {}
        self._gen = 0  # bumped by reset(): buffers of an earlier generation free as no-ops

    def _chan(self, channel: int) -> _Channel:
        c = self._ch.get(int(channel))
        if c is None:
            c = self._ch[int(channel)] = _Channel(self.channel_capacity(channel))
        return c

    def channel_capacity(self, channel: int) -> int:
        """An HBM channel holds ``capacity``; a DDR bank (channel 32, 33:
        ``harness/operator/memory_plan.py``) its own 16 GiB."""
        return mplan.DDR_BYTES if mplan.is_ddr(channel) else self.capacity

    def base(self, channel: int) -> int:
        """Address of a channel's first byte: HBM c at ``c * capacity`` (as on the card),
        DDR banks above the HBM window (``memory_plan.sim_base``)."""
        return mplan.sim_base(channel) if mplan.is_ddr(channel) else int(channel) * self.capacity

    def alloc(self, nbytes: int, channel: int) -> Buffer:
        channel = check_channel(channel)  # refused as on every backend (no negative or
        size = aligned(nbytes)            # aliased addresses)
        ch = self._chan(channel)
        off = ch.take(size)
        if off is None:
            raise MemoryError(
                f"channel {channel} is full ({ch.capacity >> 20} MiB): {size} bytes asked, "
                f"{ch.in_use} in use in {len(ch.live)} buffers, largest free range "
                f"{ch.largest} (free tensors you no longer need, or close sessions)")
        return Buffer(address=self.base(channel) + off, channel=int(channel),
                      nbytes=size, host=np.zeros(size, dtype=np.uint8),
                      handle=("host", id(self), self._gen))

    def free(self, buf: Buffer) -> None:
        """Return ``buf``'s range to its channel. A buffer this arena did not allocate (or
        allocated before :meth:`reset`) is ignored; one of its own freed twice raises."""
        if buf.handle != ("host", id(self), self._gen):
            return  # not this arena's (a test double), or from before a reset()
        ch = self._ch.get(buf.channel)
        off = buf.address - self.base(buf.channel)
        if ch is None or off not in ch.live:
            raise ValueError(f"buffer at {buf.address:#x} (channel {buf.channel}) is not a "
                             "live buffer of this arena (freed twice?)")
        ch.give(off)
        buf.host = np.zeros(0, dtype=np.uint8)  # drop the host bytes now

    def fits(self, sizes: Mapping[int, Iterable[int]], release: Iterable[Buffer] = ()
             ) -> list[str]:
        """Why the allocations ``{channel: [nbytes, ...]}`` would not all fit now, once the
        buffers ``release`` are given back (first fit, in the order given; nothing is
        allocated or freed); empty when they would."""
        gone: dict[int, list[int]] = {}
        for buf in release:
            if buf.handle == ("host", id(self), self._gen):
                gone.setdefault(buf.channel, []).append(buf.address - self.base(buf.channel))
        out = []
        for channel, wanted in sizes.items():
            wanted = [aligned(n) for n in wanted]
            c = self._chan(channel)
            trial = _Channel(c.capacity)
            trial.free = [list(r) for r in c.free]
            trial.live = dict(c.live)
            for off in gone.get(int(channel), []):
                if off in trial.live:
                    trial.give(off)
            for n in wanted:
                if trial.take(n) is None:
                    out.append(f"channel {channel}: {sum(wanted)} bytes needed in "
                               f"{len(wanted)} buffers, {c.capacity - trial.in_use} free once "
                               f"the released ones are back (largest range {trial.largest}) "
                               f"of {c.capacity >> 20} MiB")
                    break
        return out

    def in_use(self, channel: int | None = None) -> int:
        if channel is None:
            return sum(c.in_use for c in self._ch.values())
        c = self._ch.get(int(channel))
        return c.in_use if c else 0

    def live(self) -> int:
        """Buffers allocated and not freed (all channels)."""
        return sum(len(c.live) for c in self._ch.values())

    @property
    def next(self) -> _Marks:
        m = _Marks(self)
        m.update({k: c.high_water() for k, c in self._ch.items()})
        return m

    def reset(self) -> None:
        """Forget every allocation (tests: the same addresses for two backends). Buffers
        still live keep their bytes but their addresses may be handed out again; freeing
        one later does nothing."""
        self._ch.clear()
        self._gen += 1


SHARED = HostArena()  # one arena per process: tensors of golden/sim sessions never overlap
