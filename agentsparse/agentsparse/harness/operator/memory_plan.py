"""Which memory each AXI master of the operator kernel reaches: an HBM pseudo-channel, a
range of them, or a DDR bank of the U280, chosen at link time (``asp deploy build
--bind PORT=MEM``) and known to the runtime and the simulators afterwards.

    plan = memory_plan.plan(spec, {"e1": "DDR[0]", "res": "HBM[4:7]"}, p)
    plan.binding("e1")   -> "DDR[0]"     plan.channels("res") -> [4, 5, 6, 7]

Ports: ``in``, ``res``, ``out`` (the shell's masters; default ``HBM[HBM_RANGE]``, as
every earlier kernel) and an engine array's ``e<k>`` (default ``HBM[8 + k]``, or
``--engine-pcs``). Memories: ``HBM[c]`` (c = 0..31, 256 MiB each), ``HBM[a:b]`` (a range:
the platform's switch routes each request to the channel of its address) and ``DDR[0]``,
``DDR[1]`` (16 GiB each; the xclbin's memory topology names them ``bank0``, ``bank1``).

Channels: the runtime places a tensor by channel number. HBM pseudo-channel c is channel
c; DDR bank i is channel ``DDR_CHANNEL + i`` (32, 33: the memory indices the platform's
topology gives them). The host stand-in (``runtime/hostmem.py``) lays DDR channels out
above the HBM window, each with its own capacity.

The checks (:func:`plan`): every port and memory known; an engine's master on one bank
(a range would let two engines share a channel without anyone seeing it), no two engines
on one HBM pseudo-channel (a DDR bank may serve several, at most 15, the platform's
limit: its controller arbitrates), no engine on an HBM channel inside a shell master's
range; :meth:`Plan.fits`
compares a set of per-port byte needs with what each bound memory holds.

The DDR read model (:data:`DDR_U280`) is fitted on the card's DDR probe (one master per
bank); a DDR-bound master in fastsim and cocotb is simulated with it. Masters bound to one
bank share it (:data:`DDR_SHARE`, :func:`share_model`, ``hwtools/sim.py::SharedBank``),
each bank with its own constants; the two banks are independent (CALIBRATION.md section 4
says what the card does and does not show of that).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agentsparse.memplan.card import CardError as _CardError
from agentsparse.memplan.card import load as _load_card

# The card's memories, from its one data file (memplan/data/u280.toml, each number with its
# source): 32 HBM pseudo-channels of 256 MiB, 2 DDR banks of 16 GiB, at most 15 masters on
# a DDR bank, the names the xclbin memory topology gives the DDR banks.
_U280 = _load_card("u280")
_HBM, _DDR = _U280.memory("HBM"), _U280.memory("DDR")
if not _DDR.max_masters:
    raise _CardError(f"card data {_U280.path}: DDR has no max_masters (the operator kernel's "
                     "memory plan needs the platform's limit of masters per DDR bank)")
HBM_CHANNELS = _HBM.count
HBM_PC_BYTES = _HBM.capacity
DDR_CHANNEL = HBM_CHANNELS  # channel of DDR[0] (33: DDR[1]): the topology's memory index
DDR_BANKS = _DDR.count
DDR_BYTES = _DDR.capacity  # one U280 DDR4 bank
DDR_TOPOLOGY_TAG = {i: _DDR.tag(i) for i in range(DDR_BANKS)}  # the xclbin topology's names
DDR_MAX_MASTERS = _DDR.max_masters  # the platform's limit per DDR bank (maxMasters 15)
SHELL_PORTS = ("in", "res", "out")

# A DDR4 bank behind the platform's memory subsystem, as a read model for fastsim/cocotb
# (hwtools/sim.py::AxiReadMemory parameters), fitted on the card (probe32, op_rd_probe,
# 2026-11-24; the sweep's results are not published): one 256-bit master alone on a bank at
# 300 MHz read 1.000 / 1.000 / 0.931 / 0.226 beats per active cycle with 16-beat
# sequential, 512 B scattered, 4-beat and 1-beat bursts, at most 19 bursts in flight. The
# model with latency 76 and 19 outstanding gives 0.997 / 0.997 / 0.872 / 0.230 (mean error
# 2.2 %; the 4-beat point is 6 % low). This is one master's model; several masters on one
# bank share it through DDR_SHARE below.
DDR_U280: dict[str, Any] = {
    "beat_bytes": 32,
    "latency": 76,
    "jitter": 8,
    "max_outstanding": 19,
    "max_burst_beats": 16,
    "calibration": {"source": "probe32 card sweep 2026-11-24 (64 MiB per master; "
                    "fit not published): one master per bank, 16-beat 1.000, 4-beat "
                    "0.931, 1-beat 0.226 beats per active cycle; model 0.997 / 0.872 / 0.230"},
}

# Several masters bound to one DDR bank share it (hwtools/sim.py::SharedBank, in fastsim
# and cocotb): each burst holds the bank `beat` cycles per beat, plus, when the bank last
# served another master, min(`switch`, `turn_beat` x beats) cycles, and `floor` cycles at
# least. Fitted on the card (probe32, 2026-11-24, two op_rd_probe readers on one bank,
# beats per active cycle per reader with 16-, 4- and 1-beat sequential bursts; 512 B
# scattered pages held out; CALIBRATION.md section 4). DDR[0]: two readers alone on it,
# 0.910 (mean of 0.938 / 0.882) / 0.309 / 0.135; three constants on three points. DDR[1]:
# its own constants, fitted on its two readers measured with DDR[0]'s two loaded at once
# (0.568 / 0.311 / 0.084; DDR[1]'s pair alone was never measured), the banks independent
# in the model, as DDR[0]'s pair was unchanged by DDR[1]'s load on the card (0.875 / 0.938
# beside it, 0.882 / 0.938 alone). A master alone on a bank never gets one (DDR_U280 alone).
DDR_SHARE: dict[str, Any] = {
    "beat": 0.194,
    "switch": 5.69,
    "turn_beat": 3.48,
    "floor": 0.0,
    "banks": {"DDR[1]": {"beat": 0.655, "switch": 3.8, "turn_beat": None, "floor": 5.95}},
    "calibration": {"source": "probe32 card sweep 2026-11-24 (64 MiB per master, "
                    "ddr0_two and ddr_all4 rows); fit not published "
                    "(an earlier two-constant fit left out the 1-beat point)"},
}


def share_model(channel: int) -> tuple[float, float, float, float]:
    """``(beat, switch, turn_beat, floor)`` of the shared-bank model of DDR channel
    ``channel`` (``hwtools/sim.py::SharedBank``): :data:`DDR_SHARE`, with the bank's own
    constants from ``DDR_SHARE["banks"]`` where it has them."""
    from agentsparse.hwtools.sim import SharedBank

    m = {**DDR_SHARE, **(DDR_SHARE.get("banks") or {}).get(name_of(channel), {})}
    cap = m.get("turn_beat")
    return (float(m["beat"]), float(m["switch"]),
            float(SharedBank.NO_CAP if cap is None else cap), float(m.get("floor") or 0.0))


_MEM = re.compile(r"^(HBM)\[(\d+)(?::(\d+))?\]$|^(DDR)\[(\d+)\]$")


def parse(mem: str) -> list[int]:
    """The channels a memory name covers (``HBM[3]`` -> [3], ``HBM[0:7]`` -> 0..7,
    ``DDR[1]`` -> [33]); raises on anything else."""
    m = _MEM.match(str(mem).strip())
    ddr = [f"DDR[{i}]" for i in range(DDR_BANKS)]
    if not m:
        raise ValueError(f"memory {mem!r}: HBM[c], HBM[a:b] (c 0..{HBM_CHANNELS - 1}) or "
                         f"{', '.join(ddr)}")
    if m.group(4):
        i = int(m.group(5))
        if not 0 <= i < DDR_BANKS:
            raise ValueError(f"memory {mem!r}: the U280 has {' and '.join(ddr)}")
        return [DDR_CHANNEL + i]
    lo = int(m.group(2))
    hi = int(m.group(3)) if m.group(3) is not None else lo
    if not 0 <= lo <= hi < HBM_CHANNELS:
        raise ValueError(f"memory {mem!r}: HBM pseudo-channels are 0..{HBM_CHANNELS - 1}, "
                         "a <= b")
    return list(range(lo, hi + 1))


def name_of(channel: int) -> str:
    """The link configuration's name of one channel (``HBM[9]``, ``DDR[0]``)."""
    c = int(channel)
    if 0 <= c < HBM_CHANNELS:
        return f"HBM[{c}]"
    if DDR_CHANNEL <= c < DDR_CHANNEL + DDR_BANKS:
        return f"DDR[{c - DDR_CHANNEL}]"
    ddr = ", ".join(str(DDR_CHANNEL + i) for i in range(DDR_BANKS))
    raise ValueError(f"channel {c}: 0..{HBM_CHANNELS - 1} (HBM) or {ddr} (DDR)")


def is_ddr(channel: int) -> bool:
    return DDR_CHANNEL <= int(channel) < DDR_CHANNEL + DDR_BANKS


def capacity(channel: int) -> int:
    """Bytes one channel holds (HBM pseudo-channel 256 MiB, DDR bank 16 GiB)."""
    name_of(channel)  # checks it
    return DDR_BYTES if is_ddr(channel) else HBM_PC_BYTES


def topology_tag(channel: int) -> str:
    """The xclbin memory topology's tag of a channel (``HBM[9]``, ``bank0``)."""
    c = int(channel)
    return DDR_TOPOLOGY_TAG[c - DDR_CHANNEL] if is_ddr(c) else name_of(c)


def kind(channel: int) -> str:
    return "ddr" if is_ddr(channel) else "hbm"


DDR_SIM_BASE = 64 << 30  # host stand-in: DDR[i] at 64 GiB + i x 16 GiB, above the HBM window


def sim_base(channel: int) -> int:
    """Where a channel starts in the host stand-in's address layout (HBM c at c x 256 MiB,
    as on the card; DDR banks above). On the card the bitstream's topology decides."""
    c = int(channel)
    name_of(c)
    return DDR_SIM_BASE + (c - DDR_CHANNEL) * DDR_BYTES if is_ddr(c) else c * HBM_PC_BYTES


def sim_channel(address: int) -> int:
    """The channel of a host stand-in address (:func:`sim_base`'s inverse)."""
    a = int(address)
    if a >= DDR_SIM_BASE:
        return DDR_CHANNEL + (a - DDR_SIM_BASE) // DDR_BYTES
    return a // HBM_PC_BYTES


def outside(address: int) -> str | None:
    """For messages: ``"past the end of HBM[31]"`` (or of the last DDR bank) when a host
    stand-in address lies in no channel's window, else None. :func:`sim_channel` still
    gives such an address a channel number (32 for one between the HBM window and DDR)."""
    a = int(address)
    if HBM_CHANNELS * HBM_PC_BYTES <= a < DDR_SIM_BASE:
        return f"past the end of HBM[{HBM_CHANNELS - 1}]"
    if a >= DDR_SIM_BASE + DDR_BANKS * DDR_BYTES:
        return f"past the end of DDR[{DDR_BANKS - 1}]"
    return None


@dataclass
class Plan:
    """Every master's memory: ``mem[port]`` its link-configuration name (``HBM[0:7]``,
    ``DDR[0]``); ``changed`` the ports bound away from their default."""

    mem: dict[str, str]
    changed: list[str] = field(default_factory=list)

    def binding(self, port: str) -> str:
        return self.mem[port]

    def channels(self, port: str) -> list[int]:
        return parse(self.mem[port])

    def kinds(self) -> dict[str, str]:
        """``{port: "hbm" | "ddr"}``: which read model a simulator gives each master."""
        return {port: kind(self.channels(port)[0]) for port in self.mem}

    def fits(self, need: dict[str, int]) -> list[str]:
        """Why per-port byte needs ``{port: bytes}`` would not fit their bound memories
        (several ports on one memory add up; a range holds the sum of its channels)."""
        per: dict[str, int] = {}
        for port, n in need.items():
            per[self.mem[port]] = per.get(self.mem[port], 0) + int(n)
        out = []
        for mem, n in sorted(per.items()):
            cap = sum(capacity(c) for c in parse(mem))
            if n > cap:
                users = sorted(p for p in need if self.mem[p] == mem)
                out.append(f"{mem} holds {cap >> 20} MiB, {users} need {n >> 20} MiB")
        return out

    def to_json(self) -> dict[str, str]:
        """``build.json``'s ``"memory"``: the ports bound away from their default only."""
        return {port: self.mem[port] for port in self.changed}


def default_shell(p: dict[str, Any]) -> str:
    lo, hi = p["HBM_RANGE"]
    return f"HBM[{lo}:{hi}]"


def plan(spec: Any, bind: dict[str, str] | None, p: dict[str, Any]) -> Plan:
    """The kernel's memory plan: the shell's three masters on ``HBM_RANGE`` and engine k
    on ``spec.pcs[k]`` unless ``bind`` says otherwise; checked (module docstring)."""
    bind = {str(k).strip(): str(v).strip() for k, v in (bind or {}).items()}
    eng_ports = [f"e{k}" for k in range(spec.n)] if spec is not None else []
    bad = sorted(set(bind) - set(SHELL_PORTS) - set(eng_ports))
    if bad:
        raise ValueError(f"--bind: unknown port(s) {bad}; this kernel's masters are "
                         f"{[*SHELL_PORTS, *eng_ports]}")
    mem: dict[str, str] = {}
    for port in SHELL_PORTS:
        mem[port] = bind.get(port, default_shell(p))
        parse(mem[port])
    for k, port in enumerate(eng_ports):
        mem[port] = bind.get(port, name_of(spec.pcs[k]))
        if len(parse(mem[port])) != 1:
            raise ValueError(f"--bind {port}={mem[port]}: an engine's master is bound to one "
                             "bank (HBM[c] or DDR[i]), never a range")
    eng_ch = {port: parse(mem[port])[0] for port in eng_ports}
    seen: dict[int, str] = {}
    for port, c in eng_ch.items():
        if c in seen and not is_ddr(c):  # a DDR bank is shared through its controller
            raise ValueError(f"engines {seen[c]} and {port} both on {name_of(c)}: one bank per "
                             "engine")
        seen[c] = port
        for sp in SHELL_PORTS:
            if c in parse(mem[sp]) and not is_ddr(c):
                raise ValueError(f"engine {port} on {name_of(c)}, inside the {sp!r} master's "
                                 f"range {mem[sp]}: an engine's channel is its own")
    per_ddr: dict[int, list[str]] = {}
    for port in (*SHELL_PORTS, *eng_ports):
        for c in parse(mem[port]):
            if is_ddr(c):
                per_ddr.setdefault(c, []).append(port)
    for c, users in per_ddr.items():
        if len(users) > DDR_MAX_MASTERS:
            raise ValueError(f"{name_of(c)}: {len(users)} masters ({users}); the platform "
                             f"takes at most {DDR_MAX_MASTERS} per DDR bank")
    changed = [port for port in (*SHELL_PORTS, *eng_ports)
               if port in bind and bind[port] != (default_shell(p) if port in SHELL_PORTS
                                                  else name_of(spec.pcs[int(port[1:])]))]
    return Plan(mem=mem, changed=changed)


def parse_binds(items: list[str] | None) -> dict[str, str]:
    """``["e1=DDR[0]", "res=HBM[4:7]"]`` -> ``{"e1": "DDR[0]", "res": "HBM[4:7]"}``."""
    out: dict[str, str] = {}
    for item in items or []:
        port, eq, mem = str(item).partition("=")
        if not eq or not port or not mem:
            raise ValueError(f"--bind {item!r}: PORT=MEM (e.g. e1=DDR[0])")
        if port in out:
            raise ValueError(f"--bind: {port} given twice")
        parse(mem)
        out[port.strip()] = mem.strip()
    return out


def port_channels(build: dict[str, Any], p: dict[str, Any]) -> dict[str, list[int]]:
    """``{port: channels}`` of a ``build.json``'s kernel: the shell's masters (and an
    engine array's) as linked."""
    over = build.get("memory") or {}
    out = {port: parse(over.get(port, default_shell(p))) for port in SHELL_PORTS}
    eng = build.get("engines") or {}
    for k, c in enumerate(eng.get("pcs") or []):
        out[f"e{k}"] = parse(over.get(f"e{k}", name_of(c)))
    return out
