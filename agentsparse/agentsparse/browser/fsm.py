"""State machines derived from the elaborated design.

A state register is a register of an enum type (hardware-style S7); yosys keeps the enum's
names on the wire (``enum_value_<code>``), so the states and their encodings are read, not
guessed. Transitions come from yosys itself: the design is elaborated a second time with
those registers marked ``fsm_encoding = "auto"`` and run through ``fsm_detect;
fsm_extract``, which replaces the next-state logic by an equivalent ``$fsm`` cell whose
transition table lists, per state, the control inputs that select each next state. That
extraction is a semantics-preserving rewrite, so the table is the machine.

What is never guessed: when yosys does not extract a register (it refuses one-bit state
registers, and machines whose next state is not a constant per branch), the figure shows
the states only and says why. A control input that is not a named signal is shown as the
cell that computes it (``eq(addr_q, …)``), never renamed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwdoc import elab

FSM_SCRIPT = ("{read}; hierarchy -check -top {top}; proc; opt -nosdff -nodffe; {marks}"
              "fsm_detect; fsm_extract; write_json {out}")


@dataclass
class Transition:
    src: str
    dst: str
    terms: list[list[str]]  # OR of AND-terms, each literal ``name`` or ``!name``

    @property
    def condition(self) -> str:
        if any(not t for t in self.terms):
            return "always"
        return " | ".join(" & ".join(t) for t in self.terms)


@dataclass
class Machine:
    module: str
    register: str
    states: list[str]  # names in encoding order
    codes: dict[str, str]  # name -> encoding (MSB first)
    reset: str | None = None
    transitions: list[Transition] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)  # control inputs, as shown
    derived: bool = False  # transitions from yosys's extraction
    why_not: str = ""  # when not derived


def state_registers(design: elab.Design) -> dict[str, list[elab.Register]]:
    """Module name -> its enum-typed registers."""
    out: dict[str, list[elab.Register]] = {}
    for mv in design.modules.values():
        regs = [r for r in mv.registers if r.states]
        if regs and mv.name not in out:
            out[mv.name] = regs
    return out


def derive(sources: list[Path], top: str, include_dirs: list[Path], work: Path,
           design: elab.Design) -> dict[str, list[Machine]]:
    """Every state machine of ``design``, with transitions where yosys extracts them."""
    regs = state_registers(design)
    machines: dict[str, list[Machine]] = {}
    for mod, rs in regs.items():
        for r in rs:
            names = [n for _, n in sorted(r.states.items())]
            reset = None
            if r.reset is not None and r.reset.isdigit():
                code = format(int(r.reset), f"0{r.width}b")
                reset = r.states.get(code)
            machines.setdefault(mod, []).append(Machine(
                mod, r.name, names, {n: c for c, n in r.states.items()}, reset,
                why_not="yosys did not extract it"))
    if not machines:
        return machines
    marks = "".join(f"setattr -set fsm_encoding \"auto\" {mod}/w:{m.register}; "
                    for mod, ms in sorted(machines.items()) for m in ms)
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"{top}_fsm.json"
    binary = elab.yosys_binary()
    if not binary:
        return machines
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.synth import yosys_reads

    read = yosys_reads([Path(s).resolve() for s in sources], top,
                       [Path(i).resolve() for i in include_dirs], defines={"SYNTHESIS": None})
    proc = launch.yosys(["-q", "-p", FSM_SCRIPT.format(read=read, top=top, marks=marks,
                                                       out=out)], exe=binary, timeout=600)
    if proc.returncode != 0:
        for ms in machines.values():
            for m in ms:
                m.why_not = "the extraction run failed: " + proc.stderr.strip()[-200:]
        return machines
    one_bit = "1-bit net"
    for ms in machines.values():
        for m in ms:
            if len(next(iter(m.codes.values()), "")) == 1 and one_bit in proc.stderr:
                m.why_not = "yosys does not extract a one-bit state register"
    read_extracted(json.loads(out.read_text()), machines)
    return machines


def read_extracted(data: dict[str, Any], machines: dict[str, list[Machine]]) -> None:
    """Fill ``machines`` from the ``$fsm`` cells of a netlist after ``fsm_extract``."""
    keys = {k: elab._base_name(k, m) for k, m in data.get("modules", {}).items()}
    for key, mod in sorted(data.get("modules", {}).items()):
        name = keys[key]
        for cell in mod.get("cells", {}).values():
            if cell.get("type") != "$fsm":
                continue
            reg = str(cell["parameters"].get("NAME", "")).lstrip("\\")
            m = next((x for x in machines.get(name, []) if x.register == reg), None)
            if m is None or m.derived:
                continue
            _fill(m, cell, mod)


def _bit_names(mod: dict[str, Any]) -> dict[int, str]:
    """Bit -> the narrowest public signal carrying it (``last_addr``, ``addr_q[3]``)."""
    best: dict[int, tuple[tuple[int, str], str]] = {}
    for raw, n in mod.get("netnames", {}).items():
        name = raw.lstrip("\\")
        if name.startswith("$") or n.get("hide_name"):
            continue
        bits = n["bits"]
        for i, b in enumerate(bits):
            if isinstance(b, int):
                key = (len(bits), name)
                if b not in best or key < best[b][0]:
                    best[b] = (key, name if len(bits) == 1 else f"{name}[{i}]")
    return {b: lbl for b, (_, lbl) in best.items()}


def _describe(bit: int, mod: dict[str, Any], names: dict[int, str]) -> str:
    """A name for a control input: its signal, else the cell computing it."""
    if bit in names:
        return names[bit]
    for c in mod.get("cells", {}).values():
        dirs = c.get("port_directions", {})
        for port, bits in c.get("connections", {}).items():
            if dirs.get(port) == "output" and bit in bits:
                ins = []
                for p2, b2 in c["connections"].items():
                    if dirs.get(p2) != "input":
                        continue
                    if all(isinstance(x, str) for x in b2):
                        ins.append(str(int("".join(reversed(b2)), 2))
                                   if set("".join(b2)) <= {"0", "1"} else "x")
                        continue
                    sig = {names.get(x, "").split("[")[0] for x in b2 if isinstance(x, int)}
                    sig.discard("")
                    ins.append("/".join(sorted(sig)) or "…")
                return _expr(c["type"].lstrip("$"), ins)
    return f"bit{bit}"


BINARY = {"logic_and": "&&", "logic_or": "||", "and": "&", "or": "|", "xor": "^",
          "eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
          "add": "+", "sub": "-"}
UNARY = {"logic_not": "!", "not": "~", "reduce_or": "|", "reduce_and": "&",
         "reduce_bool": ""}


def _expr(op: str, ins: list[str]) -> str:
    """The cell computing an unnamed control input, written as an expression."""
    if op in BINARY and len(ins) == 2:
        return f"({ins[0]} {BINARY[op]} {ins[1]})"
    if op in UNARY and len(ins) == 1:
        return f"{UNARY[op]}{ins[0]}"
    return f"{op}({', '.join(ins)})"


def _negate(label: str) -> str:
    if label.startswith("!") and not label.startswith("!("):
        return label[1:]  # !!x is x
    return f"!{label}"


def _fill(m: Machine, cell: dict[str, Any], mod: dict[str, Any]) -> None:
    p = cell["parameters"]

    def num(k: str) -> int:
        v = p[k]
        return int(v, 2) if isinstance(v, str) else int(v)

    sb, sn, sl = num("STATE_BITS"), num("STATE_NUM"), num("STATE_NUM_LOG2")
    ci, co, tn = num("CTRL_IN_WIDTH"), num("CTRL_OUT_WIDTH"), num("TRANS_NUM")
    st = str(p["STATE_TABLE"])[::-1]
    codes = [st[i * sb:(i + 1) * sb][::-1] for i in range(sn)]
    by_code = {c: n for n, c in m.codes.items()}
    if any(c not in by_code for c in codes):
        m.why_not = "the extracted encodings do not match the enum's"
        return
    state_of = [by_code[c] for c in codes]
    names = _bit_names(mod)
    ctrl = cell["connections"]["CTRL_IN"]
    labels = [_describe(b, mod, names) if isinstance(b, int) else str(b) for b in ctrl]
    resets = {k for k, lbl in enumerate(labels) if elab_global(lbl)}
    tt = str(p["TRANS_TABLE"])[::-1]
    w = 2 * sl + ci + co
    merged: dict[tuple[str, str], list[list[str]]] = {}
    for i in range(tn):
        ch = tt[i * w:(i + 1) * w]
        o = co
        dst = int(ch[o:o + sl][::-1], 2)
        o += sl
        pattern = ch[o:o + ci]  # LSB first: pattern[k] is CTRL_IN bit k
        o += ci
        src = int(ch[o:o + sl][::-1], 2)
        if any(pattern[k] == "0" for k in resets):
            continue  # the reset branch: drawn as the reset arrow
        term = [labels[k] if v == "1" else _negate(labels[k])
                for k, v in enumerate(pattern) if v in "01" and k not in resets]
        merged.setdefault((state_of[src], state_of[dst]), []).append(term)
    m.transitions = [Transition(a, b, sorted(t)) for (a, b), t in sorted(
        merged.items(), key=lambda kv: (m.states.index(kv[0][0]), m.states.index(kv[0][1])))]
    m.inputs = [lbl for k, lbl in enumerate(labels) if k not in resets]
    rst = num("STATE_RST") if "STATE_RST" in p else None
    if rst is not None and resets and 0 <= rst < len(state_of):
        m.reset = state_of[rst]
    m.derived = True
    m.why_not = ""


def elab_global(label: str) -> bool:
    from .diagram import GLOBAL

    return bool(GLOBAL.match(label)) and "rst" in label
