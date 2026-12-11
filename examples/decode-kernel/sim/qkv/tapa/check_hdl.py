"""Every module instantiated in TAPA's ``work/hdl`` is defined there (dk-seq a framework limitation noted by the study
F23: Vitis HLS drops a generated memory whose module name passes 255 characters without an
error, and `tapa compile` and the pack still report success).

    python tapa/check_hdl.py WORK/hdl        exit 1 and the missing names when any is missing
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

KEYWORDS = {"module", "endmodule", "input", "output", "inout", "wire", "reg", "logic",
            "assign", "always", "initial", "if", "else", "case", "casez", "endcase", "begin",
            "end", "for", "generate", "endgenerate", "genvar", "integer", "parameter",
            "localparam", "function", "endfunction", "task", "endtask", "default", "posedge",
            "negedge", "or", "and", "not", "signed", "unsigned", "return", "while", "repeat",
            "forever", "fork", "join", "defparam", "specify", "endspecify", "real", "time",
            "always_ff", "always_comb", "typedef", "struct", "enum", "import", "export"}
TOKEN = re.compile(r"[A-Za-z_][\w$]*|\\\S+|\S")
SKIP = {"begin", "end", "else", "generate", "endgenerate", "endmodule", "endcase", "default"}


def instances(text: str) -> list[str]:
    """Module names of the instantiations in ``text`` (comments removed): a statement (split
    at ';') whose first word, past begin/end/else/labels, is a name followed by ``#`` or by
    another name and ``(``."""
    out = []
    for stmt in text.split(";"):
        toks = TOKEN.findall(stmt)
        i = 0
        while i < len(toks):
            if toks[i] in SKIP:
                i += 1
            elif i + 1 < len(toks) and toks[i + 1] == ":" and toks[i] not in KEYWORDS:
                i += 2                                  # a block label
            else:
                break
        t = toks[i:]
        if len(t) >= 3 and re.match(r"[A-Za-z_]", t[0]) and t[0] not in KEYWORDS and (
                t[1] == "#" or (re.match(r"[A-Za-z_\\]", t[1]) and t[2] == "(")):
            out.append(t[0])
    return out


def check(hdl: Path) -> list[str]:
    defined, used = set(), {}
    for f in sorted(hdl.rglob("*.v")) + sorted(hdl.rglob("*.sv")):
        text = re.sub(r"//.*", "", f.read_text(errors="replace"))
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"\(\*.*?\*\)", "", text, flags=re.S)          # attributes
        defined |= set(re.findall(r"^\s*module\s+([A-Za-z_][\w$]*)", text, re.M))
        for name in instances(text):
            used.setdefault(name, f.name)
    return sorted(f"{n} (instantiated in {where})" for n, where in used.items()
                  if n not in defined)


def main(argv=None) -> int:
    hdl = Path((argv or sys.argv[1:])[0])
    files = list(hdl.rglob("*.v"))
    if not files:
        print(f"{hdl}: no Verilog files")
        return 1
    missing = check(hdl)
    for m in missing:
        print(f"MISSING module {m}")
    print(f"{hdl}: {len(files)} files, {len(missing)} instantiated module(s) not defined")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
