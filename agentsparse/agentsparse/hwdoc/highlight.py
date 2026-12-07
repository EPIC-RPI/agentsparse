"""Syntax highlighting for SystemVerilog, Python and C++ as HTML, one ``<span>`` line per
source line with an anchor, so prose and tables can link to ``file:line``."""

from __future__ import annotations

import re
from html import escape

SV_KEYWORDS = {
    "module", "endmodule", "input", "output", "inout", "parameter", "localparam", "assign",
    "always", "always_ff", "always_comb", "always_latch", "initial", "begin", "end", "if",
    "else", "case", "casez", "casex", "endcase", "default", "for", "generate", "endgenerate",
    "genvar", "function", "endfunction", "typedef", "posedge", "negedge", "or", "unique",
    "priority", "return", "automatic", "import", "package", "endpackage", "interface",
    "endinterface", "modport", "assert", "inside", "struct", "union", "enum", "packed",
    "signed", "unsigned", "const", "while", "repeat", "forever", "do", "break", "continue",
}
SV_TYPES = {"logic", "bit", "reg", "wire", "int", "integer", "byte", "shortint", "longint",
            "var", "tri", "string"}
PY_KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield", "match", "case",
}
PY_TYPES = {"int", "float", "bool", "str", "list", "dict", "tuple", "set", "range", "len",
            "np", "self"}
CXX_KEYWORDS = {
    "auto", "break", "case", "const", "constexpr", "continue", "default", "do", "else",
    "enum", "for", "if", "inline", "namespace", "return", "static", "struct", "switch",
    "template", "typedef", "typename", "using", "void", "while", "class", "public",
    "private", "#include", "#pragma", "#define", "#ifndef", "#endif", "#ifdef",
}
CXX_TYPES = {"int", "unsigned", "bool", "char", "short", "long", "float", "double",
             "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t",
             "int64_t", "size_t"}

_SV = re.compile(
    r"(?P<c>//[^\n]*|/\*.*?\*/)|(?P<s>\"(?:\\.|[^\"\\\n])*\")"
    r"|(?P<m>`[A-Za-z_]\w*)|(?P<n>\d*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+|'[01xXzZ]|\b\d[\d_]*\b)"
    r"|(?P<w>\$?[A-Za-z_]\w*)", re.S)
_PY = re.compile(
    r"(?P<c>#[^\n]*)|(?P<s>[rbfRBF]{0,2}(?:\"\"\"(?:.|\n)*?\"\"\"|'''(?:.|\n)*?'''"
    r"|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|(?P<n>\b(?:0[xXbBoO][0-9a-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\b)"
    r"|(?P<w>@?[A-Za-z_]\w*)", re.S)
_CXX = re.compile(
    r"(?P<c>//[^\n]*|/\*.*?\*/)|(?P<s>\"(?:\\.|[^\"\\\n])*\")"
    r"|(?P<m>#\s*[a-z]+)|(?P<n>\b\d[\d_]*[uUlL]*\b)|(?P<w>[A-Za-z_]\w*)", re.S)


def language(path: str) -> str:
    if path.endswith((".sv", ".svh", ".v", ".vh")):
        return "sv"
    if path.endswith(".py"):
        return "py"
    if path.endswith((".h", ".hpp", ".cpp", ".cc", ".cxx", ".c", ".tcl")):
        return "cxx"
    return "text"


def _spans(text: str, lang: str) -> str:
    """The whole text as escaped HTML with token spans (tokens may cross lines)."""
    if lang == "text":
        return escape(text)
    rx = {"sv": _SV, "py": _PY, "cxx": _CXX}[lang]
    kw, ty = {"sv": (SV_KEYWORDS, SV_TYPES), "py": (PY_KEYWORDS, PY_TYPES),
              "cxx": (CXX_KEYWORDS, CXX_TYPES)}[lang]
    out, pos = [], 0
    for m in rx.finditer(text):
        out.append(escape(text[pos:m.start()]))
        tok = m.group(0)
        kind = m.lastgroup
        cls = None
        if kind == "w":
            if tok in kw or (lang == "py" and tok.startswith("@")):
                cls = "k"
            elif tok in ty:
                cls = "t"
            elif lang == "sv" and tok.startswith("$"):
                cls = "m"
        else:
            cls = kind
        out.append(f'<span class="{cls}">{escape(tok)}</span>' if cls else escape(tok))
        pos = m.end()
    out.append(escape(text[pos:]))
    return "".join(out)


def _split_lines(html: str) -> list[str]:
    """Split highlighted HTML at newlines, closing and reopening spans across lines."""
    lines, cur, stack = [], [], []
    for piece in re.split(r"(<span class=\"[a-z]\">|</span>|\n)", html):
        if piece == "\n":
            cur.extend("</span>" for _ in stack)
            lines.append("".join(cur))
            cur = list(stack)
        elif piece.startswith("<span"):
            stack.append(piece)
            cur.append(piece)
        elif piece == "</span>":
            if stack:
                stack.pop()
            cur.append(piece)
        else:
            cur.append(piece)
    lines.append("".join(cur))
    return lines


def block(text: str, path: str, anchor: str, first: int = 1) -> str:
    """``<pre>`` with one anchored line per source line (ids ``<anchor>-L<n>``)."""
    lines = _split_lines(_spans(text.rstrip("\n"), language(path)))
    out = []
    for k, line in enumerate(lines):
        n = first + k
        lid = f"{anchor}-L{n}"
        out.append(f'<span class="ln" id="{lid}"><a class="no" href="#{lid}">{n}</a>'
                   f"{line}</span>")
    return "<pre><code>" + "".join(out) + "</code></pre>"
