"""A small document model rendered to Markdown and to self-contained HTML.

The report is built once as blocks and rendered twice, so the Markdown and the HTML can
never say different things. Inline text supports ``code``, **bold**, *emphasis*,
``[text](href)`` links and three extensions: ``{rec:<id>}`` is a reference to a record,
rendered as its short id (and, in HTML, a link to its row in the record list, which may be
another page: ``Doc.rec_href``); ``{dim:<text>}`` is secondary text (a ratio beside a
value), in parentheses in Markdown; ``{mark:<kind>}`` is a cell marker (``estimated``,
``provisional``, ``failed``, ``stale``: ``present.MARKERS``).

Blocks: headings, paragraphs, bullets, preformatted text (a box diagram), tables (with
optional per-cell hover titles and numeric columns), figures (inline SVG in HTML, an image
file in Markdown) and details (collapsed in HTML, a ``<details>`` element in Markdown too).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field


@dataclass
class Heading:
    level: int
    text: str
    anchor: str = ""


@dataclass
class Para:
    text: str
    kind: str = ""  # "", "lead", "small", "stamp", "empty"


@dataclass
class Bullets:
    items: list[str]


@dataclass
class Pre:
    text: str  # preformatted (a box diagram): no inline markup


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    caption: str = ""
    row_ids: list[str] = field(default_factory=list)  # HTML anchors per row (appendix)
    titles: list[list[str]] = field(default_factory=list)  # HTML hover text per cell
    numeric: list[int] = field(default_factory=list)  # columns right-aligned
    kind: str = ""  # "" | "tradeoff" (the brief's table: its own style)


@dataclass
class Figure:
    svg: str  # inline SVG markup
    file: str  # the image file beside the Markdown
    caption: str = ""
    alt: str = ""  # plain text for the image (no references)


@dataclass
class Details:
    summary: str
    blocks: list[Table | Para | Bullets] = field(default_factory=list)


Block = Heading | Para | Bullets | Pre | Table | Figure | Details


@dataclass
class Doc:
    title: str
    stamp: str = ""  # printed under the title and every section heading when set
    blocks: list[Block] = field(default_factory=list)
    short: dict[str, str] = field(default_factory=dict)  # record id -> short form
    rec_href: str = "#r-"  # where a record reference links (HTML)
    links: dict[str, str] = field(default_factory=dict)  # page-relative href rewrites
    script: str = ""  # inline script for the HTML page (no external resources)
    subtitle: str = ""  # a line under the title

    def h(self, level: int, text: str, anchor: str = "") -> None:
        self.blocks.append(Heading(level, text, anchor))
        if level == 2 and self.stamp:
            self.blocks.append(Para(self.stamp, "stamp"))

    def p(self, text: str, kind: str = "") -> None:
        self.blocks.append(Para(text, kind))

    def ul(self, items: list[str]) -> None:
        if items:
            self.blocks.append(Bullets(items))

    def pre(self, text: str) -> None:
        self.blocks.append(Pre(text))

    def table(self, header: list[str], rows: list[list[str]], caption: str = "",
              row_ids: list[str] | None = None) -> Table:
        t = Table(header, rows, caption, row_ids or [])
        self.blocks.append(t)
        return t


_REC = re.compile(r"\{rec:([0-9A-Za-z-]+)\}")
_DIM = re.compile(r"\{dim:([^{}]*)\}")
_MARK = re.compile(r"\{mark:([a-z]+)\}")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def _mark_symbol(kind: str) -> tuple[str, str]:
    from .present import MARKERS

    return MARKERS.get(kind, (kind, kind))


def _short(doc: Doc, rid: str) -> str:
    return doc.short.get(rid, rid)


# --- Markdown --------------------------------------------------------------------------


def _md_inline(doc: Doc, text: str) -> str:
    text = _DIM.sub(lambda m: f"({m.group(1)})", text)
    text = _MARK.sub(lambda m: _mark_symbol(m.group(1))[0], text)
    return _REC.sub(lambda m: f"`{_short(doc, m.group(1))}`", text)


def _md_cell(doc: Doc, text: str) -> str:
    return _md_inline(doc, text).replace("|", "\\|").replace("\n", " ")


def markdown(doc: Doc) -> str:
    out = [f"# {doc.title}", ""]
    if doc.stamp:
        out += [f"> **{doc.stamp}**", ""]
    if doc.subtitle:
        out += [_md_inline(doc, doc.subtitle), ""]
    out += _md_blocks(doc, doc.blocks)
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def _md_blocks(doc: Doc, blocks: list) -> list[str]:
    out: list[str] = []
    for b in blocks:
        if isinstance(b, Heading):
            prefix = f'<a id="{b.anchor}"></a>\n' if b.anchor else ""
            out += [f"{prefix}{'#' * b.level} {b.text}", ""]
        elif isinstance(b, Para):
            text = _md_inline(doc, b.text)
            if b.kind == "stamp":
                out += [f"> **{text}**", ""]
            elif b.kind == "small":
                out += [f"*{text}*", ""] if "*" not in text else [text, ""]
            else:
                out += [text, ""]
        elif isinstance(b, Bullets):
            out += [f"- {_md_inline(doc, i)}" for i in b.items] + [""]
        elif isinstance(b, Pre):
            out += ["```", *b.text.splitlines(), "```", ""]
        elif isinstance(b, Table):
            if b.caption:
                out += [_md_inline(doc, b.caption), ""]
            out.append("| " + " | ".join(_md_cell(doc, h) for h in b.header) + " |")
            out.append("|" + "---|" * len(b.header))
            out += ["| " + " | ".join(_md_cell(doc, c) for c in row) + " |" for row in b.rows]
            out.append("")
        elif isinstance(b, Figure):
            out += [f"![{b.alt or 'figure'}]({b.file})", ""]
            if b.caption:
                out += [f"*{_md_inline(doc, b.caption)}*", ""]
        elif isinstance(b, Details):
            out += [f"<details><summary>{_md_inline(doc, b.summary)}</summary>", ""]
            out += _md_blocks(doc, b.blocks)
            out += ["</details>", ""]
    return out


# --- HTML ------------------------------------------------------------------------------


def _html_inline(doc: Doc, text: str) -> str:
    # bold may span code (**scope `cell`**): marked first, closed after the code is set
    text = re.sub(r"\*\*(.+?)\*\*", "\x01\\1\x02", text)
    parts = re.split(r"(`[^`]*`)", text)
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
            continue
        s = html.escape(part, quote=False)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
        s = _LINK.sub(lambda m: f'<a href="{html.escape(_href(doc, m.group(2)))}">'
                      f"{m.group(1)}</a>", s)
        s = _DIM.sub(lambda m: f'<span class="dim">{m.group(1)}</span>', s)
        s = _MARK.sub(lambda m: '<sup class="mk" title="{1}">{0}</sup>'.format(
            *(html.escape(x) for x in _mark_symbol(m.group(1)))), s)
        s = _REC.sub(lambda m: f'<a class="rec" href="{doc.rec_href}{m.group(1)}"><code>'
                     f'{html.escape(_short(doc, m.group(1)))}</code></a>', s)
        out.append(s)
    return "".join(out).replace("\x01", "<strong>").replace("\x02", "</strong>")


def _href(doc: Doc, href: str) -> str:
    """A link as the HTML page needs it: ``audit.md#x`` becomes ``audit.html#x``."""
    for a, b in doc.links.items():
        if href.startswith(a):
            return b + href[len(a):]
    return href


CSS = """
:root { --fg:#1d1f23; --muted:#5b6170; --bg:#ffffff; --line:#d9dce3; --head:#f3f4f7;
  --accent:#2f5d9e; --warn-bg:#fff2d6; --warn-fg:#6b4500; --stamp-bg:#7a1020;
  --stamp-fg:#ffffff; --code:#f1f2f5; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --fg:#e6e8ec; --muted:#a4aab6; --bg:#16181c; --line:#343842; --head:#22252b;
  --accent:#8fb3ec; --warn-bg:#3b2f12; --warn-fg:#f3d48a; --code:#262a31; } }
:root[data-theme="dark"] {
  --fg:#e6e8ec; --muted:#a4aab6; --bg:#16181c; --line:#343842; --head:#22252b;
  --accent:#8fb3ec; --warn-bg:#3b2f12; --warn-fg:#f3d48a; --code:#262a31; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font:15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 1.7rem; margin: .2rem 0 1rem; }
h2 { font-size: 1.3rem; margin: 2.2rem 0 .6rem; padding-top: .6rem;
  border-top: 1px solid var(--line); }
h3 { font-size: 1.05rem; margin: 1.6rem 0 .4rem; }
p.lead { font-size: 1.05rem; }
p.small { color: var(--muted); font-size: .88rem; }
p.empty { background: var(--warn-bg); color: var(--warn-fg); padding: .5rem .75rem;
  border-radius: 6px; }
.stamp { background: var(--stamp-bg); color: var(--stamp-fg); font-weight: 600;
  padding: .35rem .75rem; border-radius: 4px; letter-spacing: .02em; }
.stamp-fixed { position: sticky; top: 0; z-index: 2; border-radius: 0; text-align: center; }
code { background: var(--code); padding: 0 .25em; border-radius: 3px; font-size: .9em; }
p, li { overflow-wrap: break-word; }
p code, li code { word-break: break-all; }
td code { word-break: normal; }
a.rec { color: var(--accent); text-decoration: none; }
.tw { overflow-x: auto; margin: .4rem 0 1rem; }
table { border-collapse: collapse; font-size: .88rem; min-width: 50%; }
th, td { border: 1px solid var(--line); padding: .3rem .5rem; text-align: left;
  vertical-align: top; }
th { background: var(--head); font-weight: 600; }
td { font-variant-numeric: tabular-nums; }
tr:target td { background: var(--warn-bg); }
.caption { margin: .8rem 0 .2rem; }
p.sub { color: var(--muted); margin: -.6rem 0 1.2rem; }
td.num { text-align: right; white-space: nowrap; }
th.num { text-align: right; }
.dim { color: var(--muted); font-size: .86em; margin-left: .3em; }
sup.mk { color: var(--warn-fg); font-weight: 700; margin-left: .1em; cursor: help;
  line-height: 0; }
table.tradeoff { font-size: .88rem; }
main:has(table.tradeoff) { max-width: 1320px; }
table.tradeoff th { vertical-align: bottom; }
table.tradeoff td:first-child { white-space: nowrap; font-weight: 600; }
table.tradeoff td:first-child, table.tradeoff th:first-child { position: sticky; left: 0;
  background: var(--bg); z-index: 1; }
table.tradeoff th:first-child, table.tradeoff tr.base td:first-child { background: var(--head); }
table.tradeoff tr.base td { background: var(--head); }
table.tradeoff td.nm { color: var(--muted); font-style: italic; font-size: .82em;
  text-align: center; }
table.tradeoff th .tier { display: block; font-weight: 400; color: var(--muted);
  font-size: .8em; }
table.questions td:first-child { white-space: nowrap; font-weight: 600; }
figure { margin: .8rem 0 1.2rem; max-width: min(620px, 100%); }
figure svg { width: 100%; height: auto; display: block; }
figcaption { color: var(--muted); font-size: .85rem; }
details { margin: .2rem 0 1rem; }
details > summary { cursor: pointer; color: var(--accent); }
@media (max-width: 640px) { body { font-size: 14px; } main { padding: 16px 16px 48px; }
  h1 { font-size: 1.35rem; } }
@media print { .stamp-fixed { position: fixed; top: 0; left: 0; right: 0; }
  main { padding-top: 40px; } .tw { overflow: visible; } }
"""


def _html_table(doc: Doc, b: Table) -> list[str]:
    body = []
    if b.caption:
        body.append(f'<p class="caption">{_html_inline(doc, b.caption)}</p>')
    rows = []
    for k, row in enumerate(b.rows):
        attrs = ""
        if k < len(b.row_ids) and b.row_ids[k]:
            rid = b.row_ids[k]
            attrs = (f' class="{html.escape(rid[1:])}"' if rid.startswith(".")
                     else f' id="r-{html.escape(rid)}"')
        cells = []
        for j, c in enumerate(row):
            cls = []
            if j in b.numeric:
                cls.append("num")
            if b.kind == "tradeoff" and c.startswith("*not measured"):
                cls = ["nm"]
                c = "not measured"
            title = b.titles[k][j] if k < len(b.titles) and j < len(b.titles[k]) else ""
            a = (f' class="{" ".join(cls)}"' if cls else "") + (
                f' title="{html.escape(title)}"' if title else "")
            cells.append(f"<td{a}>{_html_inline(doc, c)}</td>")
        rows.append(f"<tr{attrs}>" + "".join(cells) + "</tr>")
    heads = []
    for j, h in enumerate(b.header):
        inner = _html_inline(doc, h)
        if " · " in inner:  # "LUT · `route_fpga`": the tier on its own line
            name, tier = inner.split(" · ", 1)
            inner = f'{name}<span class="tier">{tier}</span>'
        num = ' class="num"' if j in b.numeric else ""
        heads.append(f"<th{num}>{inner}</th>")
    head = "".join(heads)
    cls = f' class="{b.kind}"' if b.kind else ""
    body.append(f'<div class="tw"><table{cls}><thead><tr>{head}</tr></thead><tbody>'
                + "".join(rows) + "</tbody></table></div>")
    return body


def _html_blocks(doc: Doc, blocks: list) -> list[str]:
    body: list[str] = []
    for b in blocks:
        if isinstance(b, Heading):
            anchor = f' id="{html.escape(b.anchor)}"' if b.anchor else ""
            body.append(f"<h{b.level}{anchor}>{_html_inline(doc, b.text)}</h{b.level}>")
        elif isinstance(b, Para):
            if b.kind == "stamp":
                body.append(f'<p class="stamp">{_html_inline(doc, b.text)}</p>')
            else:
                cls = f' class="{b.kind}"' if b.kind else ""
                body.append(f"<p{cls}>{_html_inline(doc, b.text)}</p>")
        elif isinstance(b, Bullets):
            body.append("<ul>" + "".join(f"<li>{_html_inline(doc, i)}</li>" for i in b.items)
                        + "</ul>")
        elif isinstance(b, Pre):
            # styled inline: a page without a diagram keeps its style sheet unchanged
            body.append('<pre style="background:var(--code);padding:.5em;font-size:.8em;'
                        f'overflow-x:auto">{html.escape(b.text)}</pre>')
        elif isinstance(b, Table):
            body += _html_table(doc, b)
        elif isinstance(b, Figure):
            cap = f"<figcaption>{_html_inline(doc, b.caption)}</figcaption>" if b.caption \
                else ""
            body.append(f"<figure>{b.svg}{cap}</figure>")
        elif isinstance(b, Details):
            body.append(f"<details><summary>{_html_inline(doc, b.summary)}</summary>")
            body += _html_blocks(doc, b.blocks)
            body.append("</details>")
    return body


def html_page(doc: Doc) -> str:
    body: list[str] = []
    if doc.stamp:
        body.append(f'<div class="stamp stamp-fixed">{html.escape(doc.stamp)}</div>')
    body.append("<main>")
    body.append(f"<h1>{html.escape(doc.title)}</h1>")
    if doc.subtitle:
        body.append(f'<p class="sub">{_html_inline(doc, doc.subtitle)}</p>')
    body += _html_blocks(doc, doc.blocks)
    body.append("</main>")
    if doc.script:
        body.append(f"<script>{doc.script}</script>")
    title = html.escape(doc.title)
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
            + "\n".join(body) + "\n</body>\n</html>\n")
