"""``asp doc`` tours (``tour.toml``): the expression walker, every claim kind true and
falsified, anchors that follow the trace when the testbench or the parameters change, the
waveform keeping a tour's cycle whatever its budget, the notice rules (length, sentences,
references, backed numbers), and the tour on the page (landing, data, script policy)."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsparse import browser, hwdoc
from agentsparse.browser import fsm, tour, wave
from agentsparse.hwdoc import elab

HERE = Path(__file__).parent / "fixtures" / "hwdoc"
YOSYS = elab.yosys_binary()
needs_yosys = pytest.mark.skipif(not YOSYS, reason="yosys not installed")
PAGE_JS = Path(browser.__file__).parent / "data" / "page.js"
INNER_HTML_SINKS = 8  # page.js before the tour layer; new code builds nodes with the DOM API


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ── expressions ─────────────────────────────────────────────────────────────────────────


def test_expressions_are_walked_never_evaluated():
    assert tour.param_value("N_BINS * CNT_W", {"N_BINS": 129, "CNT_W": 13}) == 1677
    assert tour.param_value(7, {}) == 7
    assert tour.param_value("clog2(N) + 1", {"N": 9}) == 5
    assert tour.bit_range("0..K-1", {"K": 4}) == [0, 1, 2, 3]
    assert tour.bit_range("3", {}) == [3]
    tree = tour._parse("state_q == 'S_RUN' && !done || u_a.ready")
    assert tour.names_of(tree) == ["state_q", "done", "u_a.ready"]
    assert tour.states_of(tree) == ["S_RUN"]
    assert tour.names_of(tour._parse("rose(count_q[3])")) == ["count_q[3]"]
    for bad in ("__import__('os').system('true')", "(lambda: 1)()", "open('x')",
                "x.__class__()", "[1, 2]", "a if b else c", "x[y]", "1.5 > x"):
        with pytest.raises(tour.TourError):
            tour._parse(bad)
    with pytest.raises(tour.TourError, match="not a parameter"):
        tour.param_value("MISSING + 1", {})


def test_sentences_and_numbers():
    assert len(tour.sentences("One. Two, e.g. this one. Three!")) == 3
    assert len(tour.sentences("`a` is set. `b` follows.")) == 2
    found = [m.group(0) for m in tour.NUMBER.finditer(
        "2,249 LUT, 7.11x, 9.4% at K = 6, 0x1f, int8, row_3, 13-bit, `9f492d`")]
    assert found == ["2,249", "7.11", "9.4", "6", "13"]
    assert tour._loose("2,249 against 1,511, then 3.14", [2249.0, 1511.2], set()) == ["3.14"]
    assert tour._loose("saves 9.4%", [(1010.438 / 1114.889 - 1) * 100], set()) == []


# ── trace claims on a hand-checkable trace ──────────────────────────────────────────────


def _trace(shift: int = 0) -> tour.Trace:
    """state_q goes S_IDLE -> S_RUN at cycle 2 (+shift) -> S_DONE at 5; valid is 1 on
    cycles 2..4; done from 5; a 4-bit count increments while valid."""
    s = shift
    sigs = [wave.Sig("valid", "valid", 1, 0, "in"), wave.Sig("done", "done", 1, 0, "out"),
            wave.Sig("state_q", "state_q", 2, 0, "state",
                     {"00": "S_IDLE", "01": "S_RUN", "10": "S_DONE"}),
            wave.Sig("count_q", "count_q", 4, 0, "reg")]
    sig = wave.Signals(sigs, [wave.Group("all", "")])
    cyc = [[(0, "0"), (2 + s, "1"), (5 + s, "0")], [(0, "0"), (5 + s, "1")],
           [(0, "00"), (2 + s, "01"), (5 + s, "10")],
           [(0, "0000"), (3 + s, "0001"), (4 + s, "0010"), (5 + s, "0011")]]
    return tour.Trace(sig, cyc, 10 + s, {"K": 3})


def _step(claims: list[dict], at: dict) -> tour.Step:
    st = tour.Step(0, "s", "t", "m", "waveform", at=at)
    for c in claims:
        st.claims.append(tour.Claim(c.pop("kind"), c, status="trace"))
    return st


TRACE_CLAIMS = [
    {"kind": "signal_at", "signal": "state_q", "value": "S_RUN"},
    {"kind": "signal_at", "signal": "count_q", "value": "K", "offset": 3},
    {"kind": "signal_at", "signal": "count", "value": 2, "offset": 2},  # base name of count_q
    {"kind": "signal_hold", "signal": "valid", "value": 1, "cycles": 3},
    {"kind": "event_span", "from": "@anchor", "to": "done == 1", "cycles": "K"},
    {"kind": "count_in_span", "when": "valid == 1", "until": "state_q == 'S_DONE'",
     "count": 3},
]


def _check(claims: list[dict], at: dict, shift: int = 0) -> tour.Step:
    st = _step([dict(c) for c in claims], at)
    tr = _trace(shift)
    k = tour.anchor(st, tr)
    st.k = k
    tour.check_trace_claims(st, tr, k, SimpleNamespace(logic=None, name="m"))
    return st


def test_trace_claims_hold_and_fail_naming_the_value():
    st = _check(TRACE_CLAIMS, {"test": "t", "event": "state_q == 'S_RUN'"})
    assert st.k == 2
    assert [c.status for c in st.claims] == ["ok"] * len(TRACE_CLAIMS), \
        [(c.text, c.observed) for c in st.claims]
    wrong = [
        {"kind": "signal_at", "signal": "state_q", "value": "S_DONE"},
        {"kind": "signal_hold", "signal": "valid", "value": 1, "cycles": 2},  # exact: 3 held
        {"kind": "signal_hold", "signal": "valid", "value": 1, "cycles": 4},
        {"kind": "event_span", "from": "@anchor", "to": "done == 1", "cycles": 2},
        {"kind": "count_in_span", "when": "valid == 1", "until": "done == 1", "count": 4},
    ]
    st = _check(wrong, {"test": "t", "event": "state_q == 'S_RUN'"})
    assert [c.status for c in st.claims] == ["fail"] * len(wrong)
    assert "state_q is 1 at cycle 2, not == 2" in st.claims[0].observed
    assert "for 3 cycle(s)" in st.claims[1].observed and "not 2" in st.claims[1].observed
    assert "3 cycle(s) (cycle 2 to 5), not == 2" in st.claims[3].observed
    # a non-exact hold accepts a longer run
    st = _check([{"kind": "signal_hold", "signal": "valid", "value": 1, "cycles": 2,
                  "exact": False}], {"test": "t", "event": "valid == 1"})
    assert st.claims[0].status == "ok"


def test_anchors_follow_the_trace_not_the_cycle_number():
    at = {"test": "t", "event": "state_q == 'S_RUN'"}
    for shift in (0, 1, 7):  # an extra idle cycle (or seven) before the start
        st = _check(TRACE_CLAIMS, at, shift)
        assert st.k == 2 + shift and all(c.status == "ok" for c in st.claims)
    st = _step([], {"test": "t", "event": "rose(valid)", "occurrence": 2})
    with pytest.raises(tour.TourError, match="1 time"):
        tour.anchor(st, _trace())
    st = _step([], {"test": "t", "event": "running == 1"})  # a renamed signal
    with pytest.raises(tour.TourError, match="not in the trace"):
        tour.anchor(st, _trace())
    st = _check([{"kind": "signal_at", "signal": "state_q", "value": "S_GONE"}], at)
    assert st.claims[0].status == "error"


def test_parametric_claims_follow_the_point():
    # bits "0..K-1" and count "N" are evaluated at the page's point
    assert tour.bit_range("0..K-1", {"K": 6}) == list(range(6))
    st = _step([{"kind": "count_in_span", "when": "valid == 1", "until": "done == 1",
                 "count": "K"}], {"test": "t", "event": "valid == 1"})
    tr = _trace()
    tour.check_trace_claims(st, tr, tour.anchor(st, tr), SimpleNamespace(logic=None))
    assert st.claims[0].status == "ok"
    tr.params["K"] = 4
    st.claims[0].status = "trace"
    tour.check_trace_claims(st, tr, 2, SimpleNamespace(logic=None))
    assert st.claims[0].status == "fail"


def test_a_tour_cycle_is_never_in_a_gap():
    evs = [wave.Event(10, "start high", "in", 1), wave.Event(4800, "done high", "out", 3),
           wave.Event(2500, "tour 1: s", "tour", 0, (4, 12))]
    for keep in (wave.KEEP, wave.MIN_KEEP, 10):
        segs = wave.windows(evs, 5000, keep)
        assert any(a <= 2500 < b for a, b in segs), (keep, segs)
        assert any(a <= 2500 - 4 and b > 2500 + 12 for a, b in segs)
        assert all(not (a < 2500 < b) for a, b in wave._gaps(segs, 5000))


def test_pins_check_claims_on_the_full_trace_and_keep_the_window(tmp_path):
    import test_hwdoc as th  # the hand-checkable two-test trace

    md = th._traced_module()
    st = _step([{"kind": "signal_at", "signal": "state_q", "value": "S_RUN", "offset": 1},
                {"kind": "signal_at", "signal": "done", "value": 1, "offset": 3}],
               {"test": "test_burst", "event": "in_valid == 1"})
    st.module = "fx_par"
    site = SimpleNamespace(tour=tour.Tour(tmp_path / "tour.toml", steps=[st]), point={},
                           problems=[], modules={"fx_par": md})
    (tmp_path / "dump.vcd").write_text(th.TRACE)
    (tmp_path / "results.xml").write_text(th.RESULTS)
    from agentsparse.hwdoc import vcd

    tr = vcd.read(tmp_path / "dump.vcd", "fx_par", wave.wanted(md))
    assert tr.scope_prefix == "fx_par" and tr.raw["state_q"] == "state_q"
    mw = wave.extract(md, tr, wave.read_results(tmp_path / "results.xml"), th.TB, [],
                      seed="1", point={}, pins=tour.pins(site, md))
    assert st.k == 0 and [c.status for c in st.claims] == ["ok", "ok"]
    burst = mw.tests[1]
    assert any(e[2] == "tour" for e in burst.events)
    md.wave, md.wave_note = mw, ""
    tour.finish(site)
    assert st.test_index == 1 and not site.problems


# ── claims without a trace ──────────────────────────────────────────────────────────────


def test_fsm_transition_claims():
    m = fsm.Machine("m", "state_q", ["S_IDLE", "S_RUN", "S_DONE"],
                    {"S_IDLE": "00", "S_RUN": "01", "S_DONE": "10"}, "S_IDLE",
                    [fsm.Transition("S_IDLE", "S_RUN", [["go"]]),
                     fsm.Transition("S_RUN", "S_DONE", [["last", "!stall"]])], derived=True)
    md = SimpleNamespace(name="m", machines=[(m, "")])
    st = tour.Step(0, "s", "t", "m", "fsm", fsm_reg="state_q")

    def run(spec: dict) -> tour.Claim:
        cl = tour.Claim("fsm_transition", spec)
        tour._check_static(None, st, md, cl, {})
        return cl

    assert run({"from": "S_RUN", "to": "S_DONE", "when_mentions": ["last", "stall"]}
               ).status == "ok"
    bad = run({"from": "S_DONE", "to": "S_IDLE"})
    assert bad.status == "fail" and "no S_DONE → S_IDLE" in bad.observed
    bad = run({"from": "S_IDLE", "to": "S_RUN", "when_mentions": ["start"]})
    assert bad.status == "fail" and "`go`" in bad.observed
    m.derived, m.why_not = False, "one-bit"
    assert "not derived" in run({"from": "S_IDLE", "to": "S_RUN"}).observed


GOOD_TOUR = '''
[tour]
title   = "Fixture tour"
summary = "A FIFO feeds `LANES` lanes; one lane adds 3 and 5 into 8."
point   = { W = 6 }

[[step]]
id      = "top"
title   = "Top: a FIFO feeding the lanes"
module  = "fx_top"
view    = "blocks"
signals = ["push_valid", "count_q", "u_fifo.pop_data", "g_lane[0].u_lane.acc"]
records = ["aaaa02"]
notice  = """The FIFO `u_fifo` feeds `LANES` lanes of `W` bits and `count_q` is 8 bits \
wide. Synthesis reports 42 LUT (`aaaa02`)."""
claims  = [
  { kind = "reg_bits", reg = "count_q", width = 8, count = 1 },
  { kind = "record_metric", record = "aaaa02", metric = "lut", value = 42 },
]

[[step]]
id       = "lane-add"
title    = "One lane: an adder behind an enable"
module   = "fx_lane"
view     = "operators"
signals  = ["in_data", "acc_d"]
operands = { in_valid = 1, in_data = 5, acc = 3 }
notice   = """With `in_valid` high, `acc_d` is the running sum plus `in_data`: 3 and 5 give 8."""

[[step.claims]]
kind = "eval_wire"
net = "acc_d"
value = 8

[[step.claims]]
kind = "op_fold"
cell_type = "$add"
count = 1
forbid_cell_types = ["$mem_v2"]

[[step.claims]]
kind = "column_cone"
net = "acc_d"
bits = "0"
gates = 2
types = { XOR = 1, MUX = 1 }
operator_gates = { "+" = 1 }

[[step.claims]]
kind = "column_cone"
net = "acc_d"
bits = "0..W-1"
max_depth = 9
forbid_types = ["NAND"]

[[step]]
id       = "count-cone"
title    = "The gates of `count_d`"
module   = "fx_top"
view     = "gates"
cone_net = "count_d"
signals  = ["count_d"]
notice   = """`count_d` takes 17 gates at depth 6: 9 AND and 8 XOR, an incrementer."""

[[step.claims]]
kind = "gate_cone"
net = "count_d"
gates = 17
depth = 6
counts = { AND = 9, XOR = 8 }
forbid_types = ["OR"]
'''

# The same tour with every claim falsified, and one problem of each other kind.
BAD_TOUR = (GOOD_TOUR
            .replace("width = 8, count = 1", "width = 9, count = 1")
            .replace('metric = "lut", value = 42', 'metric = "lut", value = 41')
            .replace('value = 8\n', 'value = 9\n')
            .replace('count = 1\nforbid', 'count = 2\nforbid')
            .replace('types = { XOR = 1, MUX = 1 }', 'types = { OR = 1 }')
            .replace("max_depth = 9", "max_depth = 4")
            .replace("gates = 17\n", "gates = 16\n")
            .replace('"push_valid", ', '"push_valid", "no_such_wire", ')
            .replace("Synthesis reports 42 LUT", "Synthesis reports 43 LUT")
            .replace("an incrementer.", "an incrementer. A third sentence. A fourth one.")
            .replace("`acc_d` is the running sum", "`acc_dd` is the running sum"))


def _study(tmp_path: Path, tour_text: str | None) -> Path:
    dst = tmp_path / "study"
    shutil.copytree(HERE / "study", dst, ignore=shutil.ignore_patterns("__pycache__"))
    if tour_text is not None:
        (dst / "tour.toml").write_text(tour_text)
    run = {"cwd": dst, "check": True, "capture_output": True}
    subprocess.run(["git", "init", "-q"], **run)
    subprocess.run(["git", "add", "-A"], **run)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "f"],
                   **run)
    return dst


def _tour_problems(site) -> list[tuple[str, str, str]]:
    return [(p.where, p.text, p.reason) for p in site.problems if p.where.startswith("tour")]


@needs_yosys
def test_static_claims_and_the_tour_on_the_page(tmp_path):
    site = hwdoc.build_study(_study(tmp_path, GOOD_TOUR))
    assert _tour_problems(site) == []
    t = site.tour
    assert [s.id for s in t.steps] == ["top", "lane-add", "count-cone"]
    assert all(c.status == "ok" for s in t.steps for c in s.claims), \
        [(c.text, c.observed) for s in t.steps for c in s.claims]
    assert t.counts()["ok"] == 7
    html = hwdoc.render(site)
    assert '<section class="view tour" id="tour"' in html
    assert html.index('id="tour"') < html.index('id="overview"')
    assert 'href="#tour/lane-add"' in html and "Guided tour" in html
    data = json.loads(html.split('id="tour-data">')[1].split("</script>")[0])
    assert data[1] == {"id": "lane-add", "mod": "fx_lane", "view": "operators",
                       "sigs": ["in_data", "acc_d"], "tab": "ops",
                       "ops": ["in_valid=1", "in_data=5", "acc=3"]}
    assert data[2]["net"] == "count_d" and data[2]["tab"] == "gates"
    assert "Questions and the author" not in html  # the dossier answers them now
    # the script policy: only the page's own script, by its hash
    js = html.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html and "default-src 'none'" in html
    # same commit: byte-identical page
    assert hwdoc.render(hwdoc.build_study(site.root)) == html


@needs_yosys
def test_every_falsified_claim_is_a_problem_naming_the_step(tmp_path, capsys):
    site = hwdoc.build_study(_study(tmp_path, BAD_TOUR))
    probs = _tour_problems(site)
    text = "\n".join(f"{w} {t} | {r}" for w, t, r in probs)
    expect = [
        ("tour.toml:top", "width is 8, not == 9"),
        ("tour.toml:top", "lut is 42, not == 41"),
        ("tour.toml:top", "no_such_wire"),
        ("tour.toml:top", "43"),  # a number nothing backs
        ("tour.toml:lane-add", "acc_d evaluates to 8, not == 9"),
        ("tour.toml:lane-add", "count is 1, not == 2"),
        ("tour.toml:lane-add", "0 OR gate(s), not 1"),
        ("tour.toml:lane-add", "max_depth is"),
        ("tour.toml:lane-add", "acc_dd"),
        ("tour.toml:count-cone", "gates is 17, not == 16"),
        ("tour.toml:count-cone", "3 sentences"),
    ]
    for where, needle in expect:
        assert any(w == where and (needle in t or needle in r) for w, t, r in probs), \
            (where, needle, text)
    assert all(not s.ok for s in site.tour.steps)
    import os

    from agentsparse import cli

    os.chdir(site.root)
    assert cli.main(["doc", "--check"]) == 1
    out = capsys.readouterr().out
    assert "tour.toml:count-cone" in out and "tour: 3 step(s)" in out


def test_tour_file_errors_are_problems(tmp_path):
    (tmp_path / "tour.toml").write_text("[tour\n")
    site = SimpleNamespace(root=tmp_path, problems=[], point={}, overrides={}, modules={},
                           top="x", audit="", dossier="")
    t = tour.prepare(site, hwdoc.refs.Resolver())
    assert t is not None and "not valid TOML" in site.problems[0].reason
    (tmp_path / "tour.toml").write_text(
        '[tour]\npoint = { K = 5, Q = 1 }\n[[step]]\nid = "Bad Id"\n[[step]]\nid = "ok"\n'
        'title = "x"\nmodule = "nope"\nview = "sideways"\nnotice = "Hi."\nfsm_reg = "s"\n')
    site.problems, site.point = [], {"K": 4}
    tour.prepare(site, hwdoc.refs.Resolver())
    reasons = " | ".join(f"{p.where} {p.text} {p.reason}" for p in site.problems)
    for needle in ("tour.point gives K = 5", "Q tour.point names a parameter",
                   "step id must match", "nope not a module", "view must be one of",
                   'belongs to view = "fsm"'):
        assert needle in reasons, (needle, reasons)
    assert tour.path_of(tmp_path / "none") is None


def test_no_new_html_sinks_in_the_page_script():
    js = PAGE_JS.read_text()
    assert len(re.findall(r"\.innerHTML\s*\+?=", js)) <= INNER_HTML_SINKS  # += is a sink too
    for sink in ("outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert sink not in js
    end = js.index('document.addEventListener("DOMContentLoaded"')
    tour_js = js[js.index("// ── the guided tour"):end]
    assert "innerHTML" not in tour_js and "createElement" in tour_js
