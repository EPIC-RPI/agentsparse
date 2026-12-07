"""S5 (synchronous reset only) and S10, which since hardware-style 1.4 ("statements, not
lines", mandatory) counts statements: assignments (each target of a concatenated one apart),
branches (`if` / `else if`, `case` items, loops) and instances; declarations, unused-signal
sinks, elaboration guards and simulation-only statements are not counted. Ceilings: 120
for a module with logic, 200 for a purely structural one, set from the count over the
shipped RTL and the open studies (no module passing the 150/250-line rule fails)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import sv

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

HEADER = """// Module:     {name}
// Function:   Test module.
// Golden:     {golden}
// Latency:    {latency}
// Interfaces: see the port list
// Parameters: none

"""


def _write(tmp_path: Path, name: str, body: str, golden: str | None = None,
           latency: str = "combinational") -> Path:
    path = tmp_path / f"{name}.sv"
    path.write_text(HEADER.format(name=name, golden=golden or f"model/demo.py::{name}",
                                  latency=latency) + body)
    return path


def _found(path: Path, **kw) -> list[tuple[str, str]]:
    report = lint.lint_files([path], run_tools=False, **kw)
    return [(v.rule, v.message) for v in report.violations]


REG = """module {name} (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    output logic y
);
  logic y_q;
  always_ff @({sens}) begin
    if (!rst_n) y_q <= 1'b0;
    else y_q <= a;
  end
  assign y = y_q;
endmodule
"""


@needs_verilator
def test_synchronous_reset_is_clean(tmp_path):
    path = _write(tmp_path, "sync_rst", REG.format(name="sync_rst", sens="posedge clk"),
                  latency="1 cycle")
    assert _found(path) == []


@needs_verilator
def test_asynchronous_reset_is_s5(tmp_path):
    for k, sens in enumerate(("posedge clk or negedge rst_n", "posedge clk, negedge rst_n")):
        name = f"async_rst{k}"
        path = _write(tmp_path, name, REG.format(name=name, sens=sens), latency="1 cycle")
        found = _found(path)
        assert [r for r, _ in found] == ["S5"], found
        assert "asynchronous reset" in found[0][1] and "synchronous only" in found[0][1]


def _wiring(name: str, n: int, extra: str = "") -> str:
    """A structural module of 2n ports and n plain assigns: n statements."""
    ports = ",\n".join([f"    input  logic i{k}" for k in range(n)]
                       + [f"    output logic o{k}" for k in range(n)])
    assigns = "".join(f"  assign o{k} = i{k};\n" for k in range(n))
    return f"module {name} (\n{ports}\n);\n{extra}{assigns}endmodule\n"


def _count(path: Path) -> sv.Statements:
    from agentsparse.lint import tools, vtree

    tree = vtree.run(path, [path.parent], [path.parent], tools.find("verilator", "verilator"))
    mod = next(m for m in vtree.modules(tree.link, path, tree.meta) if m.name == path.stem)
    return sv.statement_count(mod)


def test_the_ceilings_are_the_contracts():
    text = (Path(__file__).resolve().parents[1] / "docs" / "contracts"
            / "hardware-style.md").read_text()
    assert sv.Ctx.max_module_statements == 120 and sv.Ctx.max_structural_statements == 200
    assert "at most `max_module_statements` (`[style]`, default 120) statements" in " ".join(
        text.split())
    from agentsparse import study

    assert study.DEFAULTS["style"]["max_module_statements"] == sv.Ctx.max_module_statements


@needs_verilator
def test_structural_module_up_to_200_statements_is_clean(tmp_path):
    path = _write(tmp_path, "wide_wiring", _wiring("wide_wiring", 200),
                  golden="none (structural)")
    assert sv.is_structural(sv.load(path, path.name).modules[0])
    assert _found(path) == []


@needs_verilator
def test_structural_module_over_200_statements_is_s10(tmp_path):
    path = _write(tmp_path, "wider_wiring", _wiring("wider_wiring", 201),
                  golden="none (structural)")
    found = _found(path)
    assert [r for r, _ in found] == ["S10"], found
    assert "structural module `wider_wiring` has 201 statements" in found[0][1]
    assert "ceiling 200" in found[0][1]


@needs_verilator
def test_module_with_logic_keeps_120(tmp_path):
    # 119 wiring assigns plus one with an operator: 120 statements, not structural
    ok = _write(tmp_path, "logic_120", _wiring("logic_120", 119, "  logic t;\n"
                                               "  assign t = i0 & i1;\n"))
    assert not sv.is_structural(sv.load(ok, ok.name).modules[0])
    assert _found(ok) == []
    path = _write(tmp_path, "logic_121", _wiring("logic_121", 120, "  logic t;\n"
                                                 "  assign t = i0 & i1;\n"))
    found = _found(path)
    assert [r for r, _ in found] == ["S10"], found
    assert "has 121 statements (121 assignments, 0 branches, 0 instances; ceiling 120)" \
        in found[0][1]


@needs_verilator
def test_a_function_is_not_structural_and_its_statements_count(tmp_path):
    fn = "  function automatic logic pass(input logic v);\n    return v;\n  endfunction\n"
    path = _write(tmp_path, "wiring_fn", _wiring("wiring_fn", 120, fn))
    assert not sv.is_structural(sv.load(path, path.name).modules[0])
    assert [r for r, _ in _found(path)] == ["S10"]


@needs_verilator
def test_the_ceiling_follows_the_study_or_the_flag(tmp_path):
    path = _write(tmp_path, "wiring_250", _wiring("wiring_250", 250),
                  golden="none (structural)")
    assert [r for r, _ in _found(path)] == ["S10"]
    assert _found(path, max_module_statements=300) == []


@needs_verilator
def test_lines_are_not_counted_statements_are(tmp_path):
    """Packing statements on one line pays nothing; spreading one over many costs nothing;
    a long port list and instance connections are no statements."""
    n = 130
    ports = ",\n".join([f"    input  logic i{k}" for k in range(n)] + ["    output logic y"])
    conns = ",\n".join(f"      .i{k}(i{k})" for k in range(n))
    inst = "".join(f"  leaf u_leaf{j} (\n{conns},\n      .y(t{j})\n  );\n" for j in range(2))
    body = (f"module wide_top (\n{ports}\n);\n  logic t0, t1;\n{inst}"
            "  assign y =\n      t0\n      &\n      t1;\nendmodule\n")
    path = _write(tmp_path, "wide_top", body)
    (tmp_path / "leaf.sv").write_text(
        HEADER.format(name="leaf", golden="model/demo.py::leaf", latency="combinational")
        + "module leaf (\n" + "".join(f"    input  logic i{k},\n" for k in range(n))
        + "    output logic y\n);\n  assign y = i0;\n  logic unused;\n  assign unused = "
        + "^{" + ", ".join(f"i{k}" for k in range(1, n)) + "};\nendmodule\n")
    assert _found(path) == []  # over 400 lines from `module` to `endmodule`
    assert _count(path).total == 3  # two instances and one assign
    # three statements on one line count three; a concatenated target counts each part
    packed = _write(tmp_path, "packs", """module packs (
    input  logic a,
    input  logic b,
    output logic x,
    output logic y,
    output logic z
);
  always_comb begin x = a; y = b; z = a ^ b; end
endmodule
""")
    cat = _write(tmp_path, "cat", """module cat (
    input  logic a,
    input  logic b,
    output logic x,
    output logic y,
    output logic z
);
  assign {x, y, z} = {a, b, a ^ b};
endmodule
""")
    assert _count(packed).assignments == 3 and _count(cat).assignments == 3


@needs_verilator
def test_branches_count_and_declarations_do_not(tmp_path):
    path = _write(tmp_path, "branchy", """module branchy (
    input  logic [1:0] s,
    input  logic a,
    output logic y
);
  localparam logic [1:0] TWO = 2'd2;  // a constant
  logic t;
  always_comb begin
    t = 1'b0;
    if (a) t = 1'b1;
    else if (s[0]) t = 1'b0;
    case (s)
      2'd0: y = t;
      TWO: y = ~t;
      default: y = a;
    endcase
  end
  if (TWO == 2'd3) begin : g_guard
    $error("never");
  end
endmodule
""")
    n = _count(path)
    # assignments: t (3), y (3); branches: if, else if, three case items; the guard none
    assert (n.assignments, n.branches, n.instances) == (6, 5, 0), n


@needs_verilator
def test_a_study_setting_max_module_lines_is_told_it_is_not_read(tmp_path):
    import shutil

    root = tmp_path / "s"
    shutil.copytree(Path(__file__).parent / "fixtures" / "lint" / "good_study", root)
    toml = (root / "study.toml").read_text().replace("max_module_statements = 120",
                                                    "max_module_lines = 150")
    (root / "study.toml").write_text(toml)
    report = lint.lint_study(root, run_tools=False)
    assert report.ok
    assert any("max_module_lines = 150 is no longer read" in n for n in report.notes)


@needs_verilator
@pytest.mark.parametrize("jump", ["return", "break", "continue"])
def test_statements_behind_a_jump_count(tmp_path, jump):
    """Verilator wraps a body with a jump in a JUMPBLOCK; its statements count (a
    function ending in `return` once counted 2)."""
    if jump == "return":
        body = """module jmp (
    input  logic [7:0] a,
    input  logic [7:0] b,
    output logic [7:0] y
);
  function automatic logic [7:0] f(input logic [7:0] p, input logic [7:0] q);
    logic [7:0] t;
    t = p + q;
    t = t ^ q;
    t = t - p;
    t = t & q;
    t = t | p;
    if (t[0]) t = ~t;
    if (t[1]) t = t + 8'd1;
    return t;
  endfunction
  assign y = f(a, b);
endmodule
"""
    else:
        body = f"""module jmp (
    input  logic [7:0] a,
    output logic [3:0] y
);
  always_comb begin
    y = '0;
    for (int i = 0; i < 8; i++) begin
      if (a[i]) {jump};
      y = y + 4'd1;
      y = y ^ 4'd3;
      y = y - 4'd2;
    end
  end
endmodule
"""
    n = _count(_write(tmp_path, "jmp", body))
    if jump == "return":  # 7 assignments in the body and the call's, 2 ifs
        assert n.assignments >= 8 and n.branches == 2, n
    else:  # y = '0, three in the loop, the jump; the loop and the if
        assert n.assignments >= 4 and n.branches == 2, n


@needs_verilator
@pytest.mark.parametrize("how", ["include", "macro"])
def test_logic_from_an_include_or_a_macro_gets_the_logic_ceiling(tmp_path, how):
    """The text outline sees no operator, Verilator's tree does."""
    assigns = "".join(f"assign y[{k}] = ~a[{k}];\n" for k in range(130))
    if how == "include":
        (tmp_path / "body.svh").write_text(assigns)
        inner = '`include "body.svh"\n'
    else:
        (tmp_path / "mac.svh").write_text("`define MANY(x, z) " + " ".join(
            f"assign x[{k}] = ~z[{k}];" for k in range(130)) + "\n")
        inner = '`include "mac.svh"\n  `MANY(y, a)\n'
    path = _write(tmp_path, "hidden", "module hidden (\n    input  logic [129:0] a,\n"
                  f"    output logic [129:0] y\n);\n{inner}endmodule\n")
    report = lint.lint_files([path], run_tools=False, include_dirs=[tmp_path])
    found = [v.message for v in report.violations if v.rule == "S10"]
    assert found and "has 130 statements" in found[0] and "ceiling 120)" in found[0], found


@needs_verilator
def test_a_ceiling_that_is_no_number_is_a_note(tmp_path):
    import shutil

    root = tmp_path / "s"
    shutil.copytree(Path(__file__).parent / "fixtures" / "lint" / "good_study", root)
    toml = (root / "study.toml").read_text().replace("max_module_statements = 120",
                                                    'max_module_statements = "lots"')
    (root / "study.toml").write_text(toml)
    report = lint.lint_study(root, run_tools=False)
    assert report.ok
    assert any("max_module_statements = 'lots' is not a whole number" in n
               for n in report.notes)
