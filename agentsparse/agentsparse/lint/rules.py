"""The rule table: what each rule id checks, how completely, where it stops, and since
which version of the style contract it can fail code.

``coverage`` is ``full`` (the rule as written is decided), ``partial`` (the decidable part
is checked; the rest is listed under ``limits``) or ``none``. When a case cannot be
decided statically it is not reported: lint prefers a miss to a false report.

:data:`VERSIONS` is the one record of when each rule could start failing code that passed
before (hardware-style.md, "Rule versions"): the contract version whose text first carried
the rule, then the later versions that made it reject more, each with what changed. A
change made between two version bumps is filed under the later one, so a study pinned
between them is told a rule may be new to it rather than not told. Versions before 1.0
count as 1.0 (the contracts were restated at 1.0). Loosenings are not listed: they never
stop a study.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STYLE_VERSION = "1.4"  # the version line of docs/contracts/hardware-style.md (a test compares)
# A planned opt-in mode (a newer rule's findings do not fail until the
# study opts in, shown as "not done") is not built yet: until it is, no rule change may add
# a finding to an existing study (tests/test_lint_rule_versions.py checks the list).
OPT_IN_BUILT = False


@dataclass(frozen=True)
class Rule:
    id: str
    coverage: str
    checks: str
    limits: str = ""

    @property
    def since(self) -> str:
        """The contract version whose text first carried the rule."""
        return VERSIONS.get(self.id, BASE)[0][0]

    @property
    def tightened(self) -> list[tuple[str, str]]:
        """``(version, what)`` of every later version that made the rule reject more."""
        return list(VERSIONS.get(self.id, BASE)[1:])


RULES: tuple[Rule, ...] = (
    Rule("P1", "full",
         "foreign profile only (`asp lint --files ... --profile foreign`, generated or "
         "third-party RTL): Verilator elaborates each file as its own top with its search "
         "directories (errors only; warnings, lint and style classes off); the profile runs "
         "P1, S6 (the ready-to-valid/payload paths, not the names), S13, S14 and S15 (an "
         "asynchronous reset driven straight by a module input is not reported: foreign "
         "code has no header to declare it registered) over every module of every file",
         "a module the files and -y directories do not hold is an error (give its file or "
         "directory); FIFO-style handshakes (`_write`/`_full_n`, `_read`/`_empty_n`) are not "
         "streams to S6: a write that follows full_n is that protocol's rule"),
    Rule("G1", "partial",
         "every SV module / HLS stage has `Golden: model/<file>.py::<function>` or "
         "`Golden: none (structural)`; a module claiming structural contains no process and no "
         "assign with an operator; the optional `Golden-timing: model/<file>.py::<function>` "
         "and `Testbench: tb/<dir>` tags are well formed (timing needs a golden function)",
         "whether the named function really mirrors the module is not decidable"),
    Rule("G2", "partial",
         "the golden file exists, defines the function (ast, not imported), and a "
         "model/test_*.py with a test function uses it; the same for a `Golden-timing:` "
         "function",
         "a use is a name or attribute reference; that the test exercises it is not checked"),
    Rule("G3", "partial",
         "SV: tb/<module>/test_<module>.py exists and uses the golden function, or, for a "
         "module naming a shared bench (`Testbench: tb/<dir>`), that directory exists in the "
         "study and one of its test_*.py uses the golden function; HLS: tb/hls/tb_<top>.cpp "
         "exists",
         "that every expected value comes from the golden function, and HLS vector files per "
         "stage (no file-name convention yet), are not checked"),
    Rule("G4", "partial",
         "walkthrough.md has a heading naming each module / stage, and the section mentions "
         "cycles (or `combinational`)",
         "'what it does' and 'why it is shaped this way' are not judged"),
    Rule("G5", "none", "testbenches never re-derive an expected value",
         "not decidable statically; left to review"),
    Rule("S1", "full", "one module per file; module name equals the file stem"),
    Rule("S2", "partial",
         "header comment block before any code with Module/Function/Golden/Latency/Interfaces/"
         "Parameters, one per line, none empty or repeated; Module names the module; with a "
         "study, every ALL_CAPS name in Parameters is in config.PARAMS (or, with [harness] "
         "name set, in that harness's parameter set: agentsparse.harness.parameter_macros) and "
         "every parameter macro the file uses is listed (by name or by macro); an Interfaces "
         "tag in the structured group grammar is checked (I1-I4: syntax, kinds, every port in "
         "exactly one group, names and globs are ports, kinds agree with valid/ready names "
         "and directions); a leading Latency expression names only listed parameters, module "
         "parameters or input ports (L1-L2)",
         "a free-form Interfaces tag (I5) is only reported as deprecated (a note); in such a "
         "header a Latency name finding is a note too; pulse versus level versus static is "
         "not judged; a missing Golden tag is reported as G1"),
    Rule("S3", "partial",
         "no `reg`/`wire`, no `always`, `always_latch`, `initial`, `final` (elaboration "
         "guards aside); no `<=` in always_comb. v1.3: an always_ff holds register loads, "
         "`if`/`else if`/`else` chains of them (nested too) and `for` loops; no `case`, "
         "`while`, task call or declaration. (b) every condition is a name: a signal, its "
         "negation, one bit at a constant index, a field, or a constant; (c) every value is "
         "a name: signals, constants, constant slices and fields, concatenations, "
         "replications, shifts by a constant, size and sign casts, a word of storage at a "
         "named address (`mem[raddr]`, packed or unpacked, constant tables too), or a "
         "counter step `x <= x + C` / `x <= x - C`; (d) a target is a register (a name, a "
         "constant slice or field, a concatenation of those) or a word of storage at a "
         "named or constant address (byte lanes `mem[a][8*b+:8]` in a loop), never inside "
         "a concatenation; (e) the reset test is the first condition of a chain at the top "
         "of the block and its branch loads constants; (f) one assignment per register per "
         "path: two statements of one path writing the same register (the whole variable, "
         "a write at an address, or the same select) is a finding. An inferred latch and a "
         "blocking assignment in always_ff are Verilator's LATCH and BLKSEQ (S11). Decided "
         "on Verilator's tree after linking (lint/vtree.py; `reg`/`wire` on the tokens)",
         "only the form is checked, not what a name holds; two writes at loop indices, or "
         "at a loop index and a constant, are taken as apart (no range arithmetic); "
         "functions are not inspected; per-lane logic as generate assigns (rather than "
         "procedural loops with temporaries) is review; needs Verilator (absent or broken: "
         "a gap); with --no-tools latches and blocking assignments go unreported"),
    Rule("S4", "partial",
         "names assigned in always_ff end in `_q`, except storage (an array written at an "
         "address); `_q` names are never driven combinationally; `_d` names are never "
         "registers; `a_q <= b_d` must pair stems; no `_d` is required of a register "
         "loaded from a named value",
         "active-low signals other than the reset cannot be recognised, so `_n` is not "
         "checked; stage-name prefixes are review"),
    Rule("S5", "partial",
         "always_ff is clocked on `posedge clk` and has no negedge (an asynchronous reset `negedge "
         "rst_n` is a violation: reset is synchronous only); the reset test is active-low `rst_n` "
         "(an active-high test `if (rst_n)` is a finding); a condition is a reset when its name is "
         "one by S5's list (the grammar [ap_|s_axi_][a|s](rst|reset)[n|_n|_ni|_b]; all but "
         "rst_n are reported as the wrong name), never because it contains a reset word "
         "(rst_done, reset_req, soft_rst)",
         "port names are not checked"),
    Rule("S6", "partial",
         "no `*_vld` / `*_rdy` ports, no bare `valid` / `ready` or `valid_in`-style names; for "
         "every stream a module drives (a `[stream]` group of its header, else `<p>valid` / "
         "`<p>ready` port pairs, AXI `tvalid`/`tready` included), neither valid nor a payload "
         "output has a combinational path from its ready input, through child instances too "
         "(yosys `read_slang`, flattened, bit by bit; lint/cone.py)",
         "needs yosys with read_slang (absent: a note, not checked); a stream the module "
         "receives is not checked (a sink's ready may follow its valid); an asynchronous "
         "memory read counts as depending on its address only; a module the files do not "
         "hold is looked for in the `-y` directories (--files mode) and a design slang "
         "still cannot elaborate (an unknown module) is a note; `<s>_data` is not required because "
         "streams may carry several payload fields (req_addr, req_beats in harness.md)"),
    Rule("S7", "partial",
         "a signal named *state / *fsm (with _q/_d/_next) used as a case selector or compared with "
         "a constant is declared with an enum type; v1.3: its register `x_q` loads only `x_d` (or "
         "a reset constant), `x_d` is set in an always_comb holding exactly one `case (x_q)`, and "
         "no `if` of that block refers to `x_q` in its condition (a compare, `inside`, a bit); a "
         "reverse case (a constant selector over state bits) is a finding; a state case without "
         "`unique` or a `default` arm is a note (round 2 deferred making it a finding)",
         "state machines under other names are not recognised; the default copy `x_d = x_q` and "
         "the value of the default arm are review"),
    Rule("S8", "partial",
         "no literal other than 0, 1, 2 in declaration sizes, port widths, expressions, case "
         "items, sized-literal widths or cast widths; every localparam / parameter has a comment "
         "(same line, the line above, or its commented group); a header parameter defaulting to "
         "a params.svh macro needs none",
         "0, 1 and 2 are accepted everywhere; localparam and typedef right-hand sides are "
         "definitions and are not scanned; function and task bodies are not inspected; an "
         "unsized based literal (`'h5A`) is not counted"),
    Rule("S9", "partial",
         "(a) no instance of a known Xilinx/Intel primitive or IP core; (b) an intent attribute "
         "(ram_style, rom_style, use_dsp, use_dsp48, srl_style, shreg_extract, async_reg, "
         "fsm_encoding, ramstyle, romstyle, multstyle) has a reason comment (`// why: <reason>` or "
         "`// asp-vendor: <reason>`, its line or the line above), a steering attribute "
         "(dont_touch, keep_hierarchy, max_fanout, mark_debug, syn_*) is a finding; (c) storage of "
         "words (a vector of single bits is none) (an array written at an address in always_ff, or "
         "an array of words registered word by word and addressed by a signal) of more than 1,024 "
         "bits (packed and unpacked dimensions counted, at the module's elaborated parameters) "
         "stands in a memory module of its own or is a register bank, and the storage arrays of a "
         "module beside other logic hold at most 1,024 bits in all; a packed array written at an "
         "address inside that allowance is a note (flip-flops, by yosys; a Vivado run on both "
         "forms decides whether it becomes a finding) (reset, declared with a `register "
         "bank` comment; listed in a note with its flip-flop count); (d) a memory module holds one "
         "unpacked array, one write at an address (a loop only over byte lanes) (named conditions, "
         "byte lanes), read registers loading a word (directly or through a name assigned from the "
         "array) or combinational reads, v1.4: an output register loading a read register (one "
         "each) and read-valid flags loading a read register's enable or the flag before, "
         "assigns that only connect those or tie an output to 0 (a 1-bit one to 0 or 1); no "
         "reset but a flag's, other register, always_comb, instance or function; (e) "
         "an array of words registered from a next-state array that combinational code writes at "
         "an address is a finding at any size, unless the module reads the array whole (v1.4: "
         "every read is the whole array assigned as it is to an output port, or the default "
         "copy into a next-state array that only its registering reads; decided from the "
         "code; a declared register bank read whole may be unreset); (f) a source with the name "
         "and bytes of a file of "
         "the installed package's harness/lib/rtl/ is exempt from (c)-(e) wherever it is linted "
         "from, and there a mark_debug attribute or an xpm_* instance with an `// asp-vendor: "
         "<reason>` comment is a waived finding",
         "the primitive list is finite; instances, storage and copies are read from Verilator's "
         "tree, sizes from its width-resolved tree (a file Verilator rejects has no sizes: a note, "
         "no storage-size finding); attributes from the tokens; storage reached only through a "
         "function or task is not seen; an instance that enlarges a module's parameters is not "
         "seen (the size is the module's at its defaults); flip-flops read through an address "
         "multiplexer under other syntax (the netlist view) are not counted; read whole: any "
         "other read (a word, another name, an expression, a condition, an instance port, a "
         "function, the next-state array read elsewhere) is not followed and keeps the "
         "finding"),
    Rule("S10", "full",
         "v1.4: statements on Verilator's tree, at most [style] max_module_statements "
         "(default 120; `--max-module-statements` without a study): assignments (each "
         "target of a concatenated one apart; procedural and continuous, function bodies "
         "too), branches (`if`, `else if`, each `case` item, each loop) and instances; "
         "declarations, unused-signal sinks (every target named *unused*), elaboration "
         "guards and simulation-only statements are not counted, nor is the shape of a "
         "generate block (its contents count once, as written); a purely structural module "
         "(no process, no function or task, every assign plain wiring with no operator; "
         "instances allowed; judged on the text and on Verilator's tree, so logic from an "
         "include or a macro counts) may have up to 200, decided from the code; a nested "
         "`?:` is one statement",
         "a generate loop's body counts once, not per iteration; both branches of a "
         "generate `if` count"),
    Rule("S11", "full",
         "Verilator --lint-only -Wall clean (each file as its own top, gen/ included, sibling "
         "modules found by -y; in --files mode also the directories of the other arguments and "
         "every `-y DIR`; the packages a file names are found there by name and given ahead of it "
         "in dependency order, lint/pkgs.py); verible-verilog-format leaves the file unchanged; "
         "every `verilator lint_off` has a reason (same comment or the comment line above)",
         "tool halves are skipped with a note when the tool is absent, when verible is older than "
         "v0.0-3667 (commit 2024-06-10; its formatting differs), or when verible cannot parse the "
         "file (`syntax error`); a file verible reads but reports it cannot format (a complaint on "
         "stderr, the input echoed unchanged, exit 0) is a note naming the file, verible's message "
         "and the escape (`// verilog_format: off` ... `on` around the construct), not a finding"),
    Rule("S12", "partial",
         "files under gen/ carry a GENERATED marker in their first lines; no file outside gen/ "
         "claims to be generated; no params.svh / params.h outside gen/",
         "that gen/ matches config.py (the parameter mirror) is the regression's job"),
    Rule("S13", "partial",
         "on Verilator's elaborated tree (--json-only): no signed operand in an unsigned `*`, "
         "`/`, `%`, `<`, `<=`, `>`, `>=` (the operation is unsigned when any operand is); no "
         "`>>` on a signed value (`>>>` is arithmetic); no `+`/`-` computed at its operands' "
         "width into a variable that is zero-extended elsewhere (a lost carry)",
         "needs Verilator; an operand reached through a function, a struct field or a part "
         "select is not followed; a carry lost into a port, or widened by a concatenation "
         "with something other than zeros, is not seen; an explicit narrowing cast is not "
         "checked (casts are how truncation is made deliberate); a loop index (a `for` "
         "loop's variable, a genvar) is not taken as signed, so `i < N` with an unsigned "
         "bound is how loops are written, while any other `int` / `integer` value is "
         "signed"),
    Rule("S14", "partial",
         "on the flattened yosys netlist: no register without a reset in the combinational "
         "cone of a stream's valid or ready output (control state), unless the output does "
         "not depend on it on the first cycle after reset (a reset register masks it: "
         "`v_q ? (1 << ch_q) : '0` with `v_q` reset to 0; three-valued evaluation, "
         "lint/xreset.py); a `Latency:` that says "
         "registered has no output (a stream's ready aside) with a combinational path from "
         "an input",
         "needs yosys with read_slang; control state outside a valid/ready cone (a flag "
         "table, a state register driving only data) is not recognised: random initial "
         "state in simulation and asp prove find those; a flip-flop with an asynchronous "
         "reset connected counts as reset (S15 checks what drives it); a masked register "
         "is not followed further: whether it is written before the mask opens is a "
         "sequence (simulation, asp prove)"),
    Rule("S15", "partial",
         "on the flattened yosys netlist, when the design holds a vendored cell: every "
         "asynchronous reset or set pin of a flip-flop is driven straight by a flip-flop "
         "output, a constant, or a module input the header declares a registered reset (an "
         "`Interfaces:` group whose note says registered); never by combinational logic "
         "(`rst_n & ~soft_reset`) or an undeclared input. asp_rst_bridge provides the "
         "register (docs/library.md)",
         "needs yosys with read_slang; a declared registered input is taken on the header's "
         "word; checked per module, so a module and its parent both report an undeclared "
         "input that reaches the same pin"),
    Rule("S16", "partial",
         "ADVISORY (reported, never failing): a module showing two or more signs of more "
         "than one responsibility, on Verilator's tree: a Function text of 80 words or "
         "more; 4 or more independent state groups (cycles of the register graph, "
         "packed-struct fields counted apart, through always_comb and assigns, not "
         "through child instances, a hold left out however written: `x_d = x_q`, `else "
         "x_d = x_q`, the `x_q` arm of a `?:` (a reading beyond the text's `x_d = x_q`, "
         "pending the style revision, Q10)); 3 or more pipeline-stage valid bits "
         "computed in one always_comb; 15 or more instances, processes and logic assigns "
         "at the module's own level (lint/responsibility.py); the message asks for named sub-units",
         "measures, not a judgement: a register bank (CSR) or a shell's glue has many "
         "state groups or streams and one job (stream count is reported, not counted); a "
         "stage valid bit is recognised by name (v, valid, *_v, *_valid, *_vld); state "
         "inside functions is not seen; needs Verilator (absent: not reported)"),
    Rule("S17", "full",
         "v1.4: a module that uses a package names its items as `pkg::name`; a package "
         "import (`import pkg::*` or `import pkg::name`) in a module's header or body, or at "
         "the top of its file, is a finding (the design browser draws state machines from "
         "yosys's reading, and yosys rejects an import); imports inside a package and DPI "
         "imports are not judged; read from the tokens"),
    Rule("H1", "partial",
         "stage functions (defined in hls/*.h) have at most 80 lines of code; no function other "
         "than the top is defined in a .cpp",
         "'one function per pipeline stage' is a design judgement"),
    Rule("H2", "partial",
         "every stage function is preceded by a comment with Stage/Function/Golden/Latency/"
         "Interfaces/Parameters; Stage names the function; Parameters checked against "
         "config.PARAMS as for S2; Interfaces in the group grammar and a Latency expression "
         "checked as for S2, the stage's parameters (and `return`) standing for ports",
         "as for S2; parameter directions are known only for by-value and const arguments, "
         "and a signature the parser does not follow leaves the port checks out"),
    Rule("H3", "full",
         "no ap_*/hls_* vendor header (except through *compat*) and no `#pragma HLS` or "
         "`_Pragma(\"HLS ...\")` in the core headers; every func/label location in "
         "directives.tcl names an existing function and loop label"),
    Rule("H4", "full",
         "the top function holds only interface pragmas, stream declarations, calls to stage "
         "functions and `return;`"),
    Rule("H5", "partial",
         "no int, long, short, unsigned, signed or char in the core and the top",
         "loop induction variables, template parameter lists, sizeof and static_assert are "
         "exempt; the compatibility header is exempt"),
    Rule("H6", "partial",
         "every outermost loop of a stage that is not HLS_UNROLL()ed has a label; every labelled "
         "loop's target II is stated in the stage header (a header line naming the label and II)",
         "which loops 'matter for timing' is approximated by 'outermost, not unrolled'"),
    Rule("H7", "none", "the core compiles with plain g++ and passes its testbench",
         "the regression's job (asp regress), not lint's"),
    Rule("WAIVER", "full",
         "every [style] waivers entry names a file, a known rule id and a reason"),
)

BY_ID = {r.id: r for r in RULES}

BASE: tuple[tuple[str, str], ...] = (("1.0", "the rule"),)
# rule id -> ((version, what), ...): the version the rule entered, then each tightening.
# Every rule of RULES not named here entered at 1.0 and was never tightened.
VERSIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "P1": (("1.2", "the foreign profile"),),
    "S3": (("1.0", "the rule"),
           ("1.3", "a clocked block loads named values under named conditions: one "
                   "assignment per register per path, the reset test first, no `case`")),
    "S4": (("1.0", "the rule"),
           ("1.3", "`a_q <= b_d` stems paired position by position in a concatenation")),
    "S5": (("1.0", "the rule"),
           ("1.3", "a reset is any name of S5's list, every one but `rst_n` the wrong "
                   "name; an active-high test of `rst_n` is a finding")),
    "S6": (("1.0", "the rule"),
           ("1.1", "the payload too, decided across the hierarchy on yosys's netlist")),
    "S7": (("1.0", "the rule"),
           ("1.3", "one `case (x_q)` in the block that sets `x_d`, no `if` over the state "
                   "there, the state register loads only `x_d`; a reverse case")),
    "S9": (("1.0", "the rule"),
           ("1.1", "an array of words registered word by word and read at an address is "
                   "flip-flop storage"),
           ("1.3", "storage by size (1,024 bits beside other logic), the memory-module "
                   "template, the whole-array copy at any size, attributes with a reason")),
    "S10": (("1.0", "the rule"),
            ("1.4", "statements, not lines: 120 (200 structural); a module under 150 lines "
                    "may hold more")),
    "S13": (("1.1", "the rule"),),
    "S14": (("1.1", "the rule"),),
    "S15": (("1.1", "the rule"),),
    "S16": (("1.1", "the rule (advisory: it never fails)"),),
    "S17": (("1.4", "the rule"),),
}


def version_key(version: str) -> tuple[int, ...]:
    """``"1.3"`` -> ``(1, 3)``; a version before 1.0 counts as 1.0, text that is no
    version as 0."""
    nums = tuple(int(x) for x in re.findall(r"\d+", str(version))[:2]) or (0,)
    return max(nums, (1, 0)) if nums != (0,) else (0,)


def newer_than(rule_id: str, version: str) -> list[tuple[str, str]]:
    """The ``(version, what)`` entries of ``rule_id`` later than ``version``: the rule's
    arrival or a tightening that code passing at ``version`` never met."""
    at = version_key(version)
    return [(v, what) for v, what in VERSIONS.get(rule_id, BASE) if version_key(v) > at]


def last_change(rule_id: str) -> tuple[str, str]:
    """The newest ``(version, what)`` of ``rule_id``: its arrival or last tightening."""
    return VERSIONS.get(rule_id, BASE)[-1]


def table() -> str:
    lines = []
    for r in RULES:
        lines.append(f"{r.id:<6} {r.coverage:<8} {r.checks}")
        if r.limits:
            lines.append(f"{'':<15} limits: {r.limits}")
        hist = "; ".join(f"tightened {v}: {what}" for v, what in r.tightened)
        lines.append(f"{'':<15} since {r.since}" + (f"; {hist}" if hist else ""))
    return "\n".join(lines)
