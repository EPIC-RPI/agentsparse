# Understandable-hardware contract

Version 1.4. Its history is at the foot of this file.

## Digest

*A reading aid, not contract text: the sections below are what the tools check, and
they win wherever this digest is shorter or differs.*

- **Readable by a researcher at "pipelined RISC-V" level**, and mirroring the golden model:
  every module or HLS stage names its golden function, which has its own test, and its
  bench checks bit-exact agreement with it ("Golden mirror", G1-G5).
- **One module, one job:** one module per file named after it, a header block stating
  module, function, golden, latency, interfaces and parameters (S1, S2, "Header grammar"),
  and a size ceiling counted in statements (S10).
- **Recognisable forms:** synchronous active-low reset `rst_n`; `always_ff` loads named
  values and computes nothing; registers named `_q`, next values `_d`; state machines with
  enum types; storage written in the forms synthesis infers; no vendor primitives
  (S3-S9).
- **Streams are valid/ready** with stated rules on naming and control state (S6, S14).
- **No magic numbers** beyond 0, 1, 2; parameters come from the generated header (S8, S12).
- **Clean tools:** Verilator lint and the Verible formatter (S11), sign and width checks
  on the elaborated tree (S13).
- **Checked by `asp lint`** as far as each rule can be decided (`asp lint --rules` says how
  far); the rest is a review obligation. A violation fails `asp regress`; a waiver names
  the file and a reason and is printed in the dossier ("Waivers").
- **Code the study did not write** is checked for bugs, not restyled (the foreign profile).
- **Rule versions:** each rule records the version it entered and was tightened in
  ("Rule versions").

**Proposed, not yet adopted:** a bundle of streams, `[stream x N]`
(I2, I4), for a group of N valid/ready streams in one packed port group (the linear
engine's lane and weight streams); a finding on it is S2, as for any group.

The reviewed source of a unit, SystemVerilog or HLS C++, must be something a researcher at
"pipelined RISC-V" level can read and explain, and its structure must mirror the golden
model. These rules are checked by `asp lint` as far as they can be decided statically
(`asp lint --rules` lists how completely each rule is checked and where the check stops);
the rest is a review obligation, marked below. A violation fails `asp regress`. A study may
waive a rule for a named file in `study.toml` (`[style] waivers`, see Waivers), with a
reason, and the waiver is printed in the dossier.

The aim is that an agent cannot hand over a large, plausible, unexplainable design: every
piece is small, states what it does, and is tied to a Python function with its own test.

Rules marked "pending review" state the recommended option of an open decision; the
rest of the contract is settled.

## Principles

The rules below follow from these. Where a rule and a principle seem to disagree, the
principle says what the rule meant.

1. **The reader comes first.** A reader asks five questions of a module: what state is
   there, when does it change, what is computed, how many cycles does it take, what does it
   connect to. A rule belongs here if it makes one of them easier to answer or prevents a
   bug.
2. **Write each thing in the form the tools recognise.** A memory, a counter, a state
   machine and a stream each have a form that synthesis and the framework's analyses
   identify. Where the reader's preferred form and the recognised form differ, the
   recognised form wins and a name or a comment serves the reader.
3. **A clocked block says when; combinational code says what.** A clocked block says when
   a register loads and from which named value; it computes nothing.
4. **One module, one job.**
5. **Anything two modules must agree on is written once.**
6. **A limit of the checker is not a rule.** Where lint cannot judge a form it says so; it
   does not call the form wrong.
7. **Code the study did not write is checked for bugs, not restyled** (the foreign
   profile, below).

## Deferred to later rounds

Not in this version, so not to be read into it: a `Kind:` tag and the one-job signs (S16
stays advisory); packages, structs and arrays for shared numbers and buses (S17 settles
only how a module names a package's items); a tier for adopted code; `unique` and a
`default` arm on every `case` (S7's state case: notes now); a review of named-only
conditions; delay names `x_q2` (S4 flags them today); data-register resets; flip-flop
storage judged on the netlist; binding the framework's own shell and library RTL; a
wildcard import of the unit's own package in the module header (S17 forbids every import
until the design browser draws state machines under slang).
Waiting for a Vivado run on both forms (decided 2026-11-26): whether a packed array written
at an address inside the 1,024-bit allowance becomes a finding (a note until then, its
cost measured with yosys only).

## Golden mirror (both flavors)

- **G1** Every hardware module (SV) or stage function (HLS) names its golden function in its
  header: `Golden: model/<file>.py::<function>`. Purely structural pieces (a top that only
  wires children, a FIFO from the harness library) write `Golden: none (structural)`; such a
  module contains no process (`always_*`) and no `assign` with an operator. A header may add
  one optional line `Golden-timing: model/<file>.py::<function>` naming a second golden
  function for the module's cycle timing (for example `job_cycles` next to `replay_job`); it
  needs a `Golden:` function. Lint cannot judge whether the function really mirrors the
  module. A golden function the study takes from another study (study.md, `[[depends]]`;
  *added 2026-11-27*) is named through its vendored copy under `model/` (the pin's `copy`),
  which G2 reads as any other model file, and the tests may read the pinned snapshot
  through `flow.depends.pinned`; a `Golden:` naming a file outside `model/` is not
  accepted.
- **G2** Each named golden function, and each `Golden-timing:` function, exists (defined in
  the named file, not imported) and is used by a test function in `model/test_*.py`. Lint
  does not check that the test exercises it.
- **G3** Each SV module with a golden function has its own testbench
  `tb/<module>/test_<module>.py` that takes every expected value from that function. Cells
  that share one generic testbench declare `Testbench: tb/<dir>` in the header instead; the
  directory exists inside the study and one of its `test_*.py` uses the module's golden
  function. HLS stages are covered by the C testbench `tb/hls/tb_<top>.cpp` reading golden
  vectors, generated per point by `model/gen_vectors.py` into
  `build/<point>/vectors/<case>/` with at least one array file per stage named after the
  stage (`<stage>_ref.bin`). Vectors are never committed, so an overridden point cannot read
  stale ones. Lint checks the testbench files, not the vector files.
- **G4** `walkthrough.md` has one section per module or stage, headed by its name, covering
  what it does, why it is shaped this way, and its timing in cycles. Lint checks the heading
  and that the section states cycles (or `combinational`); the rest is review.
- **G5** Testbenches never re-derive an expected value. Review obligation; lint does not
  check it.

## SystemVerilog

- **S1** One module per file; module name equals the file stem.
- **S2** Header comment block at the top of every file, before any code, with these tags,
  one per line, none empty or repeated: `Module:` (the module's name), `Function:` (one or
  two sentences), `Golden:` (G1), `Latency:` (cycles from input accepted to output valid,
  or `combinational`; may lead with an expression, L1-L2), `Interfaces:` (each port group
  and its handshake, in the group grammar I1-I5), `Parameters:` (which `config.py` names it
  uses). Untagged comment lines continue the tag above; an empty comment line ends it.
  Optional tags: `Golden-timing:` (G1) and `Testbench:` (G3).
  `Parameters:` is a comma-separated list of `config.py` names (a parenthetical note after
  a name is allowed), or `none`. Lint checks that each listed name exists in `PARAMS` and
  that every parameter macro the file uses is listed. In a study with `[harness] name` set,
  the harness's parameter names (`BEAT_W`, ...) are valid in `Parameters:`, and the
  harness's header macros (`` `MP_BEAT_W``) count as used parameters: list either the name
  or the macro (harness.md).
- **S3** The clocked block holds storage. `logic` only. Combinational logic in
  `always_comb` or `assign`; an `always_comb` assigns every name on every path (no
  latches). No `always @`, no `always_latch`, no `initial` or `final` in synthesizable code
  (an elaboration guard, a generate `if` whose body is `$error` / `$fatal`, is not code).
  An `always_ff` block says when each register loads and from which named value; it
  computes nothing. The storage elements are four: a register, a counter, a shift
  register and a memory port. A counter's step by a constant and a shift register's move
  are part of the element, and a chain that chooses between named values
  (`if (sel) y_q <= a_q; else y_q <= b_q;`) is part of the when. *Reason:* the reader finds every "when" in one place and every "what"
  under a name that also shows in a waveform, and synthesis sees enable, clear and reset
  in the form it maps to the flip-flop's own pins. In detail:

  - (a) **Statements.** An `always_ff` holds register loads `x <= v;`, `if` / `else if` /
    `else` chains of them (nested if need be), and `for` loops of those with constant
    bounds. No `case` (a selection by value is computed in `always_comb` and loaded by
    name), no `while`, no task call, no declaration but a loop's own index.
  - (b) **Conditions are names.** A condition is a signal, its negation (`!en`, `~en`),
    one bit of a signal at a constant index (`be[b]` in a loop over `b`), a field of a
    struct signal, or an elaboration-time constant. An expression (`a && b`,
    `state_q == RUN`, `cnt_q == LAST`) is given a name first, in an `assign` or
    `always_comb`, and the name is tested.
  - (c) **Values are names.** The value loaded is a signal, a constant, a constant slice
    or field of a signal, a concatenation or replication of those, a shift by a constant,
    a size or sign cast; a word of storage, or of a constant table (a ROM), at a named
    address (`mem[raddr]`, `ROM[raddr]`, also a
    constant slice of the word, and whether the array is packed or unpacked); or a
    counter's step by a constant, `x <= x + C` / `x <= x - C` with the same `x` on both
    sides (a constant slice too: `c_q[3:0] <= c_q[3:0] + 1'b1`). A word of storage is a
    word of an array the module writes at an address or registers in a clocked block, or
    of a constant table; selecting a word of an input port or of an array driven by
    assigns (`words_i[sel]`) is a multiplexer. Everything else, a sum of two signals, a `?:`, a comparison, a saturating or
    wrapping step, a select at a computed index, is computed in combinational code under a
    name and loaded by that name. So a counter's step and clear and a shift register's
    move may stand in the clocked block; any other feedback is computed in
    `always_comb`.
  - (d) **Targets.** A register (a name, a constant slice or field of it, a
    concatenation of those) or a word of storage at a named address (`mem[waddr] <=`, a
    byte lane `mem[waddr][8*b +: 8] <=` in a loop over `b`). An address is a signal, a
    constant slice or field of one, or an elaboration-time constant; the index of a
    constant-bound `for` loop counts as a constant in any slice or index
    (`dly_q[i] <= dly_q[i-1]`): `mem[waddr + 1]` or `x[lane*B +: B]` with `lane` a
    signal names the address first. A word of storage is written on its own, never
    inside a concatenation.
  - (e) **Reset first.** The synchronous reset (S5) is the first condition of a chain at
    the top of the block, and its branch loads constants (`for` loops of them too). A
    reset test deeper in a chain is a finding. Registers that are not reset (data,
    storage) are loaded in chains of their own, in the same block or another: inside a
    reset chain the reset becomes part of their clock enable (review; lint does not judge
    it).
  - (f) **One assignment per register per path.** No two statements that can run in the
    same cycle write the same register or storage word; priority is written with
    `else`. *Reason:* with two separate `if`s the later one wins, which no reader sees.
    Lint takes two writes as the same when one writes the whole variable, one writes at
    an address, or both have the same select; two writes at loop indices, or one at a
    loop index and one at a constant, are taken as apart.

  ```systemverilog
  // accepted: a priority chain of named conditions, nested where it helps
  always_ff @(posedge clk) begin
    if (!rst_n)   cnt_q <= '0;
    else if (clr) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + CW'(1);
  end
  always_ff @(posedge clk) begin
    if (!rst_n)        s1_valid_q <= 1'b0;
    else if (in_ready) s1_valid_q <= in_valid;
  end
  always_ff @(posedge clk) begin        // data: not reset, a chain of its own (e)
    if (in_ready) begin
      s1_last_q <= in_last;
      if (in_valid) s1_prod_q <= prod;  // prod is an assign above
    end
  end

  // rejected
  always_ff @(posedge clk) begin
    if (clr) cnt_q <= '0;
    if (inc) cnt_q <= cnt_q + CW'(1);   // (f) two writes on one path: inc wins
    if (state_q == RUN && beat_ok)      // (b) a condition computed here
      acc_q <= acc_q + step;            // (c) a value computed here
  end
  ```

  The v1.2 forms (`x_q <= x_d`, a bit-move, a counter step, a registered read) are named
  values and stay accepted; nothing needs rewriting unless a rule above rejects it (the
  two-group counter, a whole-array copy under S9, a state machine under S7). Per-lane
  logic is best a `generate` loop of assigns or a small lane module rather than a
  procedural loop with temporaries, so each lane's signals exist by name (review; lint
  does not judge it).
  Lint decides S3 on Verilator's tree after linking; an inferred latch and a blocking
  assignment in `always_ff` are Verilator's LATCH and BLKSEQ (S11).
- **S4** Registers end in `_q`. A signal whose only use is to be one register's next value
  ends in `_d` and has that register's stem (`cnt_q <= cnt_d;`); a register loaded from a
  value that means something else or has another reader needs none (`s1_prod_q <= prod;`,
  a pulse `done_q <= finish;`, a step `beat_nx` that two registers load). Lint checks the
  names that end in `_d`; which signals should is review. *Reason:*
  `_q` tells the reader what is state in the source, a waveform and a timing report; a
  `_d` that only renames another signal tells nothing. A module output may be the
  register itself through `assign out = x_q;`. Storage (an array a clocked block writes at
  an address) is named for what it holds and needs no suffix (`mem`, `kbuf`; `_q` on it is accepted); a register
  bank whose words are reset (S9) may keep `_q` (`regs_q`). Active-low signals end in
  `_n`. Lint checks that every other name assigned in `always_ff` ends in `_q`, that no
  `_q` is driven combinationally, that no `_d` is a register, and that `a_q <= b_d` pairs
  the stems (also position by position in `{a_q, b_q} <= {a_d, b_d}`); `_n` on signals other than the reset, and a stage name in front of a
  pipeline register (`table_v_q`), are review.

  ```systemverilog
  // accepted
  logic [W-1:0] mem[WORDS];        // storage: no suffix
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    s1_prod_q <= prod;             // a stage register: no s1_prod_d needed
  end

  // rejected
  always_ff @(posedge clk) begin
    stage <= prod;                 // a register without _q
    cnt_q <= next_d;               // a _d of another stem
  end
  ```
- **S5** Clock is `clk`. Reset is `rst_n`, active low and synchronous, with no exception:
  every `always_ff` is `always_ff @(posedge clk)`, and a block that resets a register
  tests `if (!rst_n)` inside it (`if (rst_n) x_q <= '0;` is an active-high test of the
  wrong polarity and a finding). Lint takes a condition for a reset when its name is a
  reset by this list, the names of the grammar `[ap_|s_axi_][a|s](rst|reset)[n|_n|_ni|_b]`
  (a bracket is optional, `|` separates choices; `rst_n`, the vendored cells' `rst_ni`,
  `rst`, `reset`, `resetn`, `rst_b`, `srst`, `aresetn`, `arst_n`, `ap_rst`, `ap_rst_n`,
  `s_axi_aresetn` among them); every name but `rst_n` is reported as the wrong name. A
  name that only contains a reset word (`rst_done`, `reset_req`, `soft_rst`) is an
  ordinary condition; an
  asynchronous reset (`negedge rst_n` in the sensitivity list) breaks the rule (the ASAP7
  flow maps only synchronous-reset flops). Do not wrap an `always_ff` header in
  `` `ifdef`` to select a reset style; the formatter cannot parse it and silently skips the
  file. *Amended 2026-11-23, mixing reset styles:* the vendored library cells
  (PULP `common_cells`, `axi`) keep their asynchronous active-low `rst_ni`; S5 binds a
  study's own flops only. An asynchronous reset pin must be driven straight by a flip-flop
  output, or by a module input the header declares a registered reset (an `Interfaces:`
  group whose note says `registered`, e.g. `reset [level]: rst_ni (registered: the
  shell's reset register)`), never by combinational logic: `rst_n & ~soft_reset` on
  `rst_ni` can glitch a cell into reset between clock edges. The unit top provides the
  register once with the library's `asp_rst_bridge` (`rst_n` in, `rst_ni` out, one cycle
  late) and connects every vendored cell's `rst_ni` to it; a soft reset is gated in front
  of the bridge. That driving rule is **S15** (below).
- **S6** Streams use `<name>_valid`, `<name>_ready` and one or more payload fields
  `<name>_<field>`; `<name>_data` is the conventional name when there is one field, and
  `<name>_last` marks the end of a frame where framed. The harness request stream
  (`req_addr`, `req_beats`, `req_tag`) conforms. A transfer happens when valid and ready are
  both high. Valid never depends combinationally on ready of the same stream. *Amended
  2026-11-22:* nor does the payload of a stream the module drives (it must hold while
  valid waits), and lint decides both on the flattened design through child instances
  (yosys `read_slang`, `lint/cone.py`), for every `[stream]` group of the header.
- **S7** A state machine is a typed `enum` with named states, one `case` and a
  register. The state register `x_q` loads only `x_d` (and its reset constant); `x_d` is
  set in one `always_comb` that holds exactly one `case (x_q)`, with an item per state
  holding everything that state does. Write it `unique case` with a `default` arm that
  returns to the reset state; lint notes a state case without them (round 2, v1.4, kept
  the two keywords as notes: making them findings is deferred). A reverse case over one-hot state bits
  (`unique case (1'b1)`, items `state_q[IDLE_B]: ...`) is not this form and is a finding:
  write a one-hot machine as an enum with one-hot codes (`fsm_encoding` with a reason
  if wanted). No `if` of that block tests `x_q` in any form (`if (state_q == IDLE && start)`,
  `if (state_q inside {A, B})`, `if (state_q[0])`); an output decoded from the state,
  `busy = (state_q != IDLE);`, is no test. The
  state machine's other registers are loaded in the clocked block from names the case
  sets (their `_d`, or an event such as `job_go`); either keeps what a state does in its
  case item. *Reason:* the reader finds a state by its label and sees all its exits
  together. Lint recognises state registers named `*state` or `*fsm` (with `_q`, `_d` or
  `_next`) that are a `case` selector or compared with a constant; others are review, and
  so is the default copy `x_d = x_q;` ahead of the case and the value of the `default`
  arm.

  ```systemverilog
  // accepted                                   // rejected
  always_comb begin                             always_comb begin
    state_d = state_q;                            state_d = state_q;
    unique case (state_q)                         if (state_q == IDLE && start) state_d = LOAD;
      IDLE:    if (start) state_d = LOAD;         else if (state_q == LOAD && last) ...
      LOAD:    if (last)  state_d = SUM;        end                    // which state is this?
      default: state_d = IDLE;
    endcase
  end
  ```
- **S8** No magic numbers: widths and sizes come from `gen/params.svh` or from `localparam`s
  derived from it, each with a comment. Lint accepts the literals 0, 1 and 2.
- **S9** Memories, storage and vendor code. *Reason:* a memory in the form synthesis
  infers maps to RAM on the FPGA and to a macro or flops on ASAP7, and shows as one named
  block in every resource report; a memory built from flip-flops costs a flip-flop per
  bit and a multiplexer per word (an 8 x 32 register file written by index gave 3 LUT RAM
  cells in yosys; the same file copied whole through `_d`, 256 flip-flops and 110 LUTs).
  In detail:

  - (a) **Vendor primitives.** No vendor primitive or IP instance (UNISIM cells, `xpm_*`,
    vendor cores) in a study's RTL.
  - (b) **Attributes.** An attribute that states which element is meant (`ram_style`,
    `rom_style`, `use_dsp`, `use_dsp48`, `srl_style`, `shreg_extract`, `async_reg`,
    `fsm_encoding`; Intel `ramstyle`, `romstyle`, `multstyle`) is allowed with a one-line
    reason in a comment on its line or the line above, `// why: <reason>`; without one it
    is a finding. An attribute that steers the implementation (`dont_touch`,
    `keep_hierarchy`, `max_fanout`, `mark_debug`, `syn_*`) is a finding in a study's RTL.
    Other attributes are not judged.
  - (c) **Storage and its size.** Storage is an array a clocked block writes at an address
    (an index holding a signal), or an array of words registered word by word and read
    or written at an address (flip-flop storage). Its size is its bits (words times word
    width), packed and unpacked dimensions alike, as instantiated; lint measures the module
    at its defaults (each file as its own top; in a study the defaults are the generated
    parameters), so a larger instance is the author's and the reviewer's to check. Storage of **at most 1,024 bits in all** (the sum of
    the module's storage arrays) may sit in a module beside other logic (a FIFO's
    pointers), written by index (S3); two 1,024-bit arrays in one computing module are a
    finding. Declare storage unpacked where it should become LUT RAM: yosys builds a
    packed array written by index from flip-flops and a wide multiplexer (measured with
    yosys, 32 x 32 packed: 1,032 flip-flops and about 3,000 LUTs, against 3 RAM32M16
    unpacked; Vivado not run), which this size allows; lint notes it, with the cost marked
    as yosys's. It stays a note, not a finding, until a Vivado run on both forms exists
    (decided 2026-11-26: a vendor run decides; deferred). A vector of single bits (flags, valid bits) is
    no array of words and no storage of this rule at any size. An array of **more than
    1,024 bits** is either a memory module of its own, in the template of (d), or a
    register bank, declared with a comment at the declaration, `// register bank: <what
    the words are>`, whose words are each reset or, when the module reads it whole (the
    first form of (e): the whole array assigned to an output port), not reset (since 1.4); lint lists a bank with its
    flip-flop count (a note), and an unreset bank lint does not find read whole is a
    finding. An array loaded word by word and read whole (a capture buffer) cannot be a
    memory module: give each word a named enable (`if (slot_we[s]) buf_q[s] <= d;` in a
    loop over `s`), which is registers and not storage, or declare it a register bank. Or
    use the library's `asp_ram_sdp` or `asp_fifo`.
  - (d) **The memory-module template.** A memory module holds one array, declared
    unpacked (`logic [W-1:0] mem[WORDS]`: yosys builds a packed array written by index
    from flip-flops; Vivado has not been run on this form), and nothing else: one write,
    `if (we) mem[waddr] <= wdata;` under named conditions, or a byte-enable loop; one or more read ports, each a register loading a word (`rd_q <= mem[raddr];`,
    under a read enable if wanted, or from a name assigned `mem[raddr]`) or a
    combinational read (`assign rd = mem[raddr];`); since 1.4 (decided 2026-11-26), after
    a read register, an **output (pipeline) register** loading it (`rd_out_q <= rd_q;`,
    under an enable if wanted; one per read register), and **read-valid flags**, each a
    register loading a read register's enable (`rd_valid_q <= rd_en;`) or the flag of the
    stage before (`rd_v2_q <= rd_v1_q;`), so a valid can follow the data through the
    output register; assigns that connect outputs to those
    reads and registers, or tie an unused output to 0 (a 1-bit flag to 0 or 1; no other
    constant); parameters, localparams and elaboration guards. It has no reset but a
    read-valid flag's (a constant, in a reset branch that loads only flags: the array, its
    read and output registers are never reset, so inference is never blocked), no other
    register, no `always_comb`, no instance and no function. The output register is named
    with `_q` like any register (`rd_out_q`): delay names `x_q2` are still deferred. A
    study may write one when the library has no cell of the port shape it needs.
    *Reason:* the vendor templates offer both, and a register next to a memory is where
    timing at 300 MHz is often won.
  - (e) **Never a whole-array copy.** An array of words registered whole, or word by word,
    from a next-state array that combinational code writes at an address
    (`mem_d = mem_q; if (we) mem_d[waddr] = wdata;` then `mem_q <= mem_d;`) is a finding at
    any size: write the word by index in the clocked block, which states which word
    changes. Read at an address, the indexed write infers LUT RAM where the copy builds a
    flip-flop per bit and a multiplexer per word. *Since 1.4 (decided 2026-11-26):* an
    array the module **reads whole** is exempt, because there the two give the same cells
    and the rewrite gains nothing; a note lists each exempt copy. Lint decides it from the
    code, never from a comment, and on the safe side: an array is read whole only when
    every read of it is one of these two forms, and nothing else is exempt:
    - the whole array, with no select and no operator around it, assigned to an output
      port of the module (`assign rec = rec_q;`; the port whole or at a constant slice)
      by an assignment under no `if` or `case`;
    - the default copy into its next-state array (`rec_d = rec_q;`), where that
      next-state array is read by nothing but the clocked copy that registers it
      (`rec_q <= rec_d;`).
    Checked with yosys (`synth_xilinx -flatten`, slang front end, 16 x 8, packed and
    unpacked, 2026-11-26): for these forms the copy and the indexed write give the same
    cells (128 FDRE, 16 LUT5). Every other read keeps the finding. A read at an index
    holding a signal, or a word picked by comparing its loop index with a signal (an `if`
    decoder, `if (raddr == i) out = rec_q[i];`, or an AND-OR decoder, `out |= rec_q[i] &
    {W{raddr == i}}`), is reported as a read at an address. Anything else is reported as
    a read lint cannot follow, with how to declare a register bank: a word at a constant
    or loop index (one word of an unpacked array read at a constant became 2 RAM32M by
    index and 8 FDRE from the copy), a read into another name (an alias, a flattened
    copy, wires a multiplexer chooses between), into an expression or under a condition,
    into an instance's port or a function, and any other read of the next-state array.
    A vector of single bits (a flag per entry) is no array of words and may be
    written either way.
  - (f) **The library.** The package's own library sources (`harness/lib/rtl/`) are exempt
    from the storage findings of (c) to (e), and there alone a steering attribute
    (`mark_debug`) or an `xpm_*` instance with a `// asp-vendor: <reason>` comment on its
    line or the line above is a waived finding. A file is a library source when it has
    the same name and the same bytes as a file of the installed package's
    `harness/lib/rtl/`, wherever it is linted from; a study's own `asp_*` module, or an
    edited copy of a library file, is checked like any other.

  ```systemverilog
  // accepted: the whole body of a memory module (more than 1,024 bits)
  logic [DW-1:0] mem[WORDS];
  always_ff @(posedge clk) begin
    if (wr_en)
      for (int b = 0; b < DW / 8; b++)
        if (wr_be[b]) mem[wr_addr][8*b+:8] <= wr_data[8*b+:8];
    if (rd_en) rd_data_q <= mem[rd_addr];
  end
  assign rd_data = rd_data_q;

  // accepted in any module: a register file of at most 1,024 bits, written by index
  if (we) rf[waddr] <= wdata;      // in an always_ff
  assign rdata = rf[raddr];

  // rejected at any size: the whole-array copy
  always_comb begin rf_d = rf_q; if (we) rf_d[waddr] = wdata; end
  always_ff @(posedge clk) rf_q <= rf_d;
  ```

  Not seen by lint: storage read or written only inside a function; an instance that sets
  a module's parameters larger than its defaults (the size is the module's own, at its
  defaults); flip-flop storage under other syntax than (c) (the netlist's flip-flops read
  through an address multiplexer are not counted in this version).
- **S10** Size ceiling, counted in statements (since 1.4): a module with logic has at most
  `max_module_statements` (`[style]`,
  default 120) statements; a purely structural module (`Golden: none (structural)`: it
  only instantiates and wires, with no `always_*` and no `assign` with an operator, G1,
  judged on the text and on Verilator's tree, so logic arriving through an `include` or a
  macro makes the module one with logic) has at most 200, so a wide top is not packed or wrapped to fit. A module over its ceiling is
  split into named sub-units; the rule is mandatory (a finding, waivable with a reason).
  Counted: each assignment, procedural or continuous, function bodies included, and each
  target of a concatenated assignment apart (`{halt, code_d} = {1'b1, err};` is two); each
  branch, an `if` or `else if`, each `case` item (`default` too), each loop; each
  instance. Not counted: declarations, parameters and localparams, the module header and
  port lists, an unused-signal sink (an assignment whose every target is named
  `*unused*`), an elaboration guard, simulation-only statements (`$display`, immediate
  assertions), the generate constructs themselves (their contents count once, as
  written). An expression is one statement however large: a nested `?:` holding a whole
  datapath counts one. *Reason:* a ceiling makes an author stop and cut; counting lines
  paid for packing several statements on one line, counting statements pays nothing for
  that, and a formatter's line breaks cost nothing; packing logic into one expression is
  not paid for by the count either, and is left to S16 and the review. No count separates a clear module from an
  overloaded one: the count only removes the reward for compaction (S16 and the review
  carry the judgement). *How the numbers were set (2026-11-26):* the count over the RTL
  the framework ships (harness, library, cells, operator unit, floorplan helpers,
  template: 143 modules) and the authors' studies (65 modules, among them topk-matvec and
  approx-mul; one HLS study not counted), 208 modules in all, every one
  passing the 1.3 rule (150 lines, 250 structural). The 185 modules with logic hold 1 to
  118 statements (median 29, 90th percentile 73, 95th 82; the largest `op_seq_step` 118,
  `op_seq_regs` 115, the studies' largest `spa_front` 102); the 23 structural ones 1 to
  14. 120 is the round number above the largest, so no module that passed 1.3 fails;
  200 keeps 1.3's proportion between the two ceilings (the structural data alone would
  allow far less). `max_module_lines` is no longer read (lint says so).
- **S11** Verilator `-Wall` clean. A `lint_off` needs a comment saying why. Formatting
  passes `verible-verilog-format` when verible is available (lint notes a missing tool, or a
  file verible cannot parse, instead of failing). A file verible reads but reports it
  cannot format (it prints a complaint, echoes the input unchanged and exits 0) is
  reported as a note carrying verible's message: the format of that file is not checked.
  It is not a finding; the limit is the formatter's (principle 6). To have the rest of the
  file checked, put `// verilog_format: off` and `// verilog_format: on` around the
  construct verible cannot format. `asp lint --files` finds instantiated
  modules and included headers in the directories of all the paths given and in every
  `-y DIR` / `--include-dir DIR`, so a generated wrapper that instantiates a module from
  another directory lints clean when that directory (or the module's file) is given.
- **S12** Generated files live under `gen/`, carry the word `GENERATED` in their first five
  lines, and are never edited by hand. Every tool that writes into `gen/` emits the marker.
  No file outside `gen/` claims to be generated, and no `params.svh` / `params.h` lives
  outside `gen/`.
- **S13** Arithmetic says what it means about sign and carry. No signed operand in an unsigned `*`, `/`, `%`, `<`, `<=`, `>`, `>=`
  (SystemVerilog makes the whole operation unsigned when any operand is: cast the other
  operand, or both); no `>>` on a signed value (`>>>` is the arithmetic shift); no `+` or
  `-` computed at its operands' width into a variable that is zero-extended where it is
  used (the carry is lost: widen an operand first). Lint decides it on Verilator's
  elaborated, width-resolved tree (`lint/semantic.py`). Not seen: an operand reached
  through a function, a struct field or a part-select; a carry lost into a port or
  widened by a concatenation with something other than zeros. An explicit narrowing cast
  is not a finding: a cast is how a truncation is made deliberate.
- **S14** Control state is reset, and a module that says it is registered is. *Added
  2026-11-22.* (a) No flip-flop without a reset in the combinational cone
  of a stream's `valid` or `ready` output: a valid that starts at a random value after
  reset can emit a transfer nobody sent. Data registers may stay unreset. (b) A module
  whose `Latency:` says it is registered (a cycle count of one or more, or the word
  `registered`) has no output, a stream's `ready` aside, with a combinational path from
  an input. Lint decides both on the flattened yosys netlist (`read_slang`,
  `lint/cone.py`); a flip-flop with a connected asynchronous reset counts as reset (S15
  checks what drives it). Not seen: control state outside a valid/ready cone (a flag
  table, a state register that only drives data); random initial state in simulation and
  `asp prove` find those.
- **S15** An asynchronous reset pin is driven by a flip-flop. When the design holds a vendored cell (S5's amendment), every
  asynchronous reset or set pin of a flip-flop is driven straight by a flip-flop output, a
  constant, or a module input the header declares a registered reset (an `Interfaces:`
  group whose note says `registered`); never by combinational logic (`rst_n &
  ~soft_reset` can pulse a cell into reset between clock edges) and never by an
  undeclared input. `asp_rst_bridge` provides the register (`docs/library.md`). Lint
  decides it on the flattened yosys netlist, per module: a declared registered input is
  taken on the header's word, and a module and its parent both report an undeclared input
  that reaches the same pin.
- **S16** One responsibility per module. *Added 2026-11-23; advisory.* S10
  is there to make an author cut a design into named functional units; it can also be met
  by compaction (stages packed into structs and one `always_comb`, a paragraph of
  `Function:`). Lint measures what a module does and reports a module that shows two or
  more of these signs, as an **advisory** finding: listed with the measures, waivable,
  never failing the lint (exit code and `asp regress` unaffected):
  - its `Function:` text, continuation lines included, is 80 words or more (the tag asks
    for one or two sentences);
  - it keeps 4 or more independent state groups: the cycles of its register graph (a
    register, or a field of a packed-struct register, whose next value depends on itself
    directly or through other registers), followed through `always_comb` and continuous
    assigns, data and conditions, not through child instances, the default copy
    `x_d = x_q` left out; a pipeline register that only moves its upstream is not state;
  - one `always_comb` computes the next state of 3 or more pipeline stages (registers or
    struct fields named `v`, `valid`, `*_v`, `*_valid`, `*_vld`);
  - its own level holds 15 or more instances, `always_ff` / `always_comb` blocks and
    continuous assigns with an operator.
  The message asks for named sub-units, each with its own header, golden function,
  testbench and walkthrough section, wired by the parent. The number of streams is
  reported with the measures but not counted (a shell's glue has many streams and one
  job), and a register bank (a CSR block) has many state groups and one job: that is what
  a waiver with a reason is for. A structural wrapper that only regroups children to fit
  S10 is not a sub-unit either; lint notes a non-top structural shell, and S10's
  250-line allowance for a structural module means the parent can wire the children
  itself. `lint/responsibility.py` computes the measures.

- **S17** A package's items are named where they are used. A module that uses a package writes `pkg::name` at each use
  (`input spa_pkg::job_t job`, `spa_pkg::IDLE`) and imports nothing: a package import in
  a module's header or body (`module m import pkg::*; (...)`, `import pkg::*;`,
  `import pkg::name;`) is a finding. An import at the top of the file, outside every
  module, is a note, not a finding: yosys's reader accepts it and resolves values through
  it, but not a type (a type imported that way is a syntax error; measured 2026-11-26), so
  write types as `pkg::type`. *Reason:* the design browser draws a module's state machines from yosys's
  reading of it, and yosys's SystemVerilog reader rejects a package import, wildcard or
  named (measured 2026-11-26 with the `asparse-hw` yosys: a syntax error at the import;
  explicit names are read and the machine is found), so an importing module loses its
  state diagram; the state diagram is part of what a reviewer reads, and longer port
  lists cost less. A package may import another; a DPI import is no package import. Lint
  reads it from the tokens. Revisit when the browser draws state machines under slang.

### Generated and third-party RTL: the foreign profile

House style is for the RTL a study writes. RTL a tool
generated (an HLS or dataflow compiler's Verilog) or a vendor wrote is linted with
`asp lint --files PATH ... [-y DIR] --profile foreign`: only **P1** (Verilator elaborates
each file as its own top with the search directories: errors only, its lint and style
warnings off), **S13**, and the interface and protocol rules on the flattened yosys
netlist, **S6** (the ready-to-valid and ready-to-payload paths; not the port names),
**S14** and **S15**, over every module of every file (a generator writes several to a
file). No header, naming, style, format or S11 rule runs, and C++ files are not read. In
this profile a reset input is recognised by its name (`ap_rst_n`, `ap_rst`, `reset`,
`s_axi_aresetn`; active low with an `n`, `_n`, `_ni` or `_b` suffix), upper-case AXI
handshakes pair as streams (`m_axi_gmem_ARVALID` with `m_axi_gmem_ARREADY`), slang reads
the files with `--ignore-timing --allow-use-before-declare --ignore-initial` (simulation
delays and initial blocks change no cone), a module the netlist checks could not elaborate
is a gap (exit 3), and an asynchronous reset driven straight by a module input is not an
S15 finding (foreign code has no header to declare it registered). FIFO-style handshakes
(`_write`/`_full_n`, `_read`/`_empty_n`) are not streams to S6. The report names the
profile and its rules (`profile`, `rules` in `--json`; the summary line starts `lint
(profile foreign: ...)`).

Three readings of the foreign profile (2026-11-24, after a TAPA kernel's own
cells were linted; fixtures `tests/fixtures/lint/foreign/fx/`):

- **S14, no feedback path**: a reset-less register that is a plain flip-flop (no enable:
  an enable holds the value, which is feedback) whose next state comes from inputs, reset
  registers and other such registers only, along no loop, is not reported; it is defined
  a fixed number of cycles after its inputs are (a relay station's `full_n <= read;
  empty_n <= write` with its reset tied low: one cycle a stage). One note lists them with
  the cycles; a reset held that long starts the stream clean. A register with an enable,
  one that feeds itself, or one fed by a reset-less register that loops (a counter) is
  still reported, and so is a relay station whose last stage is a FIFO with a reset tied
  low (its pointers and count feed themselves: in simulation they stay unknown; on the
  FPGA they start at the configuration's initial value, which this rule does not assume).
  The house profile keeps S14 as it is.
- **S6, an HLS pipeline's internal handshakes**: a module's `m_axi_<bundle>_*` ports are
  not paired as a bus when the module holds no AXI adapter of that bundle and every
  module of the given files that instantiates it does (Vitis HLS names the adapter
  `<function>_<bundle>_m_axi`; a loop pipeline's `m_axi_<bundle>_*` meet the adapter's
  `I_*` side through the function's state mux, and may offer a beat only when the
  adapter can take it). The function's own `m_axi_<bundle>_*` ports, which the adapter
  drives, and the adapter's bus side stay checked; a note names each module so read. The
  tell is structural (the instantiation graph of the files given), not a name pattern on
  the module: the same pipeline wired straight to a module's bus ports is reported.
- **P1, vendor IP**: when every module Verilator cannot find in a file is vendor IP (a
  versioned Xilinx core, `floating_point_v7_1_16`; an XPM macro; a UNISIM primitive; an
  HLS tool's `*_ip` wrapper; Intel `alt*`/`lpm_*`), the file is not a P1 finding: one
  note lists those modules with the number of files naming each. Those files are not
  elaborated (S13 and the netlist rules there are gaps, exit 3); give the IP's
  simulation sources with `-y DIR` to check them. A missing module that is not vendor IP
  is still P1, named first.

`--files` reads `.sv` and `.v` files (Verilog as SystemVerilog, as Verilator and slang
do), C++ and `directives.tcl`; a file of any other kind, or arguments holding nothing lint
reads, stop lint with exit 2 (before 2026-11-24 a `.v` file was skipped unseen: 0 modules
and a pass).

## Header grammar (S2, H2)

The `Interfaces:` and `Latency:` tags have machine-readable forms, read by `asp lint` and
`asp doc`. Pending review: I1-I5 and L1-L2 stay as written, with I5 a deprecation.
Findings on I1-I4 and L1-L2 are reported as S2 (H2 for an HLS stage), and a waiver names S2
or H2; there are no separate lint rule ids for them.

- **I1 Group grammar.** `Interfaces:` lists groups separated by `;` outside parentheses,
  one per line by convention:

  ```
  // Interfaces: threshold [static]: threshold (held while a stream runs);
  //             in [stream]: in_valid, in_ready, in_data;
  //             out [stream]: out_valid, out_ready, out_data, out_keep;
  //             side table [memory]: tbl_addr -> tbl_data (one cycle later)
  ```

  A group is `<label> [<kind>]: <port>, <port>, ... (<note>)`. The label is a few words
  (letters, digits, space, `_ . / -`), unique in the header. Ports are separated by `,` or
  `->` (the arrow only reads better; it means the same). A name ending in `*` is a glob
  over the module's ports (`cfg_*`, `m_ar*`). Text in parentheses is a free note, after a
  port or after the group. `Interfaces: none` for a module with no port beside clk/rst.
- **I2 Kinds.** `stream` (valid/ready, S6), `stream x N` (a bundle: N streams in one
  packed port group, bit k of its valid and ready and slice `[k*W +: W]` of each payload
  port being stream k, `W` the port's width over N; N a number or a parameter of the
  module, 2026-11-27), `valid-only` (a qualifier and its payload, no
  back-pressure), `req/resp` (a request and its later response or completion: `start ...
  done`), `pulse` (one-cycle events), `static` (configuration held while a job or stream
  runs), `memory` (address and data of a storage port, read or write, no handshake),
  `level` (a value meaningful every cycle, no handshake: operands, results, status).
- **I3 Coverage.** Every port of the module is in exactly one group; `clk`, `rst_n`,
  `ap_clk` and `ap_rst_n` may be named but need not be. Every name is a port of the module
  and every glob matches at least one. For an HLS stage the "ports" are its parameters
  plus `return` for a non-void function.
- **I4 Kinds agree with their ports.** A `stream` group holds exactly one `<s>valid` and
  one `<s>ready` with the same `<s>` (`in_valid` / `in_ready`, AXI `m_arvalid` /
  `m_arready`), and every other member starts with `<s>`. A `valid-only` group holds
  exactly one qualifier (`...valid` or `..._en`). A `stream x N` group follows the
  `stream` rules (one valid, one ready, the payload prefixed alike), and its N is a number
  or a name the module's parameters or `Parameters:` hold; every member's declared packed
  range names N (`[NP-1:0]`, `` [`NP*W-1:0] ``; for a numeric N the number), so a port
  that every stream shares, whose width may happen to be a multiple of N, is not sliced
  unseen: it goes in a group of its own (2026-11-27); that the valid is N bits and
  every payload port N slices is checked where the widths are known: the port checkers at
  elaboration (`docs/verification.md`), the TAPA wrap at export. S6 across the hierarchy
  reads a bundle as one vector: no element's valid or output payload may depend
  combinationally on any element's ready, its own or another's. A name ending in `ready` belongs only in
  a `stream` group, one ending in `valid` only in `stream` or `valid-only`. A `req/resp`
  group has ports in both directions (when the directions are known). Lint does not judge
  `pulse` against `level` or `static`: that is a matter of timing, not of names.
- **I5 Deprecation.** A tag with no entry of the form `<label> [<kind>]:` is free prose
  (the earlier unstructured form). It is accepted and not checked, and lint prints one deprecation note
  listing the files that still use it; it is not a violation. New and touched headers use
  I1-I4.
- **L1 Latency expression.** `Latency:` may lead with an expression followed by `cycle` or
  `cycles`: `Latency: 2*N_IN + 4 cycles from start to done`, or `0 (combinational)` (a
  leading `combinational` also means 0). The expression uses integers, names, `+ - * /`
  (`/` rounds down), parentheses and `clog2(x)`; free text may follow. Any other `Latency:`
  text is prose.
- **L2 Latency names.** Each name in the expression is listed in `Parameters:` (by name or
  by its harness macro), is a `parameter`/`localparam` of the module, or is an input port
  (a value fixed per job, such as `cfg_rows`; the caller supplies it). In a header that
  uses the group grammar a violation is S2 (H2); in a header with a free-prose
  `Interfaces:` (I5) the same finding is only a note for a module and is not judged for a
  stage.

Readers for other tools (`agentsparse.lint.headers`): `interfaces(path)` returns the
groups of one file with globs expanded (None for a free-prose tag), `latency(path, params)`
evaluates the expression at a point (None for prose), and every `lint.headers(root)` entry
carries `interface_groups`, `latency_expr` and `latency_names`.

## HLS C++

The C++ is the reviewed description; the emitted RTL is verified, not reviewed.

- **H1** One function per pipeline stage, each in the portable core header(s) (`hls/*.h`),
  at most 80 lines of code. No function other than the top is defined in a `.cpp`. Whether
  the split follows the pipeline stages is review.
- **H2** A header comment on every stage function with the same tags as S2 (`Stage:`
  instead of `Module:`, naming the function). `Parameters:`, `Interfaces:` and `Latency:`
  are checked as for S2, the stage's parameters (and `return`) standing for ports.
- **H3** The portable core has no vendor header except through the compatibility header, no
  interface pragma and no tuning directive. Tuning lives in `directives.tcl`, by loop label;
  every function and label it targets exists.
- **H4** The top function contains only interface pragmas, stream declarations and calls to
  stage functions.
- **H5** Fixed-width types through the compatibility header; no reliance on `int` width.
  Loop induction variables, template parameter lists, `sizeof` and `static_assert` are
  exempt.
- **H6** Every loop that matters for timing has a label, and its target initiation interval
  is stated in the stage header as `Loops: <label>: II=<n>[, <label>: II=<n>]`. Lint takes
  "matters for timing" as every outermost loop that is not unrolled, and accepts any header
  line naming the label and `II`.
- **H7** The portable core compiles and passes its testbench with plain `g++` as well as the
  vendor tool. Checked by `asp regress`, not by lint.

## Waivers

A waiver is an entry of `[style] waivers` in `study.toml`:
`{ file = "...", rule = "S9", reason = "..." }`, where `rule` may also be a list
(`["S9", "S3"]`) and `file` may be a glob. It names a file, a rule id lint knows (G1-G5,
S1-S17, H1-H7) and a non-empty reason; an entry missing any of these is itself a violation
(`WAIVER`) and is not in force. A waiver that matches nothing is reported as a note.

## Rule versions

Lint follows the installed framework, so a
framework update that adds or tightens a rule can stop a study whose RTL did not change.
Fix-forward is the rule: the study fixes the finding (and the records that depend on that
RTL go stale) or waives the rule for the file with a reason (Waivers). A study is never
stopped silently and never waived silently:

- Every rule records the contract version whose text first carried it and each later
  version that made it reject more, with what changed: one table in the checker
  (`agentsparse/lint/rules.py`, `VERSIONS`), printed by `asp lint --rules`. A change made
  between two version bumps is filed under the later one, so a study pinned between them
  is told a rule may be new to it rather than not told; versions before 1.0 count as 1.0.
  A change that only accepts more is not listed: it never stops a study.
- The reference is the study's pin (`[study] framework` in `study.toml`) or, when it pins
  none, the framework commit of its last passing `asp regress` (the build directory's
  `regress_passed.json`, else the newest ok `sim_rtl` record). Its style version is the
  version line of this file at that commit, read with git from the framework checkout.
- When unwaived findings fall under a rule that entered or was tightened after the
  reference's version, `asp lint` prints one `newer rule:` line per rule (the rule id,
  the number of findings, the version and what changed, the reference with its style
  version, and the two ways out: fix the RTL, or waive the rule for the file with a
  reason), and the summary line, which `asp regress` shows as its lint step's detail,
  ends with the count and the rules (`; 3 under rules newer than the study's pin 0a1b2c3
  (S7 1.3): fix or waive, see above`). When git cannot read the version at the reference,
  the line says so (`newer rule?:`) and names the version the rule was last tightened in.
  When there is no reference at all (no pin, and no passing regression that recorded a
  framework commit), one `newer rule?:` line says so, names each rule with the version it
  was last tightened in, and says how to get a reference: pin the framework or re-run
  `asp regress`.
- The findings still fail the lint: the message explains the stop, it does not lift it.
  `--json` carries them as `newer_rules` with `reference`.

Not built yet, and owed before any rule change that adds a finding to an existing study:
the third option (decided 2026-11-26: "fix-forward for now, and build the third
option before round 2's checker lands"), in which a finding of a rule newer than the
study's framework does not fail until the study opts in and is shown as a visible "not
done" line. The 1.4 changes add no finding to the shipped RTL or to any open study (checked
2026-11-26), so they land under fix-forward; the lint test suite lists every rule change of
the current version with the studies it adds findings to, and fails when one adds any
while the opt-in mode is not built (`tests/test_lint_rule_versions.py`, `docs/testing.md`,
"Style rule changes"). Not built either: a waiver per version, a study-side style pin.
Which finding of a tightened rule is the tightening's is not decided: every finding of the
rule is counted.

## What lint reports

For each file: rule id, line, message (an advisory finding ends in `[advisory]`). A
summary line gives modules checked, golden functions found, walkthrough sections found,
waivers in force, the unwaived and waived violation counts, the advisory count, and the
unwaived violations by rule. Notes (missing tools, deprecated headers, unused waivers,
register banks with their flip-flop counts) and
advisory findings (S16) never fail the run. Exit code 0 only when there are no unwaived
violations.

## History

This version and the ones before it, newest first: 1.4 (2026-11-27, wording within 1.4, no rule or finding changed: G1 says how a
golden function pinned from another study is named, through its vendored copy; adopted from the proposals of 2026-11-27. 2026-11-26, round 2 by the decisions of
2026-11-26: S10 counts
statements; S17, a package's items named `pkg::name`; S9, an array read whole is exempt from
the copy finding, a bank read whole may be unreset, the memory template may hold an output
register and read-valid flags; every rule records the version it entered and was tightened
in, and a finding under a rule newer than the study's framework says so. 1.3, 2026-11-24: the clocked block holds storage only; memory and
storage rules by size; intent attributes with a reason. 1.2, 2026-11-24: S3 accepted bit-moves, counter
steps and registered memory reads; 1.1, 2026-11-23: S13 to S15 written out, S16 added as
an advisory).

### Changes from v1.3

- **S9 (c)**, a packed array written at an address inside the 1,024-bit allowance, stays a
  note (decided 2026-11-26): its cost is a yosys measurement, and a Vivado run on
  both forms decides whether it becomes a finding. The note says so.
- **S9 (d)**: a memory module may also hold an output (pipeline) register after a read
  register and read-valid flags, or both; nothing else; only a flag may be reset (decided 2026-11-26).
- **S9 (e)**: an array the module reads whole (every word at once: a register bank, a
  capture buffer) is exempt from the whole-array copy finding, decided from the code;
  where lint cannot tell, the finding stays and says how to declare a bank. **S9 (c)**: a
  declared register bank that is read whole may be unreset (decided 2026-11-26).
- **S10** counts statements, not lines (decided 2026-11-26): at most 120 in a module
  with logic, 200 in a structural one (`[style] max_module_statements`; `asp lint --files
  --max-module-statements`), set from the count over the shipped RTL and the open
  studies so that no module passing the 1.3 rule fails. `max_module_lines` is no longer
  read.
- **S17** (new): a module names a package's items as `pkg::name`; a package import in a
  module, wildcard or named, is a finding (decided 2026-11-26; revisit when the
  design browser draws state machines under slang).
- **Rule versions** (new section, below): every rule carries the version it entered and
  the versions that tightened it, in one table of the checker (`lint/rules.py`,
  `VERSIONS`; `asp lint --rules` prints it). A finding under a rule newer than the
  study's pinned framework, or than the framework of its last passing regression, names
  the rule, the version and the reference, and the two ways out. Fix-forward stays the
  rule for now; the opt-in mode asked for is owed before a rule change adds a
  finding to an existing study.

### Changes from v1.2

- **S3**: the closed list of `always_ff` forms (`x_q <= x_d`, a bit-move, a counter step,
  a memory read, each under at most one plain-name enable, no `else`) is replaced by one
  rule: a clocked block is chains of named conditions (`if` / `else if`, nested if need
  be) loading named values. A constant may now be loaded anywhere, not only as a
  counter's clear. New: one assignment per register per path, so the two-group counter
  that v1.2 accepted, where the later group silently wins, is now a finding. A reset test
  that is not the first condition of its chain is a finding.
- **S4**: a `_d` is required only where a next-state signal exists; storage arrays need
  no `_q`.
- **S7**: a state machine is one `case (state_q)` (written `unique case` with a
  `default` arm; the two keywords become findings in round 2, notes now), in the block
  that sets `state_d`, with no `if` over the state there; the state register loads only
  `state_d`. A reverse case over one-hot state bits is a finding.
- **S9**: a study may write its own memory module in the inference template (byte
  enables and a read enable allowed). Storage of at most 1,024 bits may sit in the module
  that uses it, written by index; more needs a memory module or a declared register bank.
  A whole-array copy through a next-state array written at an address is a finding at
  any size (it was one above 16 unpacked words); packed arrays count. Intent attributes
  (`ram_style`, `use_dsp`, ...) are allowed with a reason comment. The library's
  exemption is decided by what a file is (the package's own bytes), not where it is.
- **S11**: a file the formatter reports it cannot format is a note naming the file and
  verible's message (the format of that file is not checked), not a silent pass.
- S5: a block that resets nothing (data, storage) needs no reset test (wording only).
- Unchanged: S1, S2, S6, S8, S10, S12 to S16, G1 to G5, H1 to H7, the header grammar.
