"""Suite-wide guards: exported-environment isolation, test-tier markers, the slot policy,
per-test timeouts and the tool audit (``docs/testing.md``).

Exported environment: commands under test export labels and the memory preset to the
environment (``--role`` sets ``ASP_ROLE``, ``asp harness sim --memory`` sets
``ASP_MP_MEMORY``; a host entry point called in-process sets its own), where they would
leak into later tests and into the ``asp`` subprocesses those start. Every test gets the
whole environment back as it was.

Tier markers are assigned here, centrally, so a test file rarely needs a decorator:

1. A ``skipif`` gate that names a tool gives the marker of that tool's cost class
   (:data:`GATE_MARKS`): a vendor or ASIC flow -> ``vendor``; a simulator or cocotb ->
   ``sim``; yosys, Verilator lint or Verible -> ``eda``. New tests written with the
   existing gates are therefore tiered without anyone editing this file.
2. :data:`EXPLICIT` names tests whose tool use is gated inside the body (``pytest.skip``)
   or whose gate names the wrong class.
3. In the files of :data:`SIM_SMOKES`, every ``sim`` test outside the file's short smoke
   list becomes ``slow_sim`` (exhaustive module, width and traffic sweeps: nightly tier).
4. A test marked only with the legacy ``hardware`` marker becomes ``slow_sim``.

A decorator on the test itself (``@pytest.mark.sim`` and so on) wins over all of this.

Slot policy: every test not marked ``vendor`` runs with ``ASP_SLOT_POLICY=forbid``, so a
test that reaches a host-wide vendor or ASIC slot (a real tool, or a mocked one behind a
real slot) fails at once with :class:`~agentsparse.hwtools.slots.SlotForbiddenError`
instead of queueing behind another agent's build. Tests of the slot machinery and of the
wrappers with stand-in tools get a private slot directory instead (:data:`ISOLATED_SLOTS`,
or the ``isolated_slots`` fixture). ``vendor`` tests wait for real slots, at most
``ASP_SLOT_WAIT_S`` seconds (default 120 here), then fail naming the holders.

Working directory: ``asp -C DIR`` (``cli.main(["-C", ...])``) changes the process's
working directory, and a test calling it in-process would leave the next test in its
study (a later ``asp xclbin run`` then found that study). Every test gets the working
directory back as it was.

The injector: a test file in :data:`INJECTOR_FILES` (its imports need the
torch-model-injector) is skipped whole at collection, with the reason, where the injector
is absent; a single test asks for the ``needs_injector`` fixture. ``ASP_TEST_HIDE_INJECTOR=1``
hides an injector that is there (the merge tier's ``ci`` phase; docs/testing.md, "A fresh
clone").

Vendor tools: a test without the ``vendor`` (or ``card``) marker that launches a vendor
tool (:data:`AUDITED`, class ``vendor``; not a version probe, not a test's stand-in under
the temporary directory) fails, naming the tool: the merge tier never runs Vivado,
``xclbinutil`` or ``xbutil`` by accident. The tool audit (``ASP_TEST_TOOL_AUDIT``) still
lists every lighter tool started without its marker.
"""

from __future__ import annotations

import faulthandler
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

# This module under a name of its own, for the tests of these guards: ``import conftest``
# can give another directory's conftest.py (a run of the whole tree also loads
# tests/fixtures/conftest.py, which then holds the name ``conftest``).
SUITE_CONFTEST = "asp_suite_conftest"
sys.modules[SUITE_CONFTEST] = sys.modules[__name__]

EXPORTED = ("ASP_ROLE", "ASP_VARIANT", "ASP_MP_MEMORY")

TIER_MARKERS = ("sim", "slow_sim", "eda", "vendor", "card", "gpu")

# (substring of a skipif reason, lower case) -> marker; the first class that matches wins.
GATE_MARKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vendor", ("vivado", "vitis", "xsim", "orfs", "openroad", "fakeram",
                "asap7", "asp_asic_flow", "agentsparse_run_", "xbutil", "xrt")),
    ("sim", ("simulator", "cocotb")),
    ("eda", ("yosys", "verilator", "verible")),
)

# file -> {test name (with or without its parameter id) -> markers}. Tool use the gates
# above cannot see: a pytest.skip inside the body, or a gate naming the wrong class.
EXPLICIT: dict[str, dict[str, tuple[str, ...]]] = {
    "test_asic.py": {
        "test_generate_macros": ("vendor",),  # FakeRAM2.0 from the ORFS platform
    },
    "test_asic_power.py": {
        "test_gate_replay_end_to_end": ("sim", "eda"),  # yosys + Verilator gate sim, ASAP7 libs
        "test_explain_maps_a_path_to_operators_and_lines": ("eda",),
        "test_blackbox_apply_on_a_hierarchy": ("eda",),
        "test_fallback_end_to_end": ("vendor",),  # ORFS route, ASP_ASIC_FLOW=1
    },
    "test_mem_ctrl_sim.py": {"test_controller_rtl_lints_clean": ("eda",)},
    "test_operator.py": {"test_operator_kernel_elaborates_in_yosys": ("eda",)},  # per binary
    "test_stream_sim.py": {"test_stream_rtl_elaborates_in_yosys": ("eda",)},
    "test_opunit_topk_matvec.py": {"test_full_size_capture": ("slow_sim",)},
    # g++ and the XRT headers only (no XRT library call, no card): a compile, merge tier
    "test_foreign_xclbin.py": {"test_helper_compiles": ("eda",)},
}

# Files of RTL simulation sweeps: the tests named here are the merge-tier smoke (one
# narrow and one end-to-end or planted-failure run each); every other ``sim`` test of the
# file is ``slow_sim``.
SIM_SMOKES: dict[str, frozenset[str]] = {
    "test_port_checks.py": frozenset({
        "test_a_bench_that_withdraws_valid_fails_on_the_port_checker",
        "test_assertions_wait_for_the_first_reset_edge",
    }),
    "test_harness_sim.py": frozenset({
        "test_module_testbench[mp_passthrough]",
        "test_kernel_bit_exact_with_counters[None]",
        "test_kernel_multistream_and_wide_output_bit_exact[2]",
        # the library cells' own benches, one point each: the
        # FIFO, the RAM, and both directions of the width adapter; the FIFO wider than
        # 32 bits and the RAM deeper than 16 words, wider than 32 bits, with an odd width
        # (found in review)
        "test_library[asp_fifo-params1]",
        "test_library[asp_ram_sdp-params3]",
        "test_width_adapter_shapes[widths0]",
        "test_width_adapter_shapes[widths2]",
    }),
    "test_mem_ctrl_sim.py": frozenset({
        "test_module_testbench[mc_sched]",
        "test_random_traffic_timing_clean[hbm2_u280-frfcfs]",
        "test_memory_path_units_in_front[mp_passthrough-point0-extra0]",
    }),
    "test_stream_sim.py": frozenset({
        "test_module_testbench[st_passthrough]",
        # st_rle at IN_W=8/OUT_W=16, where its 8-bit count saturates: the only point that
        # sees a run closed one short of the count limit (found in review)
        "test_module_testbench_widths[st_rle-widths3]",
        # st_counters' own bench: the only stimulus that stalls the job's last word (the
        # kernel's feed never does; found in review)
        "test_module_testbench[st_counters]",
        "test_stream_kernel_bit_exact_under_monitor[widths0-None]",
        "test_monitor_catches_planted_violation[drop]",
        "test_strict_monitor_fails_the_test",
    }),
    "test_operator_sim.py": frozenset({
        "test_module_testbench[op_passthrough]",
        "test_sim_backend_sampled_frames_and_chaining",
    }),
    "test_opunit_topk_matvec.py": frozenset({"test_module_testbench[op_topk_matvec]"}),
    "test_cells.py": frozenset({
        "test_twin_matches_rtl_on_every_pair[mul_trunc6]",
        "test_rtl_check_catches_a_wrong_twin",
    }),
    "test_replay.py": frozenset({
        "test_core_bit_exact_on_capture[mul_udm]",
        "test_core_catches_a_wrong_twin",
    }),
    "test_replay_accw.py": frozenset({
        "test_core_saturates_on_a_capture_like_the_golden_model",
    }),
    "test_replay_params.py": frozenset({"test_core_and_datapath_with_a_parameterised_cell"}),
    "test_sim_init.py": frozenset({
        "test_harness_runner_randomises_registers_memories_and_x",
        "test_flow_runner_randomises_and_notes_the_seed",
    }),
}

# Files whose tests exercise the slot machinery or the vendor wrappers with stand-in
# tools: they get a private slot directory (and a bounded wait) instead of the forbid
# policy. test_vendor_slots.py points its own site file at a private directory.
ISOLATED_SLOTS = frozenset({"test_vendor_slots.py", "test_vivado.py", "test_hls.py",
                            "test_hierarchy_cost.py"})
ISOLATED_WAIT_S = "60"
VENDOR_WAIT_S = "120"

TIMEOUT_ENV = "ASP_TEST_TIMEOUT_S"  # per-test bound, set by scripts/run_tests.py
AUDIT_ENV = "ASP_TEST_TOOL_AUDIT"  # JSON-lines file: tools each test started in-process

VERSION_FLAGS = frozenset({"--version", "-version", "-V", "--help", "-h", "-help"})

# Basenames the audit reports, by cost class (``make`` is how cocotb runs a simulation).
AUDITED: dict[str, str] = {
    **{t: "vendor" for t in ("vivado", "vitis_hls", "v++", "xsim", "xelab", "xvlog",
                             "openroad", "xbutil", "xclbinutil")},
    **{t: "sim" for t in ("make", "iverilog", "vvp")},
    **{t: "eda" for t in ("yosys", "yosys-abc", "verilator", "verilator_bin", "sta",
                          "verible-verilog-syntax", "verible-verilog-format",
                          "verible-verilog-lint")},
}


# ── exported environment ───────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _no_xrt_emulation(monkeypatch):
    """A shell's XCL_EMULATION_MODE would make every card path refuse
    (results.card_identity.emulation_refusal): tests start without it."""
    monkeypatch.delenv("XCL_EMULATION_MODE", raising=False)


@pytest.fixture(autouse=True)
def _private_card_lock(request, tmp_path_factory, monkeypatch):
    """No test outside the card tier takes this host's real card lock. Since 2026-11-26 a
    named lock is taken together with the workspace lock (``runtime.card.card_locks``), so
    a test that passes its own lock file would also flock the workspace's ``.card.lock``,
    and wait behind a card run. Where this host has a workspace lock it is replaced by a
    private file (``ASP_CARD_LOCK``), one per test: the test still runs on "a host with a
    workspace lock". Where it has none (a fresh clone, a hosted runner), nothing changes."""
    item = request.node
    if item.get_closest_marker("card") is not None or item.get_closest_marker("gpu") is not None:
        return
    from agentsparse.runtime.card import workspace_lock

    if workspace_lock() is not None:
        lock = tmp_path_factory.mktemp("card-lock") / "workspace.card.lock"
        monkeypatch.setenv("ASP_CARD_LOCK", str(lock))


@pytest.fixture(autouse=True)
def _studies_build_in_place(monkeypatch, request):
    """The test studies build under their own ``build/``, never under a host's site
    ``build_root`` (agentsparse.study.build_root, 2026-11-27): a host default for real
    studies would put every test's builds outside its temporary directory. The tests of
    the key itself unset this. An exported ``ASP_BUILD_DIR`` (which docs/INSTALL.md
    suggests for real studies) is cleared for the same reason: with it, 15 tests' studies
    built outside their temporary directory and failed (found 2026-11-28 on a fresh clone);
    the tests of that variable set it themselves. Except in the vendor tier: its Vivado,
    ORFS and ASAP7 builds are large, and an operator exports ``ASP_BUILD_DIR`` to keep them
    off a small root disk, where pytest's temporary directory is (as before 2026-11-28;
    ``--basetemp`` moves the rest, docs/testing.md). Not the EDA tier: some of its tests
    look for ``<study>/build`` (2026-11-28)."""
    monkeypatch.setenv("ASP_NO_SITE_BUILD_ROOT", "1")
    if request.node.get_closest_marker("vendor") is None:
        monkeypatch.delenv("ASP_BUILD_DIR", raising=False)


@pytest.fixture(autouse=True)
def _restore_cwd():
    saved = os.getcwd()
    yield
    if os.getcwd() != saved:
        os.chdir(saved)


@pytest.fixture(autouse=True)
def _restore_exported_env():
    """The whole environment back as the test found it, not only :data:`EXPORTED`: a host
    entry point called in-process exports its own (the stream host's ``main`` sets
    ``ASP_ST_PARAMS``, ``asp harness sim`` ``ASP_PARAMS``, ``asp regress --replay``
    ``ASP_REPLAY``), and a later test then ran with them (2026-11-26)."""
    saved = dict(os.environ)
    yield
    for k in [k for k in os.environ if k not in saved]:
        del os.environ[k]
    for k, v in saved.items():
        if os.environ.get(k) != v:
            os.environ[k] = v


# ── tier markers ───────────────────────────────────────────────────────────────────────


def _gate_marks(item: pytest.Item) -> set[str]:
    out: set[str] = set()
    for m in item.iter_markers("skipif"):
        reason = str(m.kwargs.get("reason", "")).lower()
        for marker, words in GATE_MARKS:
            if any(w in reason for w in words):
                out.add(marker)
                if marker == "vendor":
                    break
    if "vendor" in out:
        return {"vendor"}
    return out


def tier_marks(item: pytest.Item) -> set[str]:
    """The tier markers this module adds to ``item`` (beyond its own decorators)."""
    own = {m.name for m in item.iter_markers() if m.name in TIER_MARKERS}
    if own:
        return set()
    fname = item.path.name
    name = item.name
    base = getattr(item, "originalname", name)
    explicit = EXPLICIT.get(fname, {})
    marks = set(explicit.get(name, explicit.get(base, ()))) or _gate_marks(item)
    if "sim" in marks and fname in SIM_SMOKES and name not in SIM_SMOKES[fname]:
        marks = (marks - {"sim"}) | {"slow_sim"}
    if not marks and item.get_closest_marker("hardware") is not None:
        marks = {"slow_sim"}
    return marks


@pytest.hookimpl(tryfirst=True)  # before -m deselects on these markers
def pytest_collection_modifyitems(config, items):
    for item in items:
        for name in sorted(tier_marks(item)):
            item.add_marker(name)


# ── slot policy ────────────────────────────────────────────────────────────────────────


@pytest.fixture
def isolated_slots(tmp_path, monkeypatch):
    """A private slot directory, the wait policy and a bounded wait: for tests of the
    slot machinery or of a wrapper driving a stand-in tool. Returns the directory."""
    d = tmp_path / "slots"
    monkeypatch.setenv("ASP_SLOTS_DIR", str(d))
    monkeypatch.setenv("ASP_SLOT_POLICY", "wait")
    monkeypatch.setenv("ASP_SLOT_WAIT_S", ISOLATED_WAIT_S)
    monkeypatch.setenv("ASP_SLOT_MEM_GB", "0")  # no wait on host memory (its tests unset it)
    return d


@pytest.fixture(autouse=True)
def _slot_guard(request, tmp_path_factory, monkeypatch):
    item = request.node
    if item.get_closest_marker("vendor") is not None:
        if not os.environ.get("ASP_SLOT_WAIT_S"):
            monkeypatch.setenv("ASP_SLOT_WAIT_S", VENDOR_WAIT_S)
        yield
        return
    if item.path.name in ISOLATED_SLOTS:
        if item.path.name == "test_vendor_slots.py":
            monkeypatch.delenv("ASP_SLOTS_DIR", raising=False)  # its site file decides
        else:
            monkeypatch.setenv("ASP_SLOTS_DIR", str(tmp_path_factory.mktemp("slots")))
        monkeypatch.setenv("ASP_SLOT_POLICY", "wait")
        monkeypatch.setenv("ASP_SLOT_WAIT_S", ISOLATED_WAIT_S)
        monkeypatch.setenv("ASP_SLOT_MEM_GB", "0")
    else:
        monkeypatch.setenv("ASP_SLOT_POLICY", "forbid")
    yield


# ── per-test timeout ───────────────────────────────────────────────────────────────────


class TestTimeout(Exception):
    """A test ran past ``ASP_TEST_TIMEOUT_S``."""

    __test__ = False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    raw = os.environ.get(TIMEOUT_ENV)
    bound = float(raw) if raw else 0.0
    if bound <= 0 or threading.current_thread() is not threading.main_thread():
        return (yield)
    closest = getattr(item, "get_closest_marker", None)  # a bare item in a hook test
    scaled = closest("load_scaled") if closest is not None else None
    started = time.monotonic()

    def expire(signum, frame):
        if scaled is not None:  # the host's load, over the last five minutes, extends it
            from _bounds import load_scaled_extra

            more = load_scaled_extra(bound, time.monotonic() - started,
                                     float(scaled.kwargs.get("cap_s", bound)),
                                     os.getloadavg()[1], os.cpu_count() or 1)
            if more > 1.0:
                signal.setitimer(signal.ITIMER_REAL, more)
                return
        stream = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
        try:
            if stream is not None:
                stream.fileno()
                faulthandler.dump_traceback(file=stream, all_threads=True)
        except (AttributeError, OSError, ValueError):
            pass
        raise TestTimeout(f"{item.nodeid} ran past {bound:g} s ({TIMEOUT_ENV}); its tier "
                          f"bound, see docs/testing.md")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, bound)
    try:
        return (yield)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


# ── the injector ───────────────────────────────────────────────────────────────────────
#
# The torch-model-injector is no dependency of this package and not on any index: its
# torch-free spec parser is needed by the bridge's checks, `regress --replay` and the
# agreement step, its PyTorch part by model evaluation. A fresh clone has it only through
# ``$ASP_INJECTOR``, an install, or a checkout beside this one
# (agentsparse/bridge/injector.py). Without it, the files below cannot even be imported
# (their modules import the injector's spec parser); each is skipped at collection, with
# the reason, instead of failing collection and with it the whole run. A single test that
# needs it asks for the ``needs_injector`` fixture.
#
# ``ASP_TEST_HIDE_INJECTOR=1`` hides an injector that is there (the merge tier's ``ci``
# phase sets it, as on a hosted runner without the injector): it is made unimportable
# and no checkout is looked for, in this process (not in subprocesses a test starts).

INJECTOR_FILES = frozenset({
    "test_bridge.py", "test_bridge_flow.py", "test_cells_emu.py",
    "test_import_provenance.py", "test_replay.py", "test_replay_accw.py",
    "test_replay_capture_check.py", "test_replay_eval_unit.py", "test_replay_exact_label.py",
    "test_replay_params.py", "test_replay_quant_law.py", "test_replay_records.py",
})
HIDE_INJECTOR_ENV = "ASP_TEST_HIDE_INJECTOR"
# Comma-separated top-level modules made unimportable in the test process, like the injector
# above: the merge tier's ci phase names the packages the workstation environment has and
# a hosted runner does not (cocotb, z3, ...), so a test file that imports one at the top
# fails the merge gate, not only CI.
HIDE_MODULES_ENV = "ASP_TEST_HIDE_MODULES"
SKIPS_ENV = "ASP_TEST_COLLECT_SKIPS"  # JSON file: files skipped at collection -> reason
_injector_state: dict[str, str | None] = {}


def _hide_modules(names) -> None:
    for name in names:
        if name and not sys.modules.get(name):
            sys.modules[name] = None  # import (and importlib.util.find_spec) say: absent


def _hide_injector() -> None:
    from agentsparse.bridge import injector

    _hide_modules((injector.PACKAGE, "tmi_studies"))
    injector.candidates = lambda: []


def injector_missing() -> str | None:
    """Why the injector is not available here (None when it is), found once."""
    if "why" not in _injector_state:
        from agentsparse.bridge import injector
        from agentsparse.bridge.errors import BridgeError

        try:
            injector.ensure()
            _injector_state["why"] = None
        except BridgeError:
            if os.environ.get(HIDE_INJECTOR_ENV) == "1":
                why = f"needs the torch-model-injector (hidden: {HIDE_INJECTOR_ENV}=1)"
            else:
                tried = ", ".join(str(c) for c in injector.candidates())
                why = (f"needs the torch-model-injector: not installed and no checkout at "
                       f"{tried} (set {injector.ENV} to one)")
            _injector_state["why"] = why
    return _injector_state["why"]


class _NeedsInjector(pytest.Module):
    """A test module that cannot be imported without the injector: skipped, with why."""

    def collect(self):
        pytest.skip(injector_missing() or "", allow_module_level=True)


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    if module_path.name in INJECTOR_FILES and injector_missing():
        return _NeedsInjector.from_parent(parent, path=module_path)
    return None


@pytest.fixture
def needs_injector():
    """Skip this test, with the reason, when the injector is not available."""
    why = injector_missing()
    if why:
        pytest.skip(why)


_collect_skips: dict[str, str] = {}


def pytest_collectreport(report):
    if report.skipped and os.environ.get(SKIPS_ENV):
        longrepr = report.longrepr
        why = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
        _collect_skips[report.nodeid] = why.removeprefix("Skipped: ")


# ── tool audit ─────────────────────────────────────────────────────────────────────────

_current: dict[str, object] = {}
_TMP = Path(tempfile.gettempdir()).resolve()
# where a test's stand-in tools live: the temporary directory, and pytest's --basetemp when
# that is elsewhere (a stand-in under ``tmp_path`` was taken for the real Vivado then)
_STAND_IN_ROOTS: list[Path] = [_TMP]
VENDOR_MARKS = frozenset({"vendor", "card"})  # the markers a vendor-tool launch needs


class VendorLaunchError(RuntimeError):
    """A test without the ``vendor`` marker launched a vendor tool (module docs)."""


def _executable(argv0: str, kw: dict) -> Path:
    """The file ``argv0`` runs: itself when it is a path, else found on the PATH the
    process gets (a test's stand-in on a temporary PATH is found there)."""
    import shutil

    exe = Path(argv0)
    if exe.is_absolute() or os.sep in argv0:
        return exe
    env = kw.get("env") or os.environ
    found = shutil.which(argv0, path=env.get("PATH"))
    return Path(found) if found else exe


def _audit_init(self, args, *a, **kw):
    blocked = None
    try:
        argv0 = args if isinstance(args, (str, bytes, os.PathLike)) else args[0]
        if (isinstance(args, (list, tuple)) and len(args) > 4
                and Path(os.fsdecode(argv0)).name == "timeout"):
            args = args[4:]  # hwtools.proc.wrap: timeout -k S LIMIT <command>
            argv0 = args[0]
        tool = Path(os.fsdecode(argv0).split()[0]).name
        argv = [os.fsdecode(x) for x in args] if isinstance(args, (list, tuple)) else []
        probe = any(x in VERSION_FLAGS for x in argv[1:])  # a version probe runs nothing
        exe = _executable(os.fsdecode(argv0).split()[0], kw)
        stand_in = exe.is_absolute() and any(exe.resolve().is_relative_to(r)  # a test's fake
                                             for r in _STAND_IN_ROOTS)
        if tool in AUDITED and _current and not probe and not stand_in:
            if AUDITED[tool] == "vendor" and not VENDOR_MARKS & set(_current["marks"]):
                blocked = (f"{_current['nodeid']} launched the vendor tool {tool} "
                           f"({exe}) without the vendor marker (tests/conftest.py)")
                _current.setdefault("vendor", []).append(blocked)
            if os.environ.get(AUDIT_ENV):  # a blocked launch too (code that once
                with open(os.environ[AUDIT_ENV], "a") as f:  # caught it and skipped
                    f.write(json.dumps({"nodeid": _current["nodeid"], "tool": tool,
                                        "class": AUDITED[tool], "marks": _current["marks"],
                                        **({"blocked": True} if blocked else {})}) + "\n")
    except Exception:  # noqa: BLE001 (the audit never breaks a test)
        pass
    if blocked:
        raise VendorLaunchError(blocked)
    _audit_init.original(self, args, *a, **kw)


def pytest_configure(config):
    basetemp = getattr(config.option, "basetemp", None)
    if basetemp:
        _STAND_IN_ROOTS.append(Path(basetemp).resolve())
    if os.environ.get(HIDE_INJECTOR_ENV) == "1":
        _hide_injector()
    _hide_modules(os.environ.get(HIDE_MODULES_ENV, "").split(","))
    if not hasattr(_audit_init, "original"):
        _audit_init.original = subprocess.Popen.__init__
        subprocess.Popen.__init__ = _audit_init


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """A vendor-tool launch the guard stopped fails the test, whatever the code under test
    did with the exception (a launch error read as "tool missing" must not pass)."""
    report = yield
    launched = _current.get("vendor")
    if launched and call.when == "call" and report.passed:
        report.outcome = "failed"
        report.longrepr = "\n".join(launched)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _current.update(nodeid=item.nodeid,
                    marks=sorted({m.name for m in item.iter_markers()
                                  if m.name in (*TIER_MARKERS, "hardware")}))
    try:
        return (yield)
    finally:
        _current.clear()


MARKS_ENV = "ASP_TEST_COLLECT_MARKS"  # JSON file: selected test id -> tier markers


def pytest_collection_finish(session):
    path = os.environ.get(MARKS_ENV)
    if path:
        Path(path).write_text(json.dumps({
            it.nodeid: sorted({m.name for m in it.iter_markers()
                               if m.name in (*TIER_MARKERS, "hardware")})
            for it in session.items}))
    path = os.environ.get(SKIPS_ENV)
    if path:
        Path(path).write_text(json.dumps(_collect_skips))
