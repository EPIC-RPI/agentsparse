"""The real helper (``agentsparse/foreign/xrun.cpp``) compiled against a fake XRT and run.

Every other test of ``asp xclbin run`` stands in for the helper with a Python script that
re-implements it; this one compiles the helper's own source with ``g++`` against the small
fake of the three XRT headers it includes (written below, nothing of XRT is needed) and
runs it on plan files. The fake keeps the card's memory in host memory, a register file
for the raw mode, and a log of every call, so a test can see what the helper did and in
which order: the plan refusals before the load, the absolute placement check before the
start, the done word read before the start, the poll, and the checked writes of the
outputs.

The fake kernel is set by ``FAKE_XRT`` (``key=value;...``): ``regs`` (initial registers,
``off:val,...``), ``done`` (``off:mask``, the done bits), ``cor`` (1: reading the done
register clears them, as ``ap_ctrl_hs`` does), ``ack`` (``off:val``: a write of ``val`` at
``off`` clears them, as ``ap_continue`` does), ``polls`` (reads of the done register after
the start before the kernel is done; -1: never), ``cycles`` (``off``: the register that
counts the run), ``shift`` (``group:bytes``: buffers of that group are placed that far
above its base), ``idle`` (bit 2 of the word at 0x0 is set while no run is under way),
``running`` (a run already under way: that many reads of done before it is done),
``start_clears`` (the start clears the done bits: a done held until the next start),
``cus`` (the kernel has several compute units: a register access on the kernel opened
without ``:{instance}`` throws, as XRT does), ``state`` (a file the card's registers and
run are kept in, so a kernel started by one helper is still running in the next), ``log``
(the call log). Merge tier: needs ``g++`` only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.foreign import runner

FAKE_XRT = r"""
#pragma once
// A fake of the XRT native API, as much of it as asp_xrun calls (tests only).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

enum xclBOSyncDirection { XCL_BO_SYNC_BO_TO_DEVICE = 0, XCL_BO_SYNC_BO_FROM_DEVICE = 1 };
enum ert_cmd_state { ERT_CMD_STATE_NEW = 1, ERT_CMD_STATE_COMPLETED = 4,
                     ERT_CMD_STATE_TIMEOUT = 13 };

namespace fake {
inline std::map<std::string, std::string>& cfg() {
  static std::map<std::string, std::string> c;
  static bool read = false;
  if (!read) {
    read = true;
    const char* e = std::getenv("FAKE_XRT");
    std::string s = e ? e : "";
    std::stringstream ss(s);
    std::string kv;
    while (std::getline(ss, kv, ';'))
      if (kv.find('=') != std::string::npos)
        c[kv.substr(0, kv.find('='))] = kv.substr(kv.find('=') + 1);
  }
  return c;
}
inline long num(const std::string& s) { return std::stol(s, nullptr, 0); }
inline std::pair<long, long> pair(const std::string& key, long a, long b) {
  auto it = cfg().find(key);
  if (it == cfg().end()) return {a, b};
  auto p = it->second.find(':');
  return {num(it->second.substr(0, p)), num(it->second.substr(p + 1))};
}
inline void log(const std::string& line) {
  auto it = cfg().find("log");
  if (it == cfg().end()) return;
  FILE* f = std::fopen(it->second.c_str(), "a");
  if (f) { std::fprintf(f, "%s\n", line.c_str()); std::fclose(f); }
}
struct Card {
  std::map<uint32_t, uint32_t> regs;
  long left = -2;  // reads of done until the kernel is done; -2: not started
  long runs = 0;
  std::map<uint32_t, uint64_t> next;  // the next free address per memory group
  Card() {
    auto it = cfg().find("regs");
    if (it != cfg().end()) {
      std::stringstream ss(it->second);
      std::string kv;
      while (std::getline(ss, kv, ','))
        regs[(uint32_t)num(kv.substr(0, kv.find(':')))] =
            (uint32_t)num(kv.substr(kv.find(':') + 1));
    }
    if (cfg().count("running")) left = num(cfg()["running"]);
    auto st = cfg().find("state");  // the card outlives the process: the kernel's state
    if (st != cfg().end()) {
      FILE* f = std::fopen(st->second.c_str(), "r");
      if (f) {
        regs.clear();
        unsigned off, val;
        if (std::fscanf(f, "%ld %ld", &left, &runs) == 2)
          while (std::fscanf(f, "%u:%u", &off, &val) == 2) regs[off] = val;
        std::fclose(f);
      }
    }
  }
  void save() {
    auto st = cfg().find("state");
    if (st == cfg().end()) return;
    FILE* f = std::fopen(st->second.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "%ld %ld", left, runs);
    for (auto& kv : regs) std::fprintf(f, " %u:%u", kv.first, kv.second);
    std::fclose(f);
  }
};
inline Card& card() { static Card c; return c; }
}  // namespace fake

namespace xrt {
using memory_group = uint32_t;
class uuid {
 public:
  std::string to_string() const { return "aaaabbbb-cccc-dddd-eeee-ffff00001111"; }
};
class device {
 public:
  device() = default;
  explicit device(const std::string& bdf) { fake::log("device " + bdf); }
  uuid load_xclbin(const std::string& path) { fake::log("load " + path); return uuid(); }
};
class bo {
  std::shared_ptr<std::vector<uint8_t>> mem;
  uint64_t addr = 0;
 public:
  bo() = default;
  bo(const device&, size_t n, memory_group g)
      : mem(std::make_shared<std::vector<uint8_t>>(n, 0xa5)) {
    auto sh = fake::pair("shift", -1, 0);
    uint64_t base = (uint64_t)g * 0x10000000ULL;
    uint64_t& nx = fake::card().next[g];
    if (nx == 0) nx = base + ((long)g == sh.first ? (uint64_t)sh.second : 0);
    addr = nx;
    nx += (n + 4095) / 4096 * 4096;
    fake::log("bo " + std::to_string(g) + " " + std::to_string(n) + " " + std::to_string(addr));
  }
  uint64_t address() const { return addr; }
  template <typename T> T map() { return reinterpret_cast<T>(mem->data()); }
  void sync(xclBOSyncDirection d) {
    fake::log(d == XCL_BO_SYNC_BO_TO_DEVICE ? "sync to" : "sync from");
  }
};
class kernel {
 public:
  enum class cu_access_mode { exclusive, shared };
  kernel() = default;
  bool several = false;  // a kernel object over several compute units
  kernel(const device&, const uuid&, const std::string& name, cu_access_mode) {
    fake::log("kernel " + name);
    several = fake::cfg().count("cus") && name.find(":{") == std::string::npos;
  }
  int group_id(int arg) const { return arg; }
  void write_register(uint32_t off, uint32_t v) {
    fake::log("wreg " + std::to_string(off) + " " + std::to_string(v));
    auto& c = fake::card();
    auto done = fake::pair("done", 0, 2);
    auto ack = fake::pair("ack", -1, 0);
    if ((long)off == ack.first && (long)v == ack.second) {  // the acknowledgement
      c.regs[done.first] &= ~(uint32_t)done.second;
    } else if (off == 0 && (v & 1)) {  // ap_start
      c.left = fake::pair("polls", 2, 0).first;
      ++c.runs;
      if (fake::cfg().count("start_clears")) c.regs[done.first] &= ~(uint32_t)done.second;
    } else if ((long)off != done.first) {
      c.regs[off] = v;
    }
    c.save();
  }
  uint32_t read_register(uint32_t off) {
    if (several)  // XRT 2.16's refusal
      throw std::runtime_error("Cannot read or write kernel with multiple compute units");
    auto& c = fake::card();
    auto done = fake::pair("done", 0, 2);
    if ((long)off == done.first && c.left > -2) {
      if (c.left == 0) {
        c.regs[off] |= (uint32_t)done.second;
        c.left = -2;
        auto cyc = fake::cfg().find("cycles");
        if (cyc != fake::cfg().end()) c.regs[(uint32_t)fake::num(cyc->second)] = 1000 + c.runs;
      } else if (c.left > 0) {
        --c.left;
      }
    }
    uint32_t v = c.regs[off];
    if (off == 0 && fake::cfg().count("idle"))  // ap_idle: set while no run is under way
      v = c.left == -2 ? (v | 4u) : (v & ~4u);
    if ((long)off == done.first && fake::cfg().count("cor") && fake::cfg()["cor"] == "1")
      c.regs[off] &= ~(uint32_t)done.second;
    c.save();
    fake::log("rreg " + std::to_string(off) + " " + std::to_string(v));
    return v;
  }
};
class run {
 public:
  explicit run(const kernel&) {}
  void set_arg(int i, const bo&) { fake::log("set_arg " + std::to_string(i)); }
  void set_arg(int i, const void*, size_t n) {
    fake::log("set_arg " + std::to_string(i) + " " + std::to_string(n) + " B");
  }
  void start() { fake::log("start"); }
  ert_cmd_state wait(std::chrono::milliseconds) {
    fake::log("wait");
    return (ert_cmd_state)fake::pair("wait_state", ERT_CMD_STATE_COMPLETED, 0).first;
  }
  void abort() { fake::log("abort"); }
};
}  // namespace xrt
"""

needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="needs g++")


@pytest.fixture(scope="module")
def xrun(tmp_path_factory) -> Path:
    """The helper's own source, built against the fake XRT."""
    d = tmp_path_factory.mktemp("fake_xrt")
    inc = d / "include" / "xrt"
    inc.mkdir(parents=True)
    (inc / "fake_xrt.h").write_text(FAKE_XRT)
    for h in ("xrt_bo.h", "xrt_device.h", "xrt_kernel.h"):
        (inc / h).write_text('#pragma once\n#include "fake_xrt.h"\n')
    exe = d / "asp_xrun_fake"
    r = subprocess.run(["g++", "-O0", "-std=c++17", f"-I{d / 'include'}",
                        str(runner.HELPER_SRC), "-o", str(exe)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    return exe


def call(exe: Path, tmp_path: Path, lines: list[str], **fake: str):
    """Run the helper on ``lines``: (exit status, RESULT, the fake's call log)."""
    log = tmp_path / "calls.log"
    log.unlink(missing_ok=True)
    plan = tmp_path / "plan.tsv"
    plan.write_text("\n".join(lines) + "\n")
    env = dict(os.environ, FAKE_XRT=";".join(f"{k}={v}" for k, v in
                                             {**fake, "log": str(log)}.items()))
    r = subprocess.run([str(exe), str(plan)], capture_output=True, text=True, env=env,
                       timeout=60)
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    result = json.loads(last[-1][len("RESULT "):]) if last else None
    calls = log.read_text().splitlines() if log.is_file() else []
    return r.returncode, result, calls


HEAD = ["xclbin\t/x/made_up.xclbin", "device\t0000:99:00.1", "kernel\tacc_k",
        "timeout_ms\t2000"]


def args_plan(tmp_path: Path, out: str) -> list[str]:
    src = tmp_path / "in.bin"
    src.write_bytes(bytes(range(256)) * 16)
    return HEAD + ["idle\t0\t4", "buf\t0\t4096\tsrc", "buf\t1\t4096\tdst",
                   f"fill\tsrc\t0\t0\t4096\t{src}", f"read\tsrc\t0\t4096\t{out}",
                   "scalar\t2\t07000000"]


@needs_gxx
def test_an_args_run_moves_the_bytes_and_says_ok(xrun, tmp_path):
    rc, res, calls = call(xrun, tmp_path, args_plan(tmp_path, str(tmp_path / "back.bin")),
                          idle="1")
    assert rc == 0 and res["ok"] is True and res["mode"] == "args"
    assert res["idle_before_start"] == "yes" and calls.index("rreg 0 4") < calls.index("sync to")
    assert (tmp_path / "back.bin").read_bytes() == bytes(range(256)) * 16
    assert calls.index("set_arg 2 4 B") < calls.index("start") < calls.index("wait")
    assert res["addresses"] == {"src": 0, "dst": 0x10000000}


@needs_gxx
@pytest.mark.parametrize("length", [64, 4096])
def test_an_output_that_cannot_be_written_whole_fails_the_run(xrun, tmp_path, length):
    """``/dev/full`` refuses every byte. A large read goes to the file at ``write``; 64
    bytes stay in the stream's buffer and fail only at the flush on close. Before: the
    helper checked the stream after ``write`` only, the close in the destructor went
    unchecked, and a 64-byte output said ``ok: true`` with exit 0."""
    lines = [ln.replace("read\tsrc\t0\t4096\t", f"read\tsrc\t0\t{length}\t")
             for ln in args_plan(tmp_path, "/dev/full")]
    assert f"read\tsrc\t0\t{length}\t/dev/full" in lines
    rc, res, _ = call(xrun, tmp_path, lines, idle="1")
    assert rc != 0 and res["ok"] is False
    assert "cannot write /dev/full" in res["error"]


@needs_gxx
def test_a_kernel_that_does_not_complete_fails_the_run(xrun, tmp_path):
    rc, res, calls = call(xrun, tmp_path, args_plan(tmp_path, str(tmp_path / "b.bin")),
                          wait_state="13", idle="1")
    assert rc != 0 and res["ok"] is False and "did not complete (ert state 13)" in res["error"]
    assert "abort" in calls and not (tmp_path / "b.bin").exists()


@needs_gxx
def test_a_short_input_file_fails_before_the_start(xrun, tmp_path):
    lines = args_plan(tmp_path, str(tmp_path / "b.bin"))
    (tmp_path / "in.bin").write_bytes(b"x" * 100)
    rc, res, calls = call(xrun, tmp_path, lines, idle="1")
    assert rc != 0 and "short read of" in res["error"] and "start" not in calls


@needs_gxx
def test_plan_refusals_come_before_the_card_is_opened(xrun, tmp_path):
    rc, res, calls = call(xrun, tmp_path, HEAD + ["mode\traw", "buf\t0\t4096\tsrc",
                                                  "arg\t1\tsrc"])
    assert rc != 0 and "not in mode raw" in res["error"] and calls == []
    rc, res, calls = call(xrun, tmp_path, HEAD + ["wreg\t16\tval\t1"])
    assert rc != 0 and "need mode raw" in res["error"] and calls == []


@needs_gxx
def test_a_misplaced_absolute_buffer_is_refused_before_the_start(xrun, tmp_path):
    rc, res, calls = call(xrun, tmp_path, HEAD + ["mode\traw", f"mem\t2\t4096\t{0x20000000}\tb2",
                                                  "start\t0\t1", "done\t0\t2"], shift="2:4096")
    assert rc != 0 and "allocated at 0x20001000, not at 0x20000000" in res["error"]
    assert not any(c.startswith("wreg") for c in calls)


# ── raw mode: the done word before the start, the poll ───────────────────────────────


def raw_plan(tmp_path: Path, after: tuple[str, ...] = ()) -> list[str]:
    return HEAD + ["mode\traw", "mem\t1\t4096\t-1\tb1", "wreg\t16\tlo\tb1", "wreg\t20\thi\tb1",
                   "start\t0\t1", "done\t0\t2", *after, "rreg\t40\tcycles"]


@needs_gxx
def test_a_raw_run_polls_until_done_and_counts_the_polls(xrun, tmp_path):
    rc, res, calls = call(xrun, tmp_path, raw_plan(tmp_path), polls="5", cycles="40")
    assert rc == 0 and res["ok"] is True
    assert res["polls"] == 6 and res["registers"] == {"cycles": 1001}
    assert res["done_before_start"] == 0 and "stale_done_cleared_by" not in res
    assert res["idle_before_start"] == "unknown"  # the plan names no control word
    start = calls.index("wreg 0 1")
    assert calls[start - 1].startswith("wreg 20 ")  # the address words, then the start
    # the done word is read before the buffers are filled and moved to the card
    assert calls.index("rreg 0 0") < calls.index("sync to") < start


@needs_gxx
def test_a_done_never_seen_low_after_the_start_fails_the_run(xrun, tmp_path):
    """An earlier run that timed out left a sticky done bit set, and nothing the job knows
    clears it (no clear-on-read, no acknowledgement). Before the fix the helper wrote
    the start, the first poll saw the old done, and the registers were read as this run's
    (polls 1, ok). Now the start is written (the done may be one the start clears) and the
    done is accepted only once seen low after it: never low fails the run."""
    lines = [ln.replace("timeout_ms\t2000", "timeout_ms\t50") for ln in raw_plan(tmp_path)]
    rc, res, calls = call(xrun, tmp_path, lines, regs="0:6,40:777", polls="5", cycles="40")
    assert rc != 0 and res["ok"] is False
    assert "set before the start and never seen low after it" in res["error"]
    assert "may be an earlier run's, or this run finished before the first poll could " \
           "see done low" in res["error"]
    assert "wreg 0 1" in calls and "registers" not in res
    assert res["done_before_start"] == 6 and res["stale_done_cleared_by"] == "none"
    assert res["polls"] > 1


@needs_gxx
def test_a_done_held_until_the_next_start_is_accepted_once_seen_low(xrun, tmp_path):
    """Hand-written RTL that holds a level done until the next start: the bit cannot be
    cleared before the start; the run goes on, sees done low after the start, then high."""
    rc, res, calls = call(xrun, tmp_path, raw_plan(tmp_path), regs="0:2", start_clears="1",
                          polls="3", cycles="40")
    assert rc == 0 and res["ok"] is True, res
    assert res["done_before_start"] == 2 and res["stale_done_cleared_by"] == "start"
    assert res["polls"] == 4 and res["registers"] == {"cycles": 1001}


@needs_gxx
def test_acknowledgements_are_not_written_before_the_start_when_a_read_cleared_done(
        xrun, tmp_path):
    rc, res, calls = call(xrun, tmp_path, raw_plan(tmp_path, ("areg\t0\tval\t16",)),
                          regs="0:6", cor="1", ack="0:16", polls="2", cycles="40")
    assert rc == 0 and res["stale_done_cleared_by"] == "read"
    assert "wreg 0 16" not in calls[:calls.index("wreg 0 1")]


@needs_gxx
def test_args_mode_refuses_a_kernel_that_is_not_idle(xrun, tmp_path):
    """A kernel still running (idle low): nothing is filled, moved or started."""
    rc, res, calls = call(xrun, tmp_path, args_plan(tmp_path, str(tmp_path / "b.bin")),
                          idle="1", running="1000")
    assert rc != 0 and "the kernel is not idle" in res["error"]
    assert res["idle_before_start"] == "no"
    assert "sync to" not in calls and "start" not in calls


@needs_gxx
def test_a_kernel_still_running_from_a_timed_out_run_is_refused_before_the_fills(
        xrun, tmp_path):
    """The card outlives the helper: the first run's poll limit ends before its kernel is
    done; the next helper finds the kernel still running. With the control word declared
    (``idle``), the next run is refused before any buffer is filled; without it the helper
    cannot tell, and says so (``idle_before_start: unknown``)."""
    state = tmp_path / "card.state"
    fast = [ln.replace("timeout_ms\t2000", "timeout_ms\t1") for ln in raw_plan(tmp_path)]
    declared = fast[:4] + ["idle\t0\t4"] + fast[4:]
    rc, res, _ = call(xrun, tmp_path, declared, idle="1", polls="100000000",
                      state=str(state))
    assert rc != 0 and "done not seen within 1 ms" in res["error"]
    rc, res, calls = call(xrun, tmp_path, declared, idle="1", polls="100000000",
                          state=str(state))
    assert rc != 0 and "the kernel is not idle" in res["error"]
    assert "sync to" not in calls and "wreg 0 1" not in calls
    rc, res, calls = call(xrun, tmp_path, fast, idle="1", polls="100000000",
                          state=str(state))
    assert res["idle_before_start"] == "unknown" and "sync to" in calls


@needs_gxx
def test_a_stale_done_cleared_on_read_lets_the_run_start(xrun, tmp_path):
    """``ap_ctrl_hs``: ap_done clears when read; the read before the start clears it."""
    rc, res, calls = call(xrun, tmp_path, raw_plan(tmp_path), regs="0:6", cor="1",
                          polls="3", cycles="40")
    assert rc == 0 and res["ok"] is True and res["done_before_start"] == 6
    assert res["stale_done_cleared_by"] == "read" and res["polls"] == 4
    assert res["registers"] == {"cycles": 1001}


@needs_gxx
def test_a_stale_done_cleared_by_the_jobs_acknowledgement_lets_the_run_start(xrun, tmp_path):
    """A sticky done cleared by the job's own ``after`` writes (ap_continue = 0x10 at 0x0),
    written before the start too."""
    rc, res, calls = call(xrun, tmp_path, raw_plan(tmp_path, ("areg\t0\tval\t16",)),
                          regs="0:6", ack="0:16", polls="2", cycles="40")
    assert rc == 0 and res["ok"] is True and res["stale_done_cleared_by"] == "after"
    start = calls.index("wreg 0 1")
    assert "wreg 0 16" in calls[:start] and "wreg 0 16" in calls[start:]
    assert res["polls"] == 3


@needs_gxx
def test_a_raw_poll_that_never_sees_done_fails(xrun, tmp_path):
    lines = [ln.replace("timeout_ms\t2000", "timeout_ms\t50") for ln in raw_plan(tmp_path)]
    rc, res, _ = call(xrun, tmp_path, lines, polls="-1")
    assert rc != 0 and "done not seen within 50 ms" in res["error"]
    assert res["polls"] > 1 and "registers" not in res


@needs_gxx
def test_a_clear_on_read_done_seen_by_the_idle_read_is_the_done_before_the_start(
        xrun, tmp_path):
    """The idle read and the done read are one word (0x0): on a clear-on-read kernel the
    idle read itself clears a stale done. Before: done_before_start was the word after
    it (4), and the record said no stale done."""
    lines = raw_plan(tmp_path)
    lines = lines[:4] + ["idle\t0\t4"] + lines[4:]
    rc, res, calls = call(xrun, tmp_path, lines, regs="0:2", cor="1", idle="1", polls="2",
                          cycles="40")
    assert rc == 0 and res["idle_before_start"] == "yes"
    assert res["done_before_start"] == 6 and res["stale_done_cleared_by"] == "read"


@needs_gxx
def test_a_kernel_of_several_compute_units_is_opened_by_its_instance(xrun, tmp_path):
    """XRT refuses a register access on a kernel opened over several compute units. The
    plan opens ``name:{instance}`` when the job names the instance, and reads no idle
    word when it names none (idle unknown), as a job that ran before still runs."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_foreign_repairs import view

    from agentsparse.foreign import job as jobmod

    v = view()
    inst = v["kernels"][0]["instances"][0]
    v["kernels"][0]["instances"] = [{**inst, "name": "acc_k_1"}, {**inst, "name": "acc_k_2"}]
    (tmp_path / "in.bin").write_bytes(bytes(range(256)) * 16)

    def lines(kernel: str) -> list[str]:
        job = tmp_path / "job.toml"
        job.write_text(f'xclbin = "{tmp_path / "k.xclbin"}"\nkernel = "{kernel}"\n'
                       '[buffers.src]\nfile = "in.bin"\nread = "back.bin"\n'
                       '[buffers.dst]\nsize = 4096\n[scalars]\nn = 7\n')
        j = jobmod.load(job)
        return jobmod.plan(j, v).lines(Path("/x/made_up.xclbin"), "0000:99:00.1", 2.0,
                                       tmp_path / "out")

    (tmp_path / "out").mkdir()
    named = lines("acc_k:{acc_k_2}")
    assert "kernel\tacc_k:{acc_k_2}" in named and "idle\t0\t4" in named
    rc, res, _ = call(xrun, tmp_path, named, idle="1", cus="2")
    assert rc == 0 and res["idle_before_start"] == "yes", res
    unnamed = lines("acc_k")
    assert "kernel\tacc_k" in unnamed and not any(ln.startswith("idle") for ln in unnamed)
    rc, res, _ = call(xrun, tmp_path, unnamed, idle="1", cus="2")
    assert rc == 0 and res["idle_before_start"] == "unknown", res
    rc, res, _ = call(xrun, tmp_path, unnamed[:4] + ["idle\t0\t4"] + unnamed[4:],
                      idle="1", cus="2")
    assert rc != 0 and "multiple compute units" in res["error"]  # why it is not read
