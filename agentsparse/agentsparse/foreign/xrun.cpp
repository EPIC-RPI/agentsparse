// asp_xrun: run one kernel of any xclbin on the XRT native API, from a plan file written
// by agentsparse.foreign.runner (docs/foreign-xclbin.md). Built once per XRT install and
// source digest into the user's cache; one run per process.
//
// The plan: one directive per line, fields separated by TABs, a path always last.
//   xclbin     <path>
//   device     <bdf>
//   kernel     <name>                       (kernel or kernel:{instance})
//   timeout_ms <n>
//   buf        <arg index> <bytes> <name>   (allocated in the argument's memory bank)
//   mem        <memory index> <bytes> <must-be-at address, or -1> <name>
//                                           (allocated on that bank; with an address, the
//                                           run is refused unless XRT placed it there)
//   arg        <arg index> <name>           (another argument set to that same buffer)
//   fill       <name> <buffer offset> <file offset> <length> <path>
//   scalar     <arg index> <little-endian bytes as hex>
//   read       <name> <buffer offset> <length> <path>
// Raw-register mode (no argument is set, no xrt::run):
//   mode       raw
//   wreg       <offset> val <word> | lo <name> | hi <name>   (before the start, in order)
//   start      <offset> <word>
//   done       <offset> <mask>              (poll until (word & mask) == mask, timeout_ms,
//                                           and read once more after the deadline)
// Both modes:
//   idle       <offset> <mask>              (the kernel's control word, read before any
//                                           buffer is filled: refused unless the idle bits
//                                           are set, an earlier run may still be running)
// The kernel's state before anything is written to the card (raw mode): the done word is
// read after the buffers are allocated and before they are filled. Done bits an earlier
// run left set are cleared by a second read (clear-on-read, ap_ctrl_hs) or by the areg
// writes (the job's acknowledgement, ap_continue); bits that stay set (a done held until
// the next start) are recorded, and a done seen after the start is then accepted only
// once the done bits have been seen low after the start: never low means the done seen is
// the earlier run's, and the run fails.
//   areg       <offset> val <word> | lo <name> | hi <name>   (once done is seen)
//   rreg       <offset> <name>              (read after the run, into the RESULT)
// Every buffer is zeroed, filled, and moved to the card; the kernel runs once; every
// buffer named by a read comes back whole and the asked range is written out; every
// output file is closed and checked (a failed write or close, or a file of another size
// than the range, fails the run).
// The last line on stdout is `RESULT {json}` (hwtools/xrt.py parse_result_line); the exit
// status is 0 only with `"ok": true`.
//
// Raw mode drives the control registers through xrt::kernel::write_register and
// read_register on the kernel opened exclusive. XRT 2.16 marks them deprecated in favour
// of xrt::ip, which is for user-managed IP; the kernels raw mode is for are XRT-managed
// (ap_ctrl_hs in IP_LAYOUT), and these two calls are the ones their own hosts use.
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <string>
#include <vector>

namespace {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::vector<std::string> split_tabs(const std::string& line) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : line) {
    if (c == '\t') {
      out.push_back(cur);
      cur.clear();
    } else {
      cur += c;
    }
  }
  out.push_back(cur);
  return out;
}

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o;
}

struct Buf {
  int arg = -1;         // argument index; -1 for a buffer placed on a bank
  int mem = -1;         // memory index of a buffer placed on a bank
  long long must_at = -1;  // the address it must get (absolute addressing), or -1
  size_t bytes = 0;
  xrt::bo bo;
  uint8_t* p = nullptr;
  bool read_back = false;
};
struct Fill { std::string name; size_t at, from, len; std::string path; };
struct Read { std::string name; size_t at, len; std::string path; };
struct Scalar { int arg; std::vector<uint8_t> bytes; };
struct Alias { int arg; std::string name; };
struct Reg { uint32_t offset; std::string how; uint64_t value; std::string name; };

int fail(const std::string& what, const std::string& timing) {
  std::cerr << "ERROR " << what << "\n";
  std::cout << "RESULT {\"ok\": false, \"error\": \"" << esc(what) << "\"" << timing << "}"
            << std::endl;
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: asp_xrun PLAN\n";
    return 1;
  }
  std::ifstream plan(argv[1]);
  if (!plan) return fail(std::string("cannot read plan ") + argv[1], "");
  std::string xclbin, bdf, kname;
  long timeout_ms = 60000;
  std::map<std::string, Buf> bufs;
  std::vector<std::string> order;
  std::vector<Fill> fills;
  std::vector<Read> reads;
  std::vector<Scalar> scalars;
  std::vector<Alias> aliases;
  std::vector<Reg> wregs, aregs, rregs;
  bool raw = false;
  uint32_t start_off = 0, start_val = 1, done_off = 0, done_mask = 2;
  long idle_off = -1;
  uint32_t idle_mask = 4;
  std::string line;
  while (std::getline(plan, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto f = split_tabs(line);
    const std::string& d = f[0];
    try {
      if (d == "xclbin" && f.size() == 2) xclbin = f[1];
      else if (d == "device" && f.size() == 2) bdf = f[1];
      else if (d == "kernel" && f.size() == 2) kname = f[1];
      else if (d == "timeout_ms" && f.size() == 2) timeout_ms = std::stol(f[1]);
      else if (d == "buf" && f.size() == 4) {
        Buf b;
        b.arg = std::stoi(f[1]);
        b.bytes = std::stoull(f[2]);
        bufs[f[3]] = b;
        order.push_back(f[3]);
      } else if (d == "mem" && f.size() == 5) {
        Buf b;
        b.mem = std::stoi(f[1]);
        b.bytes = std::stoull(f[2]);
        b.must_at = std::stoll(f[3]);
        bufs[f[4]] = b;
        order.push_back(f[4]);
      } else if (d == "arg" && f.size() == 3) {
        aliases.push_back({std::stoi(f[1]), f[2]});
      } else if (d == "mode" && f.size() == 2 && f[1] == "raw") {
        raw = true;
      } else if ((d == "wreg" || d == "areg") && f.size() == 4 &&
                 (f[2] == "val" || f[2] == "lo" || f[2] == "hi")) {
        Reg r{(uint32_t)std::stoul(f[1]), f[2], 0, ""};
        if (f[2] == "val") r.value = std::stoull(f[3]); else r.name = f[3];
        (d == "wreg" ? wregs : aregs).push_back(r);
      } else if (d == "start" && f.size() == 3) {
        start_off = (uint32_t)std::stoul(f[1]);
        start_val = (uint32_t)std::stoul(f[2]);
      } else if (d == "done" && f.size() == 3) {
        done_off = (uint32_t)std::stoul(f[1]);
        done_mask = (uint32_t)std::stoul(f[2]);
      } else if (d == "idle" && f.size() == 3) {
        idle_off = (long)std::stoul(f[1]);
        idle_mask = (uint32_t)std::stoul(f[2]);
      } else if (d == "rreg" && f.size() == 3) {
        rregs.push_back({(uint32_t)std::stoul(f[1]), "read", 0, f[2]});
      } else if (d == "fill" && f.size() == 6) {
        fills.push_back({f[1], std::stoull(f[2]), std::stoull(f[3]), std::stoull(f[4]), f[5]});
      } else if (d == "read" && f.size() == 5) {
        reads.push_back({f[1], std::stoull(f[2]), std::stoull(f[3]), f[4]});
      } else if (d == "scalar" && f.size() == 3) {
        Scalar s;
        s.arg = std::stoi(f[1]);
        for (size_t i = 0; i + 1 < f[2].size(); i += 2)
          s.bytes.push_back((uint8_t)std::stoul(f[2].substr(i, 2), nullptr, 16));
        scalars.push_back(s);
      } else {
        return fail("bad plan line: " + line, "");
      }
    } catch (const std::exception& e) {
      return fail("bad plan line: " + line + " (" + e.what() + ")", "");
    }
  }
  if (xclbin.empty() || bdf.empty() || kname.empty())
    return fail("plan needs xclbin, device and kernel", "");
  for (auto& r : reads) {
    if (!bufs.count(r.name)) return fail("read of unknown buffer " + r.name, "");
    bufs[r.name].read_back = true;
  }
  for (auto& a : aliases) {
    if (!bufs.count(a.name) || bufs[a.name].arg < 0)
      return fail("argument " + std::to_string(a.arg) + " names unknown buffer " + a.name, "");
  }
  if (raw && !aliases.empty()) return fail("arg directives set arguments: not in mode raw", "");
  for (auto* regs : {&wregs, &aregs})
    for (auto& r : *regs)
      if (r.how != "val" && !bufs.count(r.name))
        return fail("register write takes the address of unknown buffer " + r.name, "");
  if (!raw && (!wregs.empty() || !aregs.empty() || !rregs.empty()))
    return fail("register directives need mode raw", "");

  std::ostringstream t;  // the phase timings, appended to RESULT
  t << std::setprecision(9);
  std::cout << std::setprecision(9);
  double t0 = now_s();
  try {
    xrt::device dev(bdf);
    double ts = now_s();
    auto uuid = dev.load_xclbin(xclbin);
    double load_s = now_s() - ts;
    xrt::kernel k(dev, uuid, kname, xrt::kernel::cu_access_mode::exclusive);
    t << ", \"load_s\": " << load_s;

    ts = now_s();
    std::ostringstream addrs;  // every buffer's device address, appended to RESULT
    for (auto& name : order) {
      Buf& b = bufs[name];
      size_t n = b.bytes ? b.bytes : 4096;
      b.bo = b.mem >= 0 ? xrt::bo(dev, n, (xrt::memory_group)b.mem)
                        : xrt::bo(dev, n, k.group_id(b.arg));
      uint64_t a = b.bo.address();
      addrs << (addrs.tellp() > 0 ? ", " : "") << "\"" << esc(name) << "\": " << a;
      if (b.must_at >= 0 && a != (uint64_t)b.must_at) {
        std::ostringstream why;
        why << "buffer " << name << " was allocated at 0x" << std::hex << a
            << ", not at 0x" << b.must_at << " (the base of memory " << std::dec << b.mem
            << "): the kernel addresses that bank absolutely; refused before the start";
        return fail(why.str(), t.str() + ", \"addresses\": {" + addrs.str() + "}");
      }
      b.p = b.bo.map<uint8_t*>();
      std::memset(b.p, 0, n);
    }
    t << ", \"alloc_s\": " << now_s() - ts << ", \"addresses\": {" << addrs.str() << "}";

    auto word = [&](const Reg& r) -> uint32_t {
      if (r.how == "val") return (uint32_t)r.value;
      uint64_t a = bufs.at(r.name).bo.address();
      return (uint32_t)(r.how == "lo" ? (a & 0xffffffffULL) : (a >> 32));
    };
    // the kernel's state before anything is written to the card: a kernel still running
    // from an earlier run would read the buffers being filled and end this run's poll
    uint32_t control = 0;  // the idle read's word (it may clear a clear-on-read done)
    if (idle_off >= 0) {
      uint32_t c = k.read_register((uint32_t)idle_off);
      control = c;
      if ((c & idle_mask) != idle_mask) {
        std::ostringstream why;
        why << "the kernel is not idle (control word 0x" << std::hex << c << " at 0x"
            << idle_off << ", idle bits 0x" << idle_mask << " not set): an earlier run may "
            << "still be running; refused before any buffer was filled";
        t << ", \"idle_before_start\": \"no\", \"control_before_start\": " << c;
        return fail(why.str(), t.str());
      }
      t << ", \"idle_before_start\": \"yes\"";
    } else {
      t << ", \"idle_before_start\": \"unknown\"";
    }
    bool low_seen = true;  // the done bits seen low since the last done (raw mode)
    std::string cleared;   // how done bits set before the start were cleared
    if (raw) {
      // the idle read was of this same word: what it saw is what was there before (a
      // clear-on-read done is gone after it)
      uint32_t before = idle_off == (long)done_off ? control : k.read_register(done_off);
      t << ", \"done_before_start\": " << before;
      if (before & done_mask) {
        uint32_t again = k.read_register(done_off);  // clears them on ap_ctrl_hs
        cleared = "read";
        if ((again & done_mask) && !aregs.empty()) {
          for (auto& r : aregs) k.write_register(r.offset, word(r));  // the acknowledgement
          again = k.read_register(done_off);
          cleared = "after";
        }
        if (again & done_mask) {  // held until the next start, or never cleared
          cleared = "";
          low_seen = false;
        }
      }
      if (!cleared.empty()) t << ", \"stale_done_cleared_by\": \"" << cleared << "\"";
    }

    ts = now_s();
    size_t filled = 0;
    for (auto& f : fills) {
      Buf& b = bufs.at(f.name);
      if (f.at + f.len > b.bytes)
        return fail("fill of " + f.name + " past the end of the buffer", t.str());
      std::ifstream in(f.path, std::ios::binary);
      if (!in) return fail("cannot open " + f.path, t.str());
      in.seekg((std::streamoff)f.from);
      in.read((char*)b.p + f.at, (std::streamsize)f.len);
      if ((size_t)in.gcount() != f.len)
        return fail("short read of " + f.path, t.str());
      filled += f.len;
    }
    t << ", \"fill_s\": " << now_s() - ts << ", \"bytes_filled\": " << filled;

    ts = now_s();
    size_t to_dev = 0;
    for (auto& name : order) {
      bufs[name].bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      to_dev += bufs[name].bytes;
    }
    t << ", \"h2d_s\": " << now_s() - ts << ", \"bytes_to_device\": " << to_dev;

    if (raw) {
      bool held = !low_seen;  // done bits held from before the start
      for (auto& r : wregs) k.write_register(r.offset, word(r));
      ts = now_s();
      k.write_register(start_off, start_val);
      uint32_t v = 0;
      long polls = 0;
      bool seen = false;
      while (!seen) {
        bool late = (now_s() - ts) * 1000.0 > (double)timeout_ms;  // one read past it
        v = k.read_register(done_off);
        ++polls;
        if ((v & done_mask) == 0) low_seen = true;
        else if ((v & done_mask) == done_mask && low_seen) seen = true;
        if (late) break;
      }
      double kern = now_s() - ts;
      t << ", \"kernel_s\": " << kern << ", \"polls\": " << polls
        << ", \"done_word\": " << v;
      if (held) t << ", \"stale_done_cleared_by\": \"" << (low_seen ? "start" : "none") << "\"";
      if (!seen && held && !low_seen) {
        std::ostringstream why;
        why << "the done bits (0x" << std::hex << done_mask << " at 0x" << done_off
            << ") were set before the start and never seen low after it within " << std::dec
            << timeout_ms << " ms: the done seen may be an earlier run's, or this run "
            << "finished before the first poll could see done low";
        return fail(why.str(), t.str());
      }
      if (!seen)
        return fail("done not seen within " + std::to_string(timeout_ms) +
                    " ms (raw mode: the kernel may still be running)", t.str());
      for (auto& r : aregs) k.write_register(r.offset, word(r));
      std::ostringstream regs;
      for (auto& r : rregs) {
        regs << (regs.tellp() > 0 ? ", " : "") << "\"" << esc(r.name)
             << "\": " << k.read_register(r.offset);
      }
      t << ", \"registers\": {" << regs.str() << "}";
    } else {
      xrt::run r(k);
      for (auto& name : order)
        if (bufs[name].arg >= 0) r.set_arg(bufs[name].arg, bufs[name].bo);
      for (auto& a : aliases) r.set_arg(a.arg, bufs[a.name].bo);
      for (auto& s : scalars)
        r.set_arg(s.arg, static_cast<const void*>(s.bytes.data()), s.bytes.size());
      ts = now_s();
      r.start();
      auto st = r.wait(std::chrono::milliseconds(timeout_ms));
      double kern = now_s() - ts;
      t << ", \"kernel_s\": " << kern << ", \"state\": " << (int)st;
      if (st != ERT_CMD_STATE_COMPLETED) {
        try { r.abort(); } catch (...) {}
        return fail("kernel did not complete (ert state " + std::to_string((int)st) + ")",
                    t.str());
      }
    }

    ts = now_s();
    size_t from_dev = 0;
    for (auto& name : order) {
      if (!bufs[name].read_back) continue;
      bufs[name].bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      from_dev += bufs[name].bytes;
    }
    t << ", \"d2h_s\": " << now_s() - ts << ", \"bytes_from_device\": " << from_dev;

    ts = now_s();
    for (auto& rd : reads) {
      Buf& b = bufs.at(rd.name);
      size_t len = rd.len ? rd.len : b.bytes - rd.at;
      if (rd.at + len > b.bytes)
        return fail("read of " + rd.name + " past the end of the buffer", t.str());
      std::ofstream out(rd.path, std::ios::binary | std::ios::trunc);
      if (!out) return fail("cannot write " + rd.path + " (open failed)", t.str());
      out.write((const char*)b.p + rd.at, (std::streamsize)len);
      if (!out) return fail("cannot write " + rd.path + " (write failed)", t.str());
      out.close();  // the last buffered bytes are written here: checked, not left to ~ofstream
      if (out.fail()) return fail("cannot write " + rd.path + " (flush or close failed)", t.str());
      struct stat st;
      if (::stat(rd.path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (size_t)st.st_size != len)
        return fail("cannot write " + rd.path + ": " + std::to_string(st.st_size) + " of " +
                    std::to_string(len) + " bytes written", t.str());
    }
    t << ", \"write_s\": " << now_s() - ts;
    std::cout << "RESULT {\"ok\": true, \"bdf\": \"" << esc(bdf) << "\", \"xclbin_uuid\": \""
              << uuid.to_string() << "\", \"kernel\": \"" << esc(kname) << "\", \"mode\": \""
              << (raw ? "raw" : "args") << "\"" << t.str()
              << ", \"total_s\": " << now_s() - t0 << "}" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    return fail(std::string("XRT: ") + e.what(), t.str());
  }
}
