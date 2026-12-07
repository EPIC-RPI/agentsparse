// op_example.cpp: the minimal example harness `asp export cmodel` builds for an operator
// unit (agentsparse, docs/export.md). Apache-2.0, as the agentsparse package.
//
// usage: V<top> DIR
// DIR holds what `asp export cmodel --run-example` writes for one golden frame:
//   call.txt      one setting per line: cfg_user U, cfg_frames N, frame_bytes B,
//                 opnd K BASE BYTES (operand table entry K), region BASE FILE (memory the
//                 unit reads, FILE in DIR), latency L, max_cycles C
//   in.bin        the stream operand as the shell feeds it (frames of frame_bytes)
//   expected.bin  the golden output frames (optional)
// writes DIR/out.bin (every output beat in order) and prints one result line; exit 0 when
// out.bin equals expected.bin (or there is none), 1 when it differs, 2 on a bad setup,
// 3 when the call did not finish within max_cycles.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "asp_model.h"
#include "asp_ports.h"

using M = asp::Model<asp_gen::Unit>;

static std::vector<uint8_t> slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " DIR (call.txt, in.bin, expected.bin)\n";
    return 2;
  }
  const std::string dir = argv[1];
  try {
    M m(argc, argv);
    asp::Source<M> in(m, "in_");
    asp::Sink<M> out(m, "out_");
    int latency = 8;
    uint64_t max_cycles = 50000000, cfg_user = 0, cfg_frames = 0, frame_bytes = 0;
    const int n_opnd = m.width("cfg_opnd_bytes") / 32;
    const int addr_bytes = m.width("cfg_opnd_base") / n_opnd / 8;
    std::vector<uint8_t> base(m.port("cfg_opnd_base").bytes(), 0);
    std::vector<uint8_t> nbytes(m.port("cfg_opnd_bytes").bytes(), 0);
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> regions;
    std::ifstream call(dir + "/call.txt");
    if (!call) throw std::runtime_error("no " + dir + "/call.txt");
    for (std::string line; std::getline(call, line);) {
      std::istringstream s(line);
      std::string key;
      s >> key;
      if (key.empty() || key[0] == '#') continue;
      if (key == "cfg_user") s >> cfg_user;
      else if (key == "cfg_frames") s >> cfg_frames;
      else if (key == "frame_bytes") s >> frame_bytes;
      else if (key == "latency") s >> latency;
      else if (key == "max_cycles") s >> max_cycles;
      else if (key == "opnd") {
        int k;
        uint64_t b, n;
        s >> k >> b >> n;
        if (k < 0 || k >= n_opnd) throw std::runtime_error("operand entry out of range");
        for (int i = 0; i < addr_bytes; ++i) base[k * addr_bytes + i] = uint8_t(b >> (8 * i));
        for (int i = 0; i < 4; ++i) nbytes[k * 4 + i] = uint8_t(n >> (8 * i));
      } else if (key == "region") {
        uint64_t b;
        std::string file;
        s >> b >> file;
        regions.emplace_back(b, slurp(dir + "/" + file));
      } else {
        throw std::runtime_error("call.txt: unknown setting " + key);
      }
    }
    asp::MemoryPort<M> mem(m, "req_", "rsp_", latency);
    for (auto& r : regions) mem.region(r.first, r.second.data(), r.second.size());
    m.set("cfg_user", cfg_user);
    m.set("cfg_frames", cfg_frames);
    m.set_bytes("cfg_opnd_base", base.data(), base.size());
    m.set_bytes("cfg_opnd_bytes", nbytes.data(), nbytes.size());
    m.set("start", 0);
    m.reset(16);
    const std::vector<uint8_t> stream = slurp(dir + "/in.bin");
    if (frame_bytes == 0) throw std::runtime_error("call.txt: no frame_bytes");
    in.push_frames(stream.data(), stream.size(), frame_bytes);
    m.set("start", 1);
    m.step();
    m.set("start", 0);
    const uint64_t t0 = m.cycle();
    bool done = false;
    while (!done && m.cycle() - t0 < max_cycles) {
      m.step();
      done = m.get("done") != 0;
    }
    const std::vector<uint8_t> got = out.bytes();
    std::ofstream(dir + "/out.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(got.data()), std::streamsize(got.size()));
    const uint64_t cycles = m.cycle() - t0;
    if (!done) {
      std::printf("asp example: no done within %llu cycles (%zu output bytes)\n",
                  (unsigned long long)max_cycles, got.size());
      return 3;
    }
    std::ifstream exp(dir + "/expected.bin", std::ios::binary);
    if (!exp) {
      std::printf("asp example: done after %llu cycles, %zu output bytes, %llu requests\n",
                  (unsigned long long)cycles, got.size(), (unsigned long long)mem.requests());
      return 0;
    }
    const std::vector<uint8_t> want = slurp(dir + "/expected.bin");
    std::size_t diff = 0;
    while (diff < got.size() && diff < want.size() && got[diff] == want[diff]) ++diff;
    const bool equal = got.size() == want.size() && diff == got.size();
    std::printf("asp example: done after %llu cycles, %zu output bytes, %llu requests, %s\n",
                (unsigned long long)cycles, got.size(), (unsigned long long)mem.requests(),
                equal ? "equal to expected.bin"
                      : ("differs from expected.bin at byte " + std::to_string(diff) + " of " +
                         std::to_string(want.size())).c_str());
    return equal ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "asp example: %s\n", e.what());
    return 2;
  }
}
