// plain_example.cpp: the example harness `asp export cmodel` builds for a unit without the
// operator slot's ports (a library cell, a study module; agentsparse, docs/export.md).
// Apache-2.0, as the agentsparse package.
//
// usage: V<top> [CYCLES]   resets the unit, steps CYCLES (default 16) cycles with every
// input at 0, and prints every port's value (hex, most significant byte first).
#include <cstdio>
#include <cstdlib>
#include <string>

#include "asp_model.h"
#include "asp_ports.h"

using M = asp::Model<asp_gen::Unit>;

int main(int argc, char** argv) {
  const int cycles = argc > 1 ? std::atoi(argv[1]) : 16;
  M m(argc, argv);
  m.reset(16);
  m.step(cycles);
  std::printf("asp example: %llu cycles\n", (unsigned long long)m.cycle());
  for (const auto& p : m.ports()) {
    const auto b = m.get_bytes(p.name);
    std::string hex;
    char buf[3];
    for (std::size_t i = b.size(); i-- > 0;) {
      std::snprintf(buf, sizeof buf, "%02x", b[i]);
      hex += buf;
    }
    std::printf("  %-6s %-24s %4d bits  0x%s\n", p.dir == asp::In ? "in" : "out",
                p.name.c_str(), p.width, hex.c_str());
  }
  return 0;
}
