// hls::burst_maxi: the same program against Vitis' C model (-DUSE_VITIS, Vitis' include
// directory) and against hls_compat.h's g++ model; both must print the same memory.
// MISUSE=k: one wrong use, which the model must refuse (exit 3, a message).
#ifdef USE_VITIS
#include <ap_int.h>
#include <hls_burst_maxi.h>
#else
#include "hls_compat.h"
#endif
#include <cstdio>

typedef ap_uint<256> beat_t;

static void put(hls::burst_maxi<beat_t> m, size_t at, const beat_t &v, ap_int<32> mask) {
  m.write_request(at, 1);  // a port passed by value: the same port
  m.write(v, mask);
  m.write_response();
}

static void dump(const char *name, const beat_t *mem, int n) {
  for (int i = 0; i < n; i++) printf("%s %d %s\n", name, i, mem[i].to_string(16).c_str());
}

int main() {
  beat_t mem[8];
  for (int i = 0; i < 8; i++) {
    mem[i] = 0;
    for (int b = 0; b < 32; b++) mem[i].range(8 * b + 7, 8 * b) = (unsigned)(0x10 * i + b);
  }
  hls::burst_maxi<beat_t> m(mem);
  // a read burst, then sums of its beats
  m.read_request(0, 3);
  beat_t acc = 0;
  for (int i = 0; i < 3; i++) acc ^= m.read();
  printf("acc %s\n", acc.to_string(16).c_str());
  // a write burst of three beats, masks: all, none, the low 8 and byte 31
  m.write_request(4, 3);
  m.write(~beat_t(0));
  m.write(~beat_t(0), 0);
  ap_int<32> mk = 0xFF;
  mk[31] = 1;
  m.write(acc, mk);
  m.write_response();
  put(m, 1, ~beat_t(0), 0x0000F00F);
  // two requests in flight, answered after both
  m.write_request(7, 1);
  m.write_request(0, 1);
  m.write(beat_t(5));
  m.write(beat_t(6), 0x3);
  m.write_response();
  m.write_response();
  dump("mem", mem, 8);
  // a plain integer element
  unsigned words[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
  hls::burst_maxi<unsigned> w(words);
  w.write_request(1, 2);
  w.write(0xAABBCCDDu, 0x5);
  w.write(0xAABBCCDDu);
  w.write_response();
  for (int i = 0; i < 4; i++) printf("word %d %08x\n", i, words[i]);
#ifdef MISUSE
  hls::burst_maxi<beat_t> bad(mem);
  if (MISUSE == 1) {  // a write past the request's length
    bad.write_request(0, 1);
    bad.write(beat_t(1));
    bad.write(beat_t(2));
  } else if (MISUSE == 2) {  // a response before the request is written
    bad.write_request(0, 2);
    bad.write(beat_t(1));
    bad.write_response();
  } else if (MISUSE == 3) {  // a read with no request
    bad.read();
  } else if (MISUSE == 4) {  // a read request over a write not yet answered
    bad.write_request(2, 2);
    bad.write(beat_t(1));
    bad.write(beat_t(1));
    bad.read_request(3, 1);
  }
  printf("MISUSE not refused\n");
#endif
  printf("PASS\n");
  return 0;
}
