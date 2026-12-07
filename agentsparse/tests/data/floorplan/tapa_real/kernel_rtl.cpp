// A small TAPA kernel for the asp floorplan functional check (tests/test_floorplan_tapa.py),
// written for these tests: the custom-RTL design. FpMem serves the unit's read requests from
// src (an HLS m_axi); FpUnit is custom RTL (fp_unit.v: ap_ready combinational on
// ap_start) placed two SLRs from FpMem by the test's floorplan, FpNb one SLR away, FpStore
// writes the result. dst[i] = (src[i] + k) * 3 for i < n. (The async_mmap adapter is in
// kernel_async.cpp: TAPA 0.1.20250815 compiles the custom task's stub with the top's body
// as written, where an async_mmap argument does not compile.)
#include <cstdint>

#include <tapa.h>

void FpMem(tapa::mmap<uint32_t> src, tapa::istream<uint32_t>& req,
           tapa::ostream<uint32_t>& rsp, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
#pragma HLS pipeline II = 1
    rsp.write(src[req.read()]);
  }
}

// The C model of the custom RTL (software simulation only); FpUnit, the task the top
// invokes, is replaced by fp_unit.v.
void FpUnitModel(tapa::ostream<uint32_t>& req, tapa::istream<uint32_t>& rsp,
                 tapa::ostream<uint32_t>& out, uint32_t n, uint32_t k) {
  for (uint32_t i = 0; i < n; ++i) req.write(i);
  for (uint32_t i = 0; i < n; ++i) out.write(rsp.read() + k);
}

[[tapa::target("ignore")]] void FpUnit(tapa::ostream<uint32_t>& req,
                                       tapa::istream<uint32_t>& rsp,
                                       tapa::ostream<uint32_t>& out, uint32_t n,
                                       uint32_t k) {
  tapa::task().invoke(FpUnitModel, req, rsp, out, n, k);
}

void FpNb(tapa::istream<uint32_t>& in, tapa::ostream<uint32_t>& out, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
#pragma HLS pipeline II = 1
    out.write(in.read() * 3);
  }
}

void FpStore(tapa::istream<uint32_t>& in, tapa::mmap<uint32_t> dst, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
#pragma HLS pipeline II = 1
    dst[i] = in.read();
  }
}

void FpTop(tapa::mmap<uint32_t> src, tapa::mmap<uint32_t> dst, uint32_t n, uint32_t k) {
  tapa::stream<uint32_t, 2> req("req");
  tapa::stream<uint32_t, 2> rsp("rsp");
  tapa::stream<uint32_t, 2> u2n("u2n");
  tapa::stream<uint32_t, 2> n2s("n2s");
  tapa::task()
      .invoke(FpMem, src, req, rsp, n)
      .invoke(FpUnit, req, rsp, u2n, n, k)
      .invoke(FpNb, u2n, n2s, n)
      .invoke(FpStore, n2s, dst, n);
}
