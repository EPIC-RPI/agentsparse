// A small TAPA kernel for the asp floorplan functional check (tests/test_floorplan_tapa.py),
// written for these tests: the async_mmap design. FpMem serves the unit's read requests
// through TAPA's async_mmap adapter; FpUnit (HLS here) is placed two SLRs from it by the
// test's floorplan, FpNb one SLR away, FpStore writes the result.
// dst[i] = (src[i] + k) * 3 for i < n.
#include <cstdint>

#include <tapa.h>

void FpMem(tapa::async_mmap<uint32_t>& src, tapa::istream<uint32_t>& req,
           tapa::ostream<uint32_t>& rsp, uint32_t n) {
  for (uint32_t i_req = 0, i_rsp = 0; i_rsp < n;) {
#pragma HLS pipeline II = 1
    if (i_req < n && !req.empty() && !src.read_addr.full()) {
      uint32_t a = req.read();
      src.read_addr.write(a);
      ++i_req;
    }
    if (!rsp.full() && !src.read_data.empty()) {
      uint32_t d;
      src.read_data.try_read(d);
      rsp.write(d);
      ++i_rsp;
    }
  }
}

void FpUnit(tapa::ostream<uint32_t>& req, tapa::istream<uint32_t>& rsp,
            tapa::ostream<uint32_t>& out, uint32_t n, uint32_t k) {
  for (uint32_t i_req = 0, i_rsp = 0; i_rsp < n;) {
#pragma HLS pipeline II = 1
    if (i_req < n && !req.full()) {
      req.write(i_req);
      ++i_req;
    }
    uint32_t d;
    if (!out.full() && rsp.try_read(d)) {
      out.write(d + k);
      ++i_rsp;
    }
  }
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
