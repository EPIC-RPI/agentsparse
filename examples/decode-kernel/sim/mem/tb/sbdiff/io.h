// Differential test of the small-buffer split, adopted from the review (2026-11-28); run.sh builds and runs it.
#pragma once
#include "hls_compat.h"
#include <vector>
#include <cstdint>
typedef ap_uint<257> W257;
struct Out {
  std::vector<W257> rsp[3];
  std::vector<uint64_t> ra, wa;
  std::vector<ap_uint<256>> wd;
  size_t left_req[3];
  size_t rd_used, wb_used;
  std::vector<W257> xreq;  // new only (as 257 bits)
};
void run_old(int M, const std::vector<W257> req[3], const std::vector<ap_uint<256>> &rd, size_t nwb, Out &o);
void run_new(int M, const std::vector<W257> req[3], const std::vector<ap_uint<256>> &rd, size_t nwb, Out &o);
