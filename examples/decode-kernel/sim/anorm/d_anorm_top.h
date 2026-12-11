// d_anorm alone as a Vitis HLS top, for its task bench (tb_anorm.cpp) and its
// co-simulation: the core of hw/glue/d_small.h (anorm_task) on hls::stream. AN_KV and
// AN_E (1 or 2) are the configuration's N_KV and E (compile flags). The engines' streams are
// separate arguments here: with an array argument handed to the core's template by
// reference, Vitis HLS 2023.2's co-simulation wrapper does not compile (it declares the
// array's first element only). Inside the kernel the task's array is TAPA's, and its
// generated module has every element's port.
#ifndef D_ANORM_TOP_H
#define D_ANORM_TOP_H
#include "dk_words.h"
#include "dk_fp.h"
#include "d_small.h"

void d_anorm(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<aout_t> &aout0,
             hls::stream<aout_t> &aout1, hls::stream<fb_t> &asig, hls::stream<vec_t> &aq);
#endif
