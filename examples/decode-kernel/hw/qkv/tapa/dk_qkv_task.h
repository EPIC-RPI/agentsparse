// d_qkv as a TAPA task: a one-line body that calls the portable core (hw/hls/d_qkv.h, the
// same template the Vitis top hw/hls/d_qkv.cpp instantiates on hls::stream) on TAPA's
// istream / ostream and their arrays. Word layouts: kernel contract 3.2; hw/hls/dk_words.h,
// hw/hls/d_qkv.h. Signature: tapa/README.md. The Vitis flow's tuning (hw/hls/directives.tcl)
// does not reach a TAPA compile.
#ifndef DK_QKV_TASK_H
#define DK_QKV_TASK_H
#include <cstdint>

#include <ap_int.h>
#include <hls_stream.h>
#include <tapa.h>

#ifndef HLS_UINT
#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL() _Pragma("HLS unroll")
#define HLS_DATAFLOW() _Pragma("HLS dataflow")
#endif
#include "d_qkv.h"

// d_qkv (unit 9): qkv_r S16, kvtab_rd S40, kv_ack S18 (N_KV) in; kv_tok S17 (N_KV),
// frame S22 (N_ENG), asig S28, pr_q S31 out.
#include <utility>

// The core takes arrays of streams (Vitis HLS keeps every element of an array argument as
// its own port only in that form, the study's design log). A tapa::ostreams is a class in software
// simulation and in tapacc's analysis, and a C array of streams once Vitis HLS compiles the
// task; TAPA preprocesses the file once, before both, so no #if can tell them apart.
// qkv_call is overloaded instead (the form dk-seq found, a framework limitation noted by the study): arrays go
// to the core as they are, a class as an array of its element handles. Vitis refuses an
// array of references (HLS 207-2709), which the handle form alone was.
template <typename S, std::size_t... I>
static auto qkv_handles(S &s, std::index_sequence<I...>) {
  using H = decltype(s[0]);
  struct A {
    H h[sizeof...(I)];
  };
  return A{{s[I]...}};
}
template <typename C, typename D, typename Q, typename K, typename T, typename A, typename F,
          typename S, typename P, int NK, int NE>
static void qkv_call(C &cmd, D &done, Q &qkv_r, K &kt, T (&tok)[NK], A (&ack)[NK],
                     F (&frm)[NE], S &asig, P &pr_q) {
  dkq::qkv_task(cmd, done, qkv_r, kt, tok, ack, frm, asig, pr_q);
}
template <typename C, typename D, typename Q, typename K, typename T, typename A, typename F,
          typename S, typename P>
static void qkv_call(C &cmd, D &done, Q &qkv_r, K &kt, T &kv_tok, A &kv_ack, F &frame,
                     S &asig, P &pr_q) {
  auto tok = qkv_handles(kv_tok, std::make_index_sequence<N_KV>{});
  auto ack = qkv_handles(kv_ack, std::make_index_sequence<N_KV>{});
  auto frm = qkv_handles(frame, std::make_index_sequence<N_ENG>{});
  dkq::qkv_task(cmd, done, qkv_r, kt, tok.h, ack.h, frm.h, asig, pr_q);
}

void d_qkv(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
           tapa::istream<vec_t> &qkv_r, tapa::istream<dkq::kw_t> &kvtab_rd,
           tapa::ostreams<dkq::kw_t, N_KV> &kv_tok, tapa::istreams<dkq::w32_t, N_KV> &kv_ack,
           tapa::ostreams<dkq::kw_t, N_ENG> &frame, tapa::ostream<dkq::w32_t> &asig,
           tapa::ostream<dkq::kw_t> &pr_q) {
  qkv_call(cmd, done, qkv_r, kvtab_rd, kv_tok, kv_ack, frame, asig, pr_q);
}
#endif
