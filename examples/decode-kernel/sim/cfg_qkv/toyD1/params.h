// dk-qkv's parameters (its hw/seq/gen/params.h at the pin) with N_ENG = 1: toy-D with
// one attention engine (sim/tapa/, toy-D1); put before the vendored gen/ on the include path.
#ifndef PARAMS_H
#define PARAMS_H
#define W_E 16
#define QKV_LANES 2
#define HEAD_DIM 64
#define G_Q 4
#define N_KV 2
#define N_ENG 1
#define PAGE_T 16
#define L_MAX 2
#define FMUL_OWN 1
#define FADD_OWN 1
#define DEFECT 0
#define TB_BENCH 0
#define QKV_ROWS 768
#define KVT_WORDS 40
#define CODE_WORDS 2
#define Q_BEATS 8
#define RAW_PAGE 2080
#define KAPPA_C_BITS 1043900987
#endif
