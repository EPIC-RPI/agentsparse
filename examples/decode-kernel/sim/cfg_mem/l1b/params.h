// The memory tasks' parameters (dk-mem model/config.py names) at l1b, for the
// TAPA graph (sim/tapa/).
#ifndef PARAMS_H
#define PARAMS_H
#define N_LAYERS 16
#define D_MODEL 2048
#define D_FF 8192
#define N_HEADS 32
#define N_KV 8
#define HEAD_DIM 64
#define VOCAB 128256
#define PAGE_T 16
#define BEAT_W 256
#define W_E 16
#define KV_RQ 32
#define KV_WQ 8
#define KV_MAX_BEATS 16
#define RMUX_E 2  // l1b: E = 2 engines, four K/V ports each
#define KV_BOUND 0
#define UNIT_KV_APP 10
#define UNIT_KV_MEM 11
#define UNIT_RMUX 13
#define UNIT_PROBE 17
#define UNIT_G_RD 18
#define UNIT_R_RD 19
#define UNIT_E_RD 21
#define UNIT_T_RD 22
#define TB_DEFECT 0
#define G_Q 4
#define QKV_ROWS 3072
#define GAIN_ROWS 33
#define RAW_PAGE 2080
#endif
