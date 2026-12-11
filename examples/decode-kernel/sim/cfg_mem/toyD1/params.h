// The memory tasks' parameters (dk-mem model/config.py names) at toyD1 (toy-D with one engine), for the
// TAPA graph (sim/tapa/).
#ifndef PARAMS_H
#define PARAMS_H
#define N_LAYERS 2
#define D_MODEL 512
#define D_FF 1024
#define N_HEADS 8
#define N_KV 2
#define HEAD_DIM 64
#define VOCAB 512
#define PAGE_T 16
#define BEAT_W 256
#define W_E 16
#define KV_RQ 32
#define KV_WQ 8
#define KV_MAX_BEATS 16
#define RMUX_E 1  // one engine serving both ports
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
#define QKV_ROWS 768
#define GAIN_ROWS 5
#define RAW_PAGE 2080
#endif
