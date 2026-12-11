// GENERATED for the software kernel at l1b (the 1B model: contract 4): the element tasks' parameters (dk-elem
// model/config.py names) and dk_seq's (model/config.py).
#ifndef PARAMS_H
#define PARAMS_H
#define W_E 16
#define D_MAX 2048
#define N_MAX 8192
#define HEAD_DIM 64
#define G_Q 4
#define RMS_EPS_BITS 925353388
#define FMUL_OWN 1
#define FADD_OWN 1
#define TB_BENCH 0
#define DEFECT 0
#define HAD_NMAX 8192  // d_had's build size (dk-elem 27dc7b2: one build, n up to 8192 at run time)
#define HAD_K 1
#define HAD_NORM 1
#define HAD_ORDER 0
#define SWIGLU_SHARE 8  // d_swiglu: words' worth of lanes sharing an evaluator (dk-elem b380ac6)
#define ROPE_SHARE 8  // d_rope: lanes sharing a rotator (dk-elem b380ac6)
#define STATE_SHARE 8  // d_state ADD: lanes sharing an adder (dk-elem b380ac6)
#define NORM_SHARE 8  // d_norm pass 1: two lanes a cycle (dk-elem b380ac6)
#define HAD_SHARE 2  // d_had: lanes sharing an adder (dk-elem 46c8eeb, unchanged at b380ac6)
#define HAD_LOG_C 3
#define HAD_LOG_N 13
#define HQ_W 24  // d_hadq (dk-elem d778ce8; kernel HQ_W): input bits
#define HQ_MODE 0  // static per-layer scale F from the command
#define HQ_SHARE 2  // words' worth of lanes sharing the transform's adders
#define HQ_SHIFT 0  // full growth
#define HQ_MQ 8  // fraction bits of the quantiser's reciprocal
#define HQ_LOG_C 3  // log2(W_E / HQ_SHARE)
#define KCFG 2
#define TB_STEPS 2
#define TB_PLANTS 0
#define POLICY 1  // the kernel's rule: VOID from the phase after the first refusal (3.9)
#endif
