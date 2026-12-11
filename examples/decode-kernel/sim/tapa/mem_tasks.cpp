// dk-mem's memory tasks (vendored under hw/elem, hw/mem, hw/qkv/dk-mem at the pin, unchanged) in
// their own translation unit: their mem_words.h and dk-elem's dk_words.h define the same
// helpers (cmd_fields, done_word) differently. Renamed by macro to dkm_<task> so that they
// do not clash with the stand-ins of the same name in the other unit (tasks.h declares
// them with the same stream widths).
#define w_rd dkm_w_rd
#define g_rd dkm_g_rd
#define r_rd dkm_r_rd
#define e_rd dkm_e_rd
#define t_rd dkm_t_rd
#define kv_app dkm_kv_app
#define kv_mem dkm_kv_mem
#define attn_rmux dkm_attn_rmux
#define p_wr dkm_p_wr
#include "dk_mem_tasks.h"
