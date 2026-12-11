// dk-elem's element tasks (vendored under hw/elem, hw/mem, hw/qkv/dk-elem at the pin, unchanged) as
// its own TAPA tasks, in their own translation unit: tapa/dk_elem_tasks.h compiles its cores
// on Vitis' hls::stream (d_had's dataflow region keeps its own channels) and TAPA's streams,
// where the other unit's hls::stream is this study's proxy (sim/tapa/hls_compat.h).
#include "dk_elem_tasks.h"
