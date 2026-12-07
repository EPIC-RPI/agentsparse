# Tuning directives for the hls worked example, applied by the package's Vitis flow, so
# the portable core stays free of vendor pragmas (rule H3). This is the knob surface of
# the hls flavor.
# One element per cycle: the whole top is one pipeline at II=1.
set_directive_pipeline -II 1 sparsify_hls
# Reset every register, not only the control state (the flow's default): kept_count is
# the counter plus the keep flag still in the pipeline register, so with that register
# unreset the count shows a random 0 or 1 after reset until the first element arrives.
set hls_reset all
