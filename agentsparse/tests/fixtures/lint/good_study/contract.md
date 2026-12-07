# Interface contract

- Input stream `in_valid` / `in_ready` / `in_data`: one signed DATA_W-bit element per
  transfer.
- Output stream `out_valid` / `out_ready` / `out_data`, plus `out_keep`: the element, or
  zero when its magnitude is below `threshold`; `out_keep` is high for survivors.
- `threshold`: non-negative magnitude, DATA_W-1 bits, static during a run.
- `clear`: synchronous; restarts `kept_count` at zero.
- `kept_count`: COUNT_W bits, survivors since reset or the last `clear`, wrapping.

Assumptions made: the threshold is unsigned (DATA_W-1 bits), so the most negative element
always survives; the count wraps rather than saturates.
