"""The committed hw/seq/gen/seq_table.h is model/gen_seq_table.py's output of the current
command table (a stale header fails here before any HLS run)."""

import gen_seq_table


def test_header_up_to_date():
    assert gen_seq_table.OUT.read_text() == gen_seq_table.render()
