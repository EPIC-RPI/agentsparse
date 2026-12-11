# The area rows of the N2 link

`link/areas_json.py WORK link/link_1b_n2/areas OUT --table` writes, from these files
alone, the `areas.json` the N2 link's floorplan was solved with (byte-identical, checked
2026-12-02 against the link directory's `areas.json`: 102 instances, 373,972 LUT).

- One directory per HLS task module with a `util.rpt` that holds only the five rows
  `areas_json.py` reads (CLB LUTs, CLB Registers, Block RAM Tile, URAM, DSPs), copied verbatim
  from the out-of-context synthesis report the link took, with a comment naming that run and
  its date. The reports came from four out-of-context runs of 2026-11-28 and 2026-11-29: a
  module's area is from the newest run that synthesized it, so some rows predate the
  module's last change (the link used them as they were).
- `attn_task/util.rpt` is HAND-ENTERED (a table row plus a measured delta; its comment says
  which and how).
- The linear engine's four RTL tasks (`lin4_*`) have no directory: their rows are the table
  in `link/areas_l1b.py` (`table("q")`), taken by `--table`.

A fresh out-of-context run (`link/ooc_tasks.tcl`, `ooc_rtl.tcl`, Vivado) gives new rows,
close to these but not equal; `link/RELINK.md` says when to use which.
