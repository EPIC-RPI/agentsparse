# Walkthrough

## code_select

What it does: registers `a`, `b` or `c` according to `sel`, and 0 for the unused code 3.
Why it is shaped this way: it is a fixture for `asp gls`; its default arm assigns `'x`,
which two-state RTL simulation turns into 0 and synthesis treats as a don't-care.
Timing: one cycle from `sel` to `y_q`.
