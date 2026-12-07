"""Checks that make junk hard: ``asp gls``, ``asp mutate``, ``asp equiv`` and seeded cases.

- :mod:`.gls` simulates the synthesized netlist on the regression's own vectors;
- :mod:`.mutate` plants single-point faults in the RTL and checks the testbenches notice;
- :mod:`.equiv` compares a small combinational module with its golden function on every
  input;
- :mod:`.cases` gives testbenches seeded contiguous, strided and scattered index sets and
  values that set the top bit of every register.

What each check proves and does not prove: ``docs/verification.md``.
"""
