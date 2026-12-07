"""Running any xclbin on the card, ours or someone else's, from a job file
(``docs/foreign-xclbin.md``).

- :mod:`.job`: the job file (TOML or JSON): which xclbin and kernel, named buffers filled
  from files and read back to files, scalar arguments, checks of the outputs, where the
  record goes; turned into a plan against what the xclbin declares
  (:func:`agentsparse.hwtools.xclbin.info`).
- :mod:`.runner`: the card lock, the interface-UUID check, the small C++ helper on the XRT
  native API (``xrun.cpp``, built once into the user's cache), the timings of each phase,
  the checks, and one record at tier ``fpga`` (:mod:`.record`).
- ``asp xclbin info|check|run`` (:mod:`.cli`).
"""
