"""A kernel made of several studies' units (``asp kernel``; contract ``study.md``,
"``[kernel]``", added 2026-11-27).

A kernel study (an emulator and a contract) owns the streams between its units and their
word layouts as checked data (:mod:`.streams`, the layout file ``[kernel] streams``), and
lists its units with the studies that build them (:mod:`.units`, ``[[kernel.unit]]``).
A unit study pins the layout file through ``[[depends]]`` and holds the headers
:mod:`.emit` generates from it (SystemVerilog, C++, Python), each stamped with the kernel
study's commit and the layout file's digest. Reading and reporting only: nothing here
schedules or builds another study.
"""
