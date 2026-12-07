"""Agent-invokable hardware tool wrappers.

Each wrapper exposes ``check()`` (tool availability/version on this host) and a
run entry point returning structured, JSON-serializable results. Site-specific
backends (FireSim, FPGA deployment) read their machine paths from a site config
file outside this repository.
"""
