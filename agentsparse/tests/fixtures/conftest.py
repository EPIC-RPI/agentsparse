"""Files under tests/fixtures are inputs for tests (cocotb testbenches, sample studies),
never pytest modules: some import cocotb, which the software-only env does not have."""

collect_ignore_glob = ["*"]
