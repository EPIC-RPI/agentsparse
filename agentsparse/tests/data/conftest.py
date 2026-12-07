"""Files under tests/data are inputs for tests (cocotb testbenches run by cocotb's own
make flow, golden models put on ``sys.path``), never pytest modules: the testbenches import
cocotb, which a hosted runner does not have, and a fresh clone's ci run then failed
collection (2026-11-26). The same rule as tests/fixtures/conftest.py."""

collect_ignore_glob = ["*"]
