# The lint fixtures are study trees, not part of this package's test suite: their
# model/test_*.py and tb/*/test_*.py belong to the fixture studies (tests/test_lint.py
# runs the good study's model tests on purpose; the cocotb testbenches need a simulator).
collect_ignore_glob = ["*"]
