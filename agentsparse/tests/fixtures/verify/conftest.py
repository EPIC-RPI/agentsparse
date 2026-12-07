# The verify fixtures are study trees, not part of this package's test suite: their
# model/test_*.py and tb/*/test_*.py belong to the fixture studies and are run by the
# flow (tests/test_verify_*.py copy a fixture and run asp gls / mutate / equiv on it).
collect_ignore_glob = ["*"]
