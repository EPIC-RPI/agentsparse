from agentsparse.hwtools import xrt


def test_result_line_is_the_last_one():
    out = "noise\nRESULT {\"a\": 1}\nRESULT {\"a\": 2}\ntrailing\n"
    assert xrt.parse_result_line(out) == ({"a": 2}, None)
    assert xrt._parse_result_line is xrt.parse_result_line


def test_result_line_problems_are_named():
    assert xrt.parse_result_line("nothing")[1] == "no RESULT line in host output"
    assert "malformed" in xrt.parse_result_line("RESULT {")[1]
    assert "not a JSON object" in xrt.parse_result_line("RESULT [1]")[1]
