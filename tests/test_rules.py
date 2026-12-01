from sentences import CUT, WHOLE

from ne_consistency.rules import apply_rules, flat_out_left, multi_root
from ne_consistency.span import spans


def test_whole_name_has_no_findings():
    assert apply_rules(WHOLE) == []


def test_cut_name():
    span = spans(CUT)[0]
    assert multi_root(span).rule == "multi_root"
    assert flat_out_left(span).rule == "flat_out_left"
    assert [f.rule for f in apply_rules(CUT)] == ["multi_root", "flat_out_left"]
