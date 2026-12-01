from sentences import CUT, WHOLE

from ne_consistency.span import (
    case,
    incoming_arcs,
    internal_arcs,
    outgoing_arcs,
    parent,
    roots,
    spans,
    text,
)


def test_spans():
    (span,) = spans(WHOLE)
    assert span.tag == "LOC"
    assert span.words == (2, 3, 4)
    assert text(span) == "Salt Lake Citys"


def test_parent_is_zero_based_and_none_for_root():
    assert parent(WHOLE, 3) == 2  # Lake -> Salt
    assert parent(WHOLE, 1) is None  # elab is the root


def test_case():
    assert case(WHOLE, 4) == "in"
    assert case(WHOLE, 1) is None


def test_roots():
    assert roots(spans(WHOLE)[0]) == [2]
    assert roots(spans(CUT)[0]) == [3, 4]


def test_arcs_whole():
    span = spans(WHOLE)[0]
    assert internal_arcs(span) == [(3, 2, "flat"), (4, 2, "flat")]
    assert outgoing_arcs(span) == [(2, 1, "obl")]
    assert incoming_arcs(span) == []


def test_arcs_cut():
    span = spans(CUT)[0]
    assert internal_arcs(span) == []
    assert outgoing_arcs(span) == [(3, 2, "flat"), (4, 2, "flat")]
    assert incoming_arcs(span) == []
