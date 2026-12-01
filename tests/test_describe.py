from sentences import CUT, WHOLE

from ne_consistency.describe import (
    Context,
    context,
    count,
    is_known_name,
    name_index,
    shape,
    subphrases,
)
from ne_consistency.span import spans


def test_shape():
    assert shape(spans(WHOLE)[0]) == "LOC [flat LOC] [flat LOC]"
    assert shape(spans(CUT)[0]) == "LOC + LOC"


def test_context():
    assert context(spans(WHOLE)[0]) == Context("obl", "elama", "V", "n")
    assert context(spans(CUT)[0]) == Context("flat+flat", "Salt+Salt", "H+H", "n+in")


def test_subphrases():
    assert subphrases(spans(WHOLE)[0]) == [(3,), (4,)]
    # every word of a cut span is its own root, so no proper subtrees beyond them
    assert subphrases(spans(CUT)[0]) == [(3,), (4,)]


def test_name_index():
    index = name_index([WHOLE, WHOLE, CUT])
    assert index["LOC"][("Salt", "Lake", "City")] == 2
    assert is_known_name(("Salt", "Lake", "City"), index, min_count=2)
    assert not is_known_name(("Salt", "Lake", "City"), index, min_count=3)


def test_count():
    assert count([WHOLE, CUT, CUT], shape) == {
        ("LOC", "LOC [flat LOC] [flat LOC]"): 1,
        ("LOC", "LOC + LOC"): 2,
    }
