from sentences import CUT, INITIAL, NO_NE, WHOLE

from ne_consistency.describe import (
    Context,
    capital_lemmas,
    capital_pairs,
    context,
    count,
    is_known_name,
    name_index,
    pair_table,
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


def test_capital_pairs():
    salt_lake, lake_city = capital_pairs(WHOLE)
    assert (salt_lake.a, salt_lake.b, salt_lake.i) == ("salt", "lake", 2)
    assert (salt_lake.deprel, salt_lake.direction) == ("flat", "ba")
    assert (salt_lake.ne, salt_lake.tag) == ("same", "LOC")
    # Lake and Citys both attach to Salt, so there is no arc between them
    assert (lake_city.deprel, lake_city.direction) == ("", "")
    assert lake_city.a_inflected is False
    assert capital_pairs(CUT)[0].ne == "one"
    # the left word of a pair never starts the sentence, even after punctuation
    assert capital_pairs(INITIAL) == []
    assert capital_lemmas(INITIAL) == ["york"]


def test_capital_pairs_inflected_and_reversed():
    # "Ta elab Saltis Lake ." with Saltis flat to Lake: an inflected left word, arc A -> B
    sent = {
        **WHOLE,
        "words": ["Ta", "elab", "Saltis", "Lake", "."],
        "form": ["sg n", "b", "sg in", "sg n", ""],
        "head": [2, 0, 4, 2, 2],
        "deprel": ["nsubj", "root", "flat", "obl", "punct"],
        "ne_words": [[3]],
    }
    (p,) = capital_pairs(sent)
    assert (p.deprel, p.direction, p.ne, p.a_inflected) == ("flat", "ab", "one", True)


def test_pair_table():
    table = pair_table([[WHOLE], [CUT, INITIAL]], min_n=1).set_index(["a", "b"])
    salt_lake = table.loc[("salt", "lake")]
    assert salt_lake["n"] == 2 and salt_lake["files"] == 2
    assert salt_lake["flat"] == salt_lake["flat_ba"] == 2
    assert salt_lake["same_span"] == salt_lake["flat_same"] == 1
    assert salt_lake["one_in_ne"] == 1
    assert salt_lake["cap_a"] == 2 and salt_lake["cap_b"] == 2
    assert salt_lake["example"] == 1
    lake_city = table.loc[("lake", "city")]
    assert lake_city["no_arc"] == 2 and lake_city["same_loc"] == 2
    assert lake_city["flat_same"] == 0
    assert salt_lake["flat_same_loc"] == 1 and salt_lake["flat_one"] == 1
    assert ("new", "york") not in table.index
    assert pair_table([[WHOLE]], min_n=2).empty


def test_pair_table_sentences_without_ne():
    # CUT leaves Salt out of the NE, so its Salt Lake has no NE but its sentence has one
    table = pair_table([[WHOLE, CUT, NO_NE]], min_n=1).set_index(["a", "b"])
    salt_lake = table.loc[("salt", "lake")]
    assert salt_lake["n"] == 3 and salt_lake["files"] == 1
    assert salt_lake["no_ne"] == 1 and salt_lake["one_in_ne"] == 1
    assert salt_lake["no_ne_sent"] == salt_lake["flat_no_ne_sent"] == 1
    lake_city = table.loc[("lake", "city")]
    assert lake_city["no_ne"] == lake_city["no_ne_sent"] == 1
    assert lake_city["flat_no_ne_sent"] == 0
    # n - no_ne_sent gives the counts over sentences with an NE
    with_ne = pair_table([[WHOLE, CUT]], min_n=1).set_index(["a", "b"])
    assert (table["n"] - table["no_ne_sent"]).equals(with_ne["n"])
    assert with_ne["no_ne_sent"].sum() == 0
