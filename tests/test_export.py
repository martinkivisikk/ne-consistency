from ne_consistency.export import ud_form, ud_ne_spans, ud_ne_tag, ud_pos, ud_sentences

CONLLU = """# sent_id = s1
# text = Ta elab Salt Lake Citys.
1	Ta	tema	PRON	P	Case=Nom|Number=Sing	2	nsubj	_	_
2	elab	elama	VERB	V	_	0	root	_	_
3	Salt	Salt	PROPN	S	Case=Nom|Number=Sing	2	obl	_	NE=B-Loc
4	Lake	Lake	PROPN	S	Case=Nom|Number=Sing	3	flat	_	NE=I-Loc
5	Citys	City	PROPN	S	Case=Ine|Number=Sing	3	flat	_	NE=I-Loc|SpaceAfter=No
6	.	.	PUNCT	Z	_	2	punct	_	_

"""


def test_ud_ne_tag():
    assert ud_ne_tag("B-Per") == ("B", "PER")
    assert ud_ne_tag("BäOrg") == ("B", "ORG")
    assert ud_ne_tag("Org") == ("I", "ORG")
    assert ud_ne_tag(None) is None


def test_ud_ne_spans():
    tags = [None, ("B", "LOC"), ("I", "LOC"), ("I", "PER"), None, ("I", "ORG")]
    assert ud_ne_spans(tags) == [("LOC", [1, 2]), ("PER", [3]), ("ORG", [5])]


def test_ud_form_and_pos():
    assert ud_form({"Case": "Ine", "Number": "Sing"}) == "sg in"
    assert ud_form(None) == ""
    assert ud_pos({"upos": "PROPN", "xpos": "S"}) == "H"
    assert ud_pos({"upos": "PROPN", "xpos": "Y"}) == "Y"
    assert ud_pos({"upos": "NUM", "xpos": None}) == "X"


def test_ud_sentences(tmp_path):
    path = tmp_path / "s.conllu"
    path.write_text(CONLLU, encoding="utf-8")
    (sent,) = ud_sentences(path)
    assert sent["text"] == "Ta elab Salt Lake Citys."
    assert sent["pos"] == ["P", "V", "H", "H", "H", "Z"]
    assert sent["form"][4] == "sg in"
    assert sent["head"] == [2, 0, 2, 3, 3, 2]
    assert sent["ne_tag"] == ["LOC"]
    assert sent["ne_words"] == [[2, 3, 4]]
