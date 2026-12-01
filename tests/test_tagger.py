from estnltk import Layer, Text
from sentences import CUT

from ne_consistency.tagger import NEConflictTagger, sentence_from_text


def cut_text() -> Text:
    """CUT as an EstNLTK Text: real words and morphology, hand-made syntax and NEs."""
    text = Text(" ".join(CUT["words"])).tag_layer("morph_analysis")
    words = text["words"]
    syntax = Layer(
        "v172_stanza_syntax",
        attributes=("head", "deprel"),
        text_object=text,
        parent="words",
    )
    for w, head, deprel in zip(words, CUT["head"], CUT["deprel"]):
        syntax.add_annotation(w.base_span, head=head, deprel=deprel)
    text.add_layer(syntax)
    nes = Layer(
        "v171_named_entities",
        attributes=("nertag",),
        text_object=text,
        enveloping="words",
    )
    nes.add_annotation([words[i] for i in CUT["ne_words"][0]], nertag="LOC")
    text.add_layer(nes)
    return text


def test_sentence_from_text():
    (sent,) = sentence_from_text(cut_text())
    assert sent["words"] == CUT["words"]
    assert sent["head"] == CUT["head"]
    assert sent["ne_words"] == CUT["ne_words"]


def test_tagger():
    text = cut_text()
    NEConflictTagger().tag(text)
    (span,) = text["ne_conflicts"]
    assert span.text == ["Lake", "Citys"]
    assert [a["rule"] for a in span.annotations] == ["multi_root", "flat_out_left"]
