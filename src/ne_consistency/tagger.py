"""The EstNLTK tagger that writes the ne_conflicts layer."""

from estnltk import Layer, Text
from estnltk.taggers import Tagger

from ne_consistency.rules import apply_rules


def sentence_from_text(
    text: Text,
    ne_layer: str = "v171_named_entities",
    syntax_layer: str = "v172_stanza_syntax",
    morph_layer: str = "morph_analysis",
) -> list[dict]:
    """Return one sentence dict per sentence of an EstNLTK Text."""
    # The dicts have the same fields as the Parquet records, so the rules run
    # unchanged, plus word_ids: the index of each word in text["words"], which
    # the tagger needs to place its findings. Koondkorpus stores one sentence
    # per Text with no sentences layer, so then the whole Text is one sentence.
    words = text["words"]
    word_id = {w.start: i for i, w in enumerate(words)}
    if "sentences" in text.layers:
        groups = [[word_id[w.start] for w in s] for s in text["sentences"]]
    else:
        groups = [list(range(len(words)))]

    morph = [m.annotations[0] for m in text[morph_layer]]
    syntax = [s.annotations[0] for s in text[syntax_layer]]
    nes = [([word_id[w.start] for w in ne.spans], ne.annotations[0]["nertag"])
           for ne in text[ne_layer]]  # fmt: skip

    sentences = []
    for ids in groups:
        local = {g: i for i, g in enumerate(ids)}  # text index -> sentence index
        in_sentence = [(idx, tag) for idx, tag in nes if idx[0] in local]
        sentences.append(
            {
                "words": [words[i].text for i in ids],
                "pos": [morph[i]["partofspeech"] for i in ids],
                "form": [morph[i]["form"] or "" for i in ids],
                "lemma": [morph[i]["lemma"] for i in ids],
                "head": [syntax[i]["head"] for i in ids],
                "deprel": [syntax[i]["deprel"] for i in ids],
                "ne_tag": [tag for _, tag in in_sentence],
                "ne_words": [[local[g] for g in idx] for idx, _ in in_sentence],
                "word_ids": ids,
            }
        )
    return sentences


class NEConflictTagger(Tagger):
    """Run every rule and mark each finding on the ne_conflicts layer."""

    conf_param = ("ne_layer", "syntax_layer", "morph_layer")

    def __init__(
        self,
        output_layer: str = "ne_conflicts",
        ne_layer: str = "v171_named_entities",
        syntax_layer: str = "v172_stanza_syntax",
        morph_layer: str = "morph_analysis",
    ):
        self.output_layer = output_layer
        self.ne_layer = ne_layer
        self.syntax_layer = syntax_layer
        self.morph_layer = morph_layer
        self.output_attributes = ("rule", "action")
        self.input_layers = (ne_layer, syntax_layer, morph_layer)

    def _make_layer(self, text, layers, status):
        layer = Layer(
            self.output_layer,
            attributes=self.output_attributes,
            text_object=text,
            enveloping="words",
            ambiguous=True,
        )
        words = text["words"]
        for sent in sentence_from_text(
            text, self.ne_layer, self.syntax_layer, self.morph_layer
        ):
            for f in apply_rules(sent):
                envelope = [words[sent["word_ids"][i]] for i in f.span.words]
                layer.add_annotation(envelope, rule=f.rule, action=f.action)
        return layer
