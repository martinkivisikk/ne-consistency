"""Descriptions of NE spans, without judging whether they are right or wrong."""

from collections import Counter
from collections.abc import Callable, Iterable
from typing import NamedTuple

import pandas as pd

from ne_consistency.span import (
    Span,
    case,
    internal_arcs,
    outgoing_arcs,
    parent,
    roots,
    spans,
)


def shape(span: Span) -> str:
    """Return a short string for the dependency tree formed by the span's words."""
    # Each word is written as the NE type. Each dependent is a bracket that
    # starts with its deprel and stands on the side of its head where it is in
    # the sentence. A span with several roots joins their trees with " + ".
    #   Mart Laar                   PER [flat PER]
    #   Eesti Posti Tartu osakond   [nmod [nmod ORG] ORG] [nmod ORG] ORG
    #   Lihula vallas (two roots)   LOC + LOC
    children = {i: [] for i in span.words}
    for dep, head, _ in internal_arcs(span):
        children[head].append(dep)

    def render(i: int) -> str:
        deprel = span.sent["deprel"]
        left = [f"[{deprel[c]} {render(c)}]" for c in children[i] if c < i]
        right = [f"[{deprel[c]} {render(c)}]" for c in children[i] if c > i]
        return " ".join([*left, span.tag, *right])

    return " + ".join(render(r) for r in roots(span))


class Context(NamedTuple):
    deprel: str  # arc from the span root to its head
    head_lemma: str  # "ROOT" when the span root is the sentence root
    head_pos: str
    case: str  # case of the span root, "-" if none


def context(span: Span) -> Context:
    """Return how the span attaches to the rest of the sentence."""
    # for a span with several roots, each field joins the roots' values with "+"
    sent = span.sent
    parts = []
    for dep, head, deprel in outgoing_arcs(span):
        parts.append(
            (
                deprel,
                sent["lemma"][head] if head is not None else "ROOT",
                sent["pos"][head] if head is not None else "-",
                case(sent, dep) or "-",
            )
        )
    return Context(*("+".join(values) for values in zip(*parts)))


def subphrases(span: Span) -> list[tuple[int, ...]]:
    """Return the subtrees inside the span that are smaller than the span, smallest first."""
    # a subtree is one span word together with all span words below it
    children = {i: [] for i in span.words}
    for dep, head, _ in internal_arcs(span):
        children[head].append(dep)

    def subtree(i: int) -> set[int]:
        words = {i}
        for c in children[i]:
            words |= subtree(c)
        return words

    found = {tuple(sorted(subtree(i))) for i in span.words}
    found.discard(span.words)
    return sorted(found, key=lambda s: (len(s), s))


def name_index(sentences: Iterable[dict]) -> dict[str, Counter]:
    """Return, per NE type, how often each lemma sequence is an NE."""
    index = {}
    for sent in sentences:
        for s in spans(sent):
            lemmas = tuple(sent["lemma"][i] for i in s.words)
            index.setdefault(s.tag, Counter())[lemmas] += 1
    return index


def is_known_name(
    lemmas: tuple[str, ...], index: dict[str, Counter], min_count: int = 3
) -> bool:
    """Return whether the lemma sequence is an NE of any type at least min_count times."""
    return sum(counts[lemmas] for counts in index.values()) >= min_count


def count(sentences: Iterable[dict], feature: Callable[[Span], object]) -> Counter:
    """Count (NE type, feature(span)) over all spans of all sentences."""
    return Counter((s.tag, feature(s)) for sent in sentences for s in spans(sent))


class Pair(NamedTuple):
    a: str  # lowercased lemma of the left word
    b: str  # lowercased lemma of the right word
    i: int  # index of the left word
    all_caps: bool  # either word is written in capitals only (NATO, USA)
    deprel: str  # deprel of the arc between the two words, "" if there is none
    direction: str  # "ba" if B attaches to A (the UD direction for flat), "ab" if A attaches to B, "" if no arc
    ne: str  # "same" (one span), "diff" (two spans), "one" (only one word in an NE), "none"
    tag: str  # NE type of the shared span, "" unless ne is "same"
    a_inflected: bool  # A has a case other than nominative or genitive
    sent_ne: bool  # the sentence has at least one NE span, anywhere


def _sentence_start(sent: dict) -> int:
    """Return the index of the first word that is not punctuation."""
    return next(
        (i for i, pos in enumerate(sent["pos"]) if pos != "Z"), len(sent["pos"])
    )


def capital_lemmas(sent: dict) -> list[str]:
    """Return the lowercased lemmas of the capitalised words that do not start the sentence."""
    # the same words that can be either word of a capital_pairs pair, so that
    # counts of these lemmas are a fair denominator for the pair counts
    start = _sentence_start(sent)
    return [
        sent["lemma"][i].lower()
        for i in range(start + 1, len(sent["words"]))
        if sent["words"][i][:1].isupper()
    ]


def capital_pairs(sent: dict) -> list[Pair]:
    """Return the capitalised bigrams of the sentence (D10): adjacent capitalised words, the left one not starting the sentence."""
    # The first word after any leading punctuation is capitalised because it
    # starts the sentence, not because it is a name, so it is never the left word.
    words, lemma = sent["words"], sent["lemma"]
    of = {i: k for k, s in enumerate(spans(sent)) for i in s.words}
    sent_ne = bool(of)
    pairs = []
    for a in range(_sentence_start(sent) + 1, len(words) - 1):
        b = a + 1
        if not (words[a][:1].isupper() and words[b][:1].isupper()):
            continue
        if parent(sent, b) == a:
            deprel, direction = sent["deprel"][b], "ba"
        elif parent(sent, a) == b:
            deprel, direction = sent["deprel"][a], "ab"
        else:
            deprel, direction = "", ""
        ka, kb = of.get(a), of.get(b)
        if ka is not None and ka == kb:
            ne, tag = "same", sent["ne_tag"][ka]
        elif ka is not None and kb is not None:
            ne, tag = "diff", ""
        elif ka is not None or kb is not None:
            ne, tag = "one", ""
        else:
            ne, tag = "none", ""
        pairs.append(
            Pair(
                a=lemma[a].lower(),
                b=lemma[b].lower(),
                i=a,
                all_caps=any(len(w) > 1 and w.isupper() for w in (words[a], words[b])),
                deprel=deprel,
                direction=direction,
                ne=ne,
                tag=tag,
                a_inflected=case(sent, a) not in {None, "n", "g"},
                sent_ne=sent_ne,
            )
        )
    return pairs


def _indicators(p: Pair, text_id: int) -> dict:
    """Return the 0/1 count columns of one pair occurrence, as summed by pair_table."""
    flat = p.deprel.startswith("flat")  # flat and its subtypes (D5)
    nmod = p.deprel.startswith("nmod")
    appos = p.deprel.startswith("appos")
    row = {
        "a": p.a,
        "b": p.b,
        "example": text_id,
        "n": 1,
        "all_caps": p.all_caps,
        "flat_ba": flat and p.direction == "ba",
        "flat_ab": flat and p.direction == "ab",
        "nmod": nmod,
        "appos": appos,
        "other_arc": bool(p.deprel) and not (flat or nmod or appos),
        "no_arc": not p.deprel,
        "same_span": p.ne == "same",
        "diff_spans": p.ne == "diff",
        "one_in_ne": p.ne == "one",
        "no_ne": p.ne == "none",
        "flat_same": flat and p.ne == "same",
        "flat_diff": flat and p.ne == "diff",
        "flat_one": flat and p.ne == "one",
        "flat_no_ne": flat and p.ne == "none",
        # a part of no_ne: the sentence has no NE at all. Those sentences are
        # only read with io.corpus(no_ne=True), so n - no_ne_sent gives the
        # counts over sentences with an NE (D1).
        "no_ne_sent": not p.sent_ne,
        "flat_no_ne_sent": flat and not p.sent_ne,
        "a_inflected": p.a_inflected,
    }
    if p.tag:
        # one column per NE type seen, so gold data gets its own types (GEP, PROD, ...)
        row[f"same_{p.tag.lower()}"] = True
        row[f"flat_same_{p.tag.lower()}"] = flat
    return row


def _sum_pairs(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Return the frames' count columns summed per (a, b), keeping the first example."""
    df = pd.concat(frames, ignore_index=True)
    counts = [c for c in df.columns if c not in ("a", "b", "example")]
    # a column is missing from a frame that never saw that NE type
    df[counts] = df[counts].fillna(0).astype("int64")
    agg = {c: "sum" for c in counts} | {"example": "first"}
    return df.groupby(["a", "b"], sort=False, as_index=False).agg(agg)


def pair_table(
    parts: Iterable[Iterable[dict]], min_n: int = 2, merge_every: int = 20
) -> pd.DataFrame:
    """Return one row of counts per capitalised lemma pair seen at least min_n times, over the parts of a corpus (one per file)."""
    # Each part is summed on its own and the part sums are merged every
    # merge_every parts, so the occurrences of the whole corpus are never in
    # memory together. Counting per part also gives "files", the number of
    # parts a pair occurs in: a rough check on pairs whose count comes from
    # repeated text in one stretch of the corpus.
    cap = Counter()
    merged, pending = [], []
    for part in parts:
        rows = []
        for sent in part:
            cap.update(capital_lemmas(sent))
            rows.extend(_indicators(p, sent["text_id"]) for p in capital_pairs(sent))
        if rows:
            pending.append(_sum_pairs([pd.DataFrame(rows)]).assign(files=1))
        if len(pending) >= merge_every:
            merged, pending = [_sum_pairs(merged + pending)], []
    if not merged + pending:
        return pd.DataFrame()
    table = _sum_pairs(merged + pending)
    table = table[table["n"] >= min_n].copy()
    table["flat"] = table["flat_ba"] + table["flat_ab"]
    table["cap_a"] = table["a"].map(cap).astype("int64")
    table["cap_b"] = table["b"].map(cap).astype("int64")
    first = ["a", "b", "n", "cap_a", "cap_b", "files", "flat"]
    table = table[first + [c for c in table.columns if c not in first]]
    return table.sort_values("n", ascending=False, ignore_index=True)
