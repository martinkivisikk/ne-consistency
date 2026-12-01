"""Descriptions of NE spans, without judging whether they are right or wrong."""

from collections import Counter
from collections.abc import Callable, Iterable
from typing import NamedTuple

from ne_consistency.span import Span, case, internal_arcs, outgoing_arcs, roots, spans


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
