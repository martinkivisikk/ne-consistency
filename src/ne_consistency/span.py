"""An NE span and its place in the dependency tree."""

# Word indices are 0-based everywhere. The sentence dict stores heads as
# 1-based ids with 0 for the root (as the parser writes them); parent() is the
# only function that reads them, so the conversion happens in one place.

from dataclasses import dataclass, field

# Vabamorf case codes as they appear in `form` (e.g. "sg g", "pl in")
CASES = {
    "n", "g", "p", "ill", "in", "el", "all", "ad", "abl",
    "tr", "ter", "es", "ab", "kom", "adt",
}  # fmt: skip


@dataclass(frozen=True)
class Span:
    sent: dict = field(repr=False, compare=False)
    tag: str
    words: tuple[int, ...]  # sorted 0-based word indices


def spans(sent: dict) -> list[Span]:
    """Return the NE spans of a sentence."""
    return [
        Span(sent, tag, tuple(sorted(idx)))
        for tag, idx in zip(sent["ne_tag"], sent["ne_words"])
    ]


def text(span: Span) -> str:
    """Return the words of the span joined by spaces."""
    return " ".join(span.sent["words"][i] for i in span.words)


def parent(sent: dict, i: int) -> int | None:
    """Return the 0-based index of word i's head, or None if i is the root."""
    head = sent["head"][i]
    return head - 1 if head > 0 else None


def case(sent: dict, i: int) -> str | None:
    """Return the case code of word i, or None if it has no case."""
    found = [part for part in sent["form"][i].split() if part in CASES]
    return found[-1] if found else None


def roots(span: Span) -> list[int]:
    """Return the span words whose parent is outside the span."""
    # A span with exactly one root is connected in the tree. It is the root's
    # whole subtree only if no outside word attaches into it (incoming_arcs).
    return [i for i in span.words if parent(span.sent, i) not in span.words]


def internal_arcs(span: Span) -> list[tuple[int, int, str]]:
    """Return (dependent, head, deprel) for arcs with both ends inside the span."""
    arcs = []
    for i in span.words:
        head = parent(span.sent, i)
        if head in span.words:
            arcs.append((i, head, span.sent["deprel"][i]))
    return arcs


def outgoing_arcs(span: Span) -> list[tuple[int, int | None, str]]:
    """Return (dependent, head, deprel) for arcs from a span word to its head outside the span."""
    # head is None when the span word is the root of the whole sentence
    return [(i, parent(span.sent, i), span.sent["deprel"][i]) for i in roots(span)]


def incoming_arcs(span: Span) -> list[tuple[int, int, str]]:
    """Return (dependent, head, deprel) for arcs from a word outside the span into it."""
    arcs = []
    for i in range(len(span.sent["words"])):
        head = parent(span.sent, i)
        if i not in span.words and head in span.words:
            arcs.append((i, head, span.sent["deprel"][i]))
    return arcs
