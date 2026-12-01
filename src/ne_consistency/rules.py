"""Rules that each take an NE span and return a Finding or None."""

from dataclasses import dataclass

from ne_consistency.span import Span, parent, roots, spans


@dataclass(frozen=True)
class Finding:
    rule: str
    action: str  # "flag" | "extend" | "shrink" | "split"
    span: Span
    new_words: tuple[int, ...] | None = None  # proposed span after the action


def multi_root(span: Span) -> Finding | None:
    """Flag a span that is not a complete subtree."""
    if len(roots(span)) > 1:
        return Finding("multi_root", "flag", span)
    return None


def flat_out_left(span: Span) -> Finding | None:
    """Flag a span with a word attached by flat to the word right before the span."""
    # A flat arc joins the parts of one name, so either the span misses the
    # word before it (Salt [Lake City]) or the parser joined two separate
    # words. This rule cannot tell the two apart, so it flags instead of
    # proposing to extend the span left.
    before = span.words[0] - 1
    if before < 0:
        return None
    for i in span.words:
        if parent(span.sent, i) == before and span.sent["deprel"][i].startswith("flat"):
            return Finding("flat_out_left", "flag", span)
    return None


RULES = [multi_root, flat_out_left]


def apply_rules(sent: dict) -> list[Finding]:
    """Return every finding of every rule for the sentence."""
    findings = []
    for span in spans(sent):
        for rule in RULES:
            finding = rule(span)
            if finding is not None:
                findings.append(finding)
    return findings
