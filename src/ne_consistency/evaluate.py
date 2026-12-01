"""How good a rule is."""

import math
import random

import pandas as pd


def sample(items: list, n: int, seed: int) -> list:
    """Return n items (or all, if fewer) drawn at random without replacement."""
    return random.Random(seed).sample(items, min(n, len(items)))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for k successes out of n (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (centre - half, centre + half)


def precision(labels: pd.DataFrame) -> pd.DataFrame:
    """Return k, n, share and Wilson interval of correct findings per rule."""
    # labels has one row per labelled finding, with columns "rule" and
    # "correct" (True when the finding points at a real error)
    rows = []
    for rule, group in labels.groupby("rule"):
        k, n = int(group["correct"].sum()), len(group)
        low, high = wilson(k, n)
        rows.append(
            {"rule": rule, "k": k, "n": n, "share": k / n, "low": low, "high": high}
        )
    return pd.DataFrame(rows)
