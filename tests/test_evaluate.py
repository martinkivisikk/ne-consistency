import pandas as pd
import pytest

from ne_consistency.evaluate import precision, sample, wilson


def test_sample_is_reproducible_and_capped():
    assert sample(list(range(100)), 5, seed=1) == sample(list(range(100)), 5, seed=1)
    assert sorted(sample([1, 2], 5, seed=1)) == [1, 2]


def test_wilson():
    # 10/10 only shows the rate is above 0.72; 73/73 reaches 0.95
    assert wilson(10, 10)[0] == pytest.approx(0.722, abs=0.001)
    assert wilson(73, 73)[0] == pytest.approx(0.950, abs=0.001)
    assert wilson(0, 0) == (0.0, 1.0)


def test_precision():
    labels = pd.DataFrame(
        {"rule": ["a", "a", "a", "b"], "correct": [True, True, False, True]}
    )
    table = precision(labels).set_index("rule")
    assert table.loc["a", "k"] == 2
    assert table.loc["a", "n"] == 3
    assert table.loc["b", "share"] == 1.0
