import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from inferbench.arrivals import PATTERNS, arrivals


def test_even_arrivals_are_exactly_spaced():
    assert arrivals(4, 1.0, "even") == [0.0, 0.25, 0.5, 0.75]
    assert arrivals(0.5, 1.0, "even") == [0.0]


@given(st.floats(0.5, 500), st.floats(0.1, 5), st.sampled_from(PATTERNS), st.integers(0, 2**32))
def test_arrivals_are_in_order_inside_the_run_and_repeatable(rate, seconds, pattern, seed):
    times = arrivals(rate, seconds, pattern, seed)
    assert times == sorted(times)
    assert all(0 <= t < seconds for t in times)
    assert times == arrivals(rate, seconds, pattern, seed)


def test_poisson_arrivals_have_the_right_average_and_spread():
    times = arrivals(100, 1_000, "poisson", seed=1)
    # The count is Poisson(100,000): its standard deviation is about 316, so this is 4 of them.
    assert abs(len(times) - 100_000) < 1_265
    gaps = np.diff(times)
    # Exponential gaps have a standard deviation equal to their mean. Even ones would have none.
    assert gaps.std() / gaps.mean() == pytest.approx(1.0, abs=0.02)


def test_a_different_seed_gives_different_arrivals():
    assert arrivals(10, 5, seed=1) != arrivals(10, 5, seed=2)


def test_unknown_patterns_are_refused():
    with pytest.raises(ValueError, match="poisson, even"):
        arrivals(1, 1, "bursty")
