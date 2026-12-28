
import pytest

from matcher.ranking.metrics import (
    precision_at_k,
    dcg_at_k,
    ndcg_at_k,
)


def test_precision_at_5():

    relevance = [3, 2, 0, 3, 1]

    assert precision_at_k(relevance) == 0.6


def test_perfect_precision():

    assert precision_at_k([3, 2, 3, 2, 3]) == 1.0


def test_zero_precision():

    assert precision_at_k([0, 1, 0, 1, 0]) == 0.0


def test_precision_cutoff():

    assert precision_at_k([3, 2, 0, 3], k=2) == 1.0


def test_dcg_single_result():

    assert dcg_at_k([3]) == 7.0


def test_perfect_ndcg():

    assert ndcg_at_k([3, 3, 2, 1, 0]) == 1.0


def test_poor_ndcg():

    assert ndcg_at_k(
        [0, 1, 2, 3, 3]
    ) == pytest.approx(0.5884113698093189)


def test_zero_ndcg():

    assert ndcg_at_k([0, 0, 0]) == 0.0


@pytest.mark.parametrize(
    "metric",
    [precision_at_k, dcg_at_k, ndcg_at_k],
)
def test_invalid_k(metric):

    with pytest.raises(ValueError):
        metric([3, 2, 1], k=0)
