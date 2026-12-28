
import math


def precision_at_k(
    relevance: list[int],
    k: int = 5,
    threshold: int = 2,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    top_k = relevance[:k]

    relevant_count = sum(
        label >= threshold
        for label in top_k
    )

    return relevant_count / k


def dcg_at_k(
    relevance: list[int],
    k: int = 10,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    return sum(
        (2 ** label - 1) / math.log2(index + 2)
        for index, label in enumerate(relevance[:k])
    )


def ndcg_at_k(
    relevance: list[int],
    k: int = 10,
) -> float:

    actual_dcg = dcg_at_k(relevance, k)

    ideal_relevance = sorted(
        relevance,
        reverse=True,
    )

    ideal_dcg = dcg_at_k(ideal_relevance, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg
