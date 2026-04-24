from __future__ import annotations

import math
from collections import defaultdict

from .types import FeedComparisonRow, FeedTopicRow

EPS = 1e-12


def _normalize(probs: list[float]) -> list[float]:
    total = sum(probs)
    if total <= 0:
        return [0.0 for _ in probs]
    return [p / total for p in probs]


def entropy(probs: list[float]) -> float:
    normalized = _normalize(probs)
    return -sum(p * math.log2(p + EPS) for p in normalized if p > 0.0)


def topic_coverage(probs: list[float], threshold: float = 0.05) -> int:
    normalized = _normalize(probs)
    return sum(1 for p in normalized if p >= threshold)


def kl_divergence(p: list[float], q: list[float]) -> float:
    if len(p) != len(q):
        raise ValueError("KL divergence requires equal-length vectors.")

    p_norm = _normalize(p)
    q_norm = _normalize(q)
    return sum(
        pi * math.log((pi + EPS) / (qi + EPS))
        for pi, qi in zip(p_norm, q_norm)
        if pi > 0.0
    )


def js_divergence(p: list[float], q: list[float]) -> float:
    if len(p) != len(q):
        raise ValueError("JS divergence requires equal-length vectors.")

    p_norm = _normalize(p)
    q_norm = _normalize(q)
    m = [(pi + qi) / 2.0 for pi, qi in zip(p_norm, q_norm)]
    return 0.5 * kl_divergence(p_norm, m) + 0.5 * kl_divergence(q_norm, m)


def compare_paired_feeds(
    feed_rows: list[FeedTopicRow],
    coverage_threshold: float = 0.05,
) -> list[FeedComparisonRow]:
    grouped: dict[tuple[str, str], dict[str, FeedTopicRow]] = defaultdict(dict)

    for row in feed_rows:
        grouped[(row.user_id, row.session_id)][row.feed_type] = row

    comparisons: list[FeedComparisonRow] = []

    for (user_id, session_id), pair in grouped.items():
        if "for_you" not in pair or "following" not in pair:
            continue

        fy = pair["for_you"].topic_probs
        flw = pair["following"].topic_probs

        entropy_fy = entropy(fy)
        entropy_flw = entropy(flw)

        coverage_fy = topic_coverage(fy, threshold=coverage_threshold)
        coverage_flw = topic_coverage(flw, threshold=coverage_threshold)

        comparisons.append(
            FeedComparisonRow(
                user_id=user_id,
                session_id=session_id,
                entropy_for_you=entropy_fy,
                entropy_following=entropy_flw,
                entropy_delta=entropy_flw - entropy_fy,
                coverage_for_you=coverage_fy,
                coverage_following=coverage_flw,
                coverage_delta=coverage_flw - coverage_fy,
                kl_fy_to_following=kl_divergence(fy, flw),
                kl_following_to_fy=kl_divergence(flw, fy),
                js_divergence=js_divergence(fy, flw),
            )
        )

    return comparisons
