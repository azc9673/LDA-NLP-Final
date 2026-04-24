from __future__ import annotations

from collections import defaultdict

from .types import FeedTopicRow, TopicRow


def weighted_average_topic_vectors(
    vectors: list[list[float]],
    weights: list[float],
) -> list[float]:
    if not vectors:
        raise ValueError("Cannot average empty vector list.")
    if len(vectors) != len(weights):
        raise ValueError("Vectors and weights must have the same length.")

    k = len(vectors[0])
    avg = [0.0] * k
    total_weight = 0.0

    for vec, weight in zip(vectors, weights):
        if len(vec) != k:
            raise ValueError("Mismatched vector lengths.")

        safe_weight = max(float(weight), 0.0)
        total_weight += safe_weight

        for i, value in enumerate(vec):
            avg[i] += value * safe_weight

    if total_weight == 0.0:
        raise ValueError("At least one weight must be positive.")

    avg = [value / total_weight for value in avg]

    total = sum(avg)
    if total > 0:
        avg = [value / total for value in avg]

    return avg


def aggregate_feed_topics(doc_topic_rows: list[TopicRow]) -> list[FeedTopicRow]:
    grouped: dict[tuple[str, str, str], list[TopicRow]] = defaultdict(list)

    for row in doc_topic_rows:
        key = (row.user_id, row.session_id, row.feed_type)
        grouped[key].append(row)

    feed_rows: list[FeedTopicRow] = []

    for (user_id, session_id, feed_type), rows in grouped.items():
        avg = weighted_average_topic_vectors(
            vectors=[row.topic_probs for row in rows],
            weights=[row.token_count for row in rows],
        )
        feed_rows.append(
            FeedTopicRow(
                user_id=user_id,
                session_id=session_id,
                feed_type=feed_type,
                topic_probs=avg,
            )
        )

    return feed_rows
