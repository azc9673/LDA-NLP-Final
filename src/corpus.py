from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Iterator

from .types import GroupedDocument, ProcessedPost


def chunked(seq: list[ProcessedPost], chunk_size: int) -> Iterator[list[ProcessedPost]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    for i in range(0, len(seq), chunk_size):
        yield seq[i : i + chunk_size]


def build_grouped_documents(
    posts: list[ProcessedPost],
    chunk_size: int = 10,
) -> list[GroupedDocument]:
    grouped: dict[tuple[str, str, str], list[ProcessedPost]] = defaultdict(list)

    for post in posts:
        key = (post.user_id, post.session_id, post.feed_type)
        grouped[key].append(post)

    docs: list[GroupedDocument] = []

    for (user_id, session_id, feed_type), group_posts in grouped.items():
        group_posts.sort(key=lambda x: x.position)

        for chunk_id, chunk in enumerate(chunked(group_posts, chunk_size)):
            tokens: list[str] = []
            source_post_ids: list[str] = []

            for post in chunk:
                tokens.extend(post.tokens)
                if post.post_id is not None:
                    source_post_ids.append(post.post_id)

            docs.append(
                GroupedDocument(
                    doc_id=f"{user_id}_{session_id}_{feed_type}_{chunk_id}",
                    user_id=user_id,
                    session_id=session_id,
                    feed_type=feed_type,
                    chunk_id=chunk_id,
                    source_post_ids=source_post_ids,
                    tokens=tokens,
                )
            )

    return docs


def split_documents_by_session(
    docs: list[GroupedDocument],
    train_ratio: float = 0.6,
    dev_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[GroupedDocument], list[GroupedDocument], list[GroupedDocument]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0 <= dev_ratio < 1:
        raise ValueError("dev_ratio must be between 0 and 1.")
    if train_ratio + dev_ratio >= 1:
        raise ValueError("train_ratio + dev_ratio must be less than 1.")

    session_keys = sorted({(d.user_id, d.session_id) for d in docs})
    if not session_keys:
        return [], [], []

    rng = random.Random(seed)
    rng.shuffle(session_keys)

    n = len(session_keys)
    n_train = max(1, int(round(n * train_ratio)))
    n_train = min(n_train, n)

    remaining = n - n_train
    n_dev = min(int(round(n * dev_ratio)), remaining)

    if n >= 3 and n_dev == 0 and remaining > 0:
        n_dev = 1
    if n_train + n_dev > n:
        n_dev = max(0, n - n_train)

    train_keys = set(session_keys[:n_train])
    dev_keys = set(session_keys[n_train : n_train + n_dev])
    test_keys = set(session_keys[n_train + n_dev :])

    train_docs = [d for d in docs if (d.user_id, d.session_id) in train_keys]
    dev_docs = [d for d in docs if (d.user_id, d.session_id) in dev_keys]
    test_docs = [d for d in docs if (d.user_id, d.session_id) in test_keys]

    return train_docs, dev_docs, test_docs
