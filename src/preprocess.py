from __future__ import annotations

import re
from collections.abc import Iterable

from .types import ProcessedPost, RawPost

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
NON_WORD_RE = re.compile(r"[^a-zA-Z0-9#'\s]")

def normalize_text(text: str) -> str:
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str, stopwords: set[str]) -> list[str]:
    return [tok for tok in text.split() if tok and tok not in stopwords]

def preprocess_posts(raw_posts: Iterable[RawPost], stopwords: set[str]) -> list[ProcessedPost]:
    processed: list[ProcessedPost] = []

    for post in raw_posts:
        normalized = normalize_text(post.text)
        tokens = tokenize(normalized, stopwords)

        if not tokens:
            continue

        processed.append(
            ProcessedPost(
                user_id=post.user_id,
                session_id=post.session_id,
                feed_type=post.feed_type,
                position=post.position,
                original_text=post.text,
                tokens=tokens,
                post_id=post.post_id,
            )
        )

    return processed