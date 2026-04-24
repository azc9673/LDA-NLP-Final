from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .types import FeedComparisonRow, FeedTopicRow, RawPost, TopicRow

REQUIRED_COLUMNS = {"user_id", "session_id", "feed_type", "position", "text"}
VALID_FEED_TYPES = {"for_you", "following"}


def _ensure_parent_dir(path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def load_raw_posts(csv_path: str | Path) -> list[RawPost]:
    csv_path = Path(csv_path)
    rows: list[RawPost] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} is empty or missing a header row.")

        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"{csv_path} is missing required columns: {sorted(missing)}"
            )

        for line_number, row in enumerate(reader, start=2):
            feed_type = row["feed_type"].strip().lower()
            if feed_type not in VALID_FEED_TYPES:
                raise ValueError(
                    f"Invalid feed_type {feed_type!r} on line {line_number}. "
                    f"Expected one of {sorted(VALID_FEED_TYPES)}."
                )

            rows.append(
                RawPost(
                    user_id=row["user_id"].strip(),
                    session_id=row["session_id"].strip(),
                    feed_type=feed_type,
                    position=int(row["position"]),
                    text=row["text"],
                    post_id=(row.get("post_id") or "").strip() or None,
                    author_handle=(row.get("author_handle") or "").strip() or None,
                    collected_at=(row.get("collected_at") or "").strip() or None,
                )
            )

    return rows


def write_document_topics_csv(rows: Iterable[TopicRow], out_path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No topic rows to write.")

    k = len(rows[0].topic_probs)
    fieldnames = [
        "doc_id",
        "user_id",
        "session_id",
        "feed_type",
        "chunk_id",
        "token_count",
    ] + [f"topic_{i}" for i in range(k)]

    out_path = _ensure_parent_dir(out_path)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = {
                "doc_id": row.doc_id,
                "user_id": row.user_id,
                "session_id": row.session_id,
                "feed_type": row.feed_type,
                "chunk_id": row.chunk_id,
                "token_count": row.token_count,
            }
            for i, prob in enumerate(row.topic_probs):
                record[f"topic_{i}"] = prob
            writer.writerow(record)


def write_feed_topics_csv(rows: Iterable[FeedTopicRow], out_path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No feed topic rows to write.")

    k = len(rows[0].topic_probs)
    fieldnames = ["user_id", "session_id", "feed_type"] + [f"topic_{i}" for i in range(k)]

    out_path = _ensure_parent_dir(out_path)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = {
                "user_id": row.user_id,
                "session_id": row.session_id,
                "feed_type": row.feed_type,
            }
            for i, prob in enumerate(row.topic_probs):
                record[f"topic_{i}"] = prob
            writer.writerow(record)


def write_feed_comparisons_csv(
    rows: Iterable[FeedComparisonRow],
    out_path: str | Path,
) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No feed comparison rows to write.")

    fieldnames = [
        "user_id",
        "session_id",
        "entropy_for_you",
        "entropy_following",
        "entropy_delta",
        "coverage_for_you",
        "coverage_following",
        "coverage_delta",
        "kl_fy_to_following",
        "kl_following_to_fy",
        "js_divergence",
    ]

    out_path = _ensure_parent_dir(out_path)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "user_id": row.user_id,
                    "session_id": row.session_id,
                    "entropy_for_you": row.entropy_for_you,
                    "entropy_following": row.entropy_following,
                    "entropy_delta": row.entropy_delta,
                    "coverage_for_you": row.coverage_for_you,
                    "coverage_following": row.coverage_following,
                    "coverage_delta": row.coverage_delta,
                    "kl_fy_to_following": row.kl_fy_to_following,
                    "kl_following_to_fy": row.kl_following_to_fy,
                    "js_divergence": row.js_divergence,
                }
            )


def write_json(data: Any, out_path: str | Path) -> None:
    out_path = _ensure_parent_dir(out_path)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
