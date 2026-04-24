from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RawPost:
    user_id: str
    session_id: str
    feed_type: str
    position: int
    text: str
    post_id: str | None = None
    author_handle: str | None = None
    collected_at: str | None = None


@dataclass(frozen=True)
class ProcessedPost:
    user_id: str
    session_id: str
    feed_type: str
    position: int
    original_text: str
    tokens: list[str]
    post_id: str | None = None


@dataclass(frozen=True)
class GroupedDocument:
    doc_id: str
    user_id: str
    session_id: str
    feed_type: str
    chunk_id: int
    source_post_ids: list[str]
    tokens: list[str]


@dataclass(frozen=True)
class TopicModelConfig:
    num_topics: int
    passes: int = 15
    iterations: int = 200
    chunksize: int = 2000
    random_state: int = 42
    alpha: str = "auto"
    eta: str = "auto"
    minimum_probability: float = 0.0


@dataclass(frozen=True)
class TopicRow:
    doc_id: str
    user_id: str
    session_id: str
    feed_type: str
    chunk_id: int
    token_count: int
    topic_probs: list[float]


@dataclass(frozen=True)
class FeedTopicRow:
    user_id: str
    session_id: str
    feed_type: str
    topic_probs: list[float]


@dataclass(frozen=True)
class FeedComparisonRow:
    user_id: str
    session_id: str
    entropy_for_you: float
    entropy_following: float
    entropy_delta: float
    coverage_for_you: int
    coverage_following: int
    coverage_delta: int
    kl_fy_to_following: float
    kl_following_to_fy: float
    js_divergence: float


@dataclass(frozen=True)
class TopicModelArtifacts:
    model_path: Path
    dictionary_path: Path
    all_doc_topics_path: Path
    train_doc_topics_path: Path
    dev_doc_topics_path: Path
    test_doc_topics_path: Path
    feed_topics_path: Path
    feed_comparisons_path: Path
    topics_json_path: Path
    run_summary_path: Path
