from __future__ import annotations

import os

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel, LdaMulticore

from .types import GroupedDocument, TopicModelConfig, TopicRow

TopicModel = LdaModel | LdaMulticore


def build_dictionary(
    docs: list[GroupedDocument],
    no_below: int = 1,
    no_above: float = 0.8,
) -> Dictionary:
    if not docs:
        raise ValueError("Cannot build a dictionary from zero documents.")

    base_dictionary = Dictionary(doc.tokens for doc in docs if doc.tokens)
    if len(base_dictionary) == 0:
        raise ValueError("Dictionary is empty. Check preprocessing and input data.")

    dictionary = Dictionary(doc.tokens for doc in docs if doc.tokens)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above)

    if len(dictionary) == 0:
        return base_dictionary

    return dictionary


def docs_to_bow(
    docs: list[GroupedDocument],
    dictionary: Dictionary,
) -> list[list[tuple[int, int]]]:
    return [dictionary.doc2bow(doc.tokens) for doc in docs]


def train_lda_model(
    train_docs: list[GroupedDocument],
    dictionary: Dictionary,
    config: TopicModelConfig,
    workers: int = 1,
) -> TopicModel:
    if not train_docs:
        raise ValueError("Cannot train an LDA model with zero training documents.")

    train_corpus = docs_to_bow(train_docs, dictionary)
    if not any(train_corpus):
        raise ValueError(
            "Training corpus is empty after dictionary filtering. "
            "Try lowering no_below or adjusting preprocessing."
        )

    safe_workers = max(1, min(workers, os.cpu_count() or 1))
    model_kwargs = {
        "corpus": train_corpus,
        "id2word": dictionary,
        "num_topics": config.num_topics,
        "passes": config.passes,
        "iterations": config.iterations,
        "chunksize": config.chunksize,
        "random_state": config.random_state,
        "alpha": config.alpha,
        "eta": config.eta,
        "minimum_probability": config.minimum_probability,
    }

    if safe_workers == 1:
        return LdaModel(**model_kwargs)

    return LdaMulticore(workers=safe_workers, **model_kwargs)


def score_coherence(
    model: TopicModel,
    docs: list[GroupedDocument],
    dictionary: Dictionary,
    coherence: str = "u_mass",
) -> float:
    if not docs:
        raise ValueError("Cannot score coherence with zero documents.")

    if coherence == "u_mass":
        cm = CoherenceModel(
            model=model,
            corpus=docs_to_bow(docs, dictionary),
            dictionary=dictionary,
            coherence=coherence,
            processes=1,
        )
        return float(cm.get_coherence())

    try:
        cm = CoherenceModel(
            model=model,
            texts=[doc.tokens for doc in docs],
            dictionary=dictionary,
            coherence=coherence,
            processes=1,
        )
        return float(cm.get_coherence())
    except (OSError, PermissionError):
        fallback_cm = CoherenceModel(
            model=model,
            corpus=docs_to_bow(docs, dictionary),
            dictionary=dictionary,
            coherence="u_mass",
            processes=1,
        )
        return float(fallback_cm.get_coherence())


def select_best_lda_model(
    train_docs: list[GroupedDocument],
    dev_docs: list[GroupedDocument],
    topic_counts: list[int],
    workers: int = 1,
    no_below: int = 1,
    no_above: float = 0.8,
) -> tuple[TopicModel, Dictionary, TopicModelConfig, dict[int, float]]:
    if not train_docs:
        raise ValueError("At least one training document is required.")

    cleaned_topic_counts = sorted({k for k in topic_counts if k > 0})
    if not cleaned_topic_counts:
        raise ValueError("topic_counts must contain at least one positive integer.")

    best_model: TopicModel | None = None
    best_config: TopicModelConfig | None = None
    best_score = float("-inf")
    scores: dict[int, float] = {}

    dictionary = build_dictionary(train_docs, no_below=no_below, no_above=no_above)
    evaluation_docs = dev_docs or train_docs

    for k in cleaned_topic_counts:
        config = TopicModelConfig(num_topics=k)
        model = train_lda_model(train_docs, dictionary, config, workers=workers)
        score = score_coherence(model, evaluation_docs, dictionary)
        scores[k] = score

        if score > best_score:
            best_score = score
            best_model = model
            best_config = config

    assert best_model is not None
    assert best_config is not None
    return best_model, dictionary, best_config, scores


def dense_topic_vector(
    sparse_topics: list[tuple[int, float]],
    num_topics: int,
) -> list[float]:
    dense = [0.0] * num_topics
    for topic_id, prob in sparse_topics:
        dense[topic_id] = float(prob)

    total = sum(dense)
    if total > 0:
        dense = [x / total for x in dense]
    return dense


def infer_document_topics(
    model: TopicModel,
    docs: list[GroupedDocument],
    dictionary: Dictionary,
) -> list[TopicRow]:
    rows: list[TopicRow] = []
    num_topics = model.num_topics

    for doc in docs:
        bow = dictionary.doc2bow(doc.tokens)
        sparse = model.get_document_topics(bow, minimum_probability=0.0)
        probs = dense_topic_vector(sparse, num_topics)

        rows.append(
            TopicRow(
                doc_id=doc.doc_id,
                user_id=doc.user_id,
                session_id=doc.session_id,
                feed_type=doc.feed_type,
                chunk_id=doc.chunk_id,
                token_count=len(doc.tokens),
                topic_probs=probs,
            )
        )

    return rows


def export_topics_json(model: TopicModel, topn: int = 10) -> list[dict]:
    topics: list[dict] = []
    shown = model.show_topics(
        num_topics=model.num_topics,
        num_words=topn,
        formatted=False,
    )

    for topic_id, word_probs in shown:
        topics.append(
            {
                "topic_id": topic_id,
                "top_words": [
                    {"word": word, "prob": float(prob)}
                    for word, prob in word_probs
                ],
            }
        )

    return topics
