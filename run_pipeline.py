from __future__ import annotations

import argparse
from pathlib import Path

from gensim.parsing.preprocessing import STOPWORDS

from src.aggregate_topics import aggregate_feed_topics
from src.corpus import build_grouped_documents, split_documents_by_session
from src.io_utils import (
    load_raw_posts,
    write_document_topics_csv,
    write_feed_comparisons_csv,
    write_feed_topics_csv,
    write_json,
)
from src.lda_pipeline import export_topics_json, infer_document_topics, select_best_lda_model
from src.metrics import compare_paired_feeds
from src.preprocess import preprocess_posts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the LDA feed-diversity pipeline on a CSV of feed posts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_posts.csv"),
        help="Path to the raw post CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where pipeline artifacts will be written.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10,
        help="Number of posts to merge into one LDA document.",
    )
    parser.add_argument(
        "--topic-counts",
        type=str,
        default="2,3,4",
        help="Comma-separated candidate topic counts to evaluate.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of workers for LDA training. Use 1 for the most reliable Windows behavior.",
    )
    parser.add_argument(
        "--no-below",
        type=int,
        default=1,
        help="Minimum document frequency for dictionary terms.",
    )
    parser.add_argument(
        "--no-above",
        type=float,
        default=0.8,
        help="Maximum document frequency ratio for dictionary terms.",
    )
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=0.05,
        help="Threshold used when counting active topics in a feed vector.",
    )
    parser.add_argument(
        "--topn",
        type=int,
        default=10,
        help="Number of top words to export per topic.",
    )
    return parser.parse_args()


def parse_topic_counts(raw_value: str) -> list[int]:
    topic_counts = [int(piece.strip()) for piece in raw_value.split(",") if piece.strip()]
    if not topic_counts:
        raise ValueError("At least one topic count is required.")
    return topic_counts


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_posts = load_raw_posts(args.input)
    processed_posts = preprocess_posts(raw_posts, stopwords=set(STOPWORDS))
    grouped_docs = build_grouped_documents(processed_posts, chunk_size=args.chunk_size)
    train_docs, dev_docs, test_docs = split_documents_by_session(grouped_docs)

    model, dictionary, best_config, coherence_scores = select_best_lda_model(
        train_docs=train_docs,
        dev_docs=dev_docs,
        topic_counts=parse_topic_counts(args.topic_counts),
        workers=args.workers,
        no_below=args.no_below,
        no_above=args.no_above,
    )

    all_doc_rows = infer_document_topics(model, grouped_docs, dictionary)
    train_doc_rows = infer_document_topics(model, train_docs, dictionary)
    dev_doc_rows = infer_document_topics(model, dev_docs, dictionary)
    test_doc_rows = infer_document_topics(model, test_docs, dictionary)

    feed_rows = aggregate_feed_topics(all_doc_rows)
    comparison_rows = compare_paired_feeds(
        feed_rows,
        coverage_threshold=args.coverage_threshold,
    )
    topics_json = export_topics_json(model, topn=args.topn)

    model.save(str(args.output_dir / "lda_model.gensim"))
    dictionary.save(str(args.output_dir / "lda_dictionary.gensim"))
    write_document_topics_csv(all_doc_rows, args.output_dir / "all_document_topics.csv")
    write_document_topics_csv(train_doc_rows, args.output_dir / "train_document_topics.csv")
    if dev_doc_rows:
        write_document_topics_csv(dev_doc_rows, args.output_dir / "dev_document_topics.csv")
    if test_doc_rows:
        write_document_topics_csv(test_doc_rows, args.output_dir / "test_document_topics.csv")
    write_feed_topics_csv(feed_rows, args.output_dir / "feed_topics.csv")
    if comparison_rows:
        write_feed_comparisons_csv(comparison_rows, args.output_dir / "feed_comparisons.csv")
    write_json(topics_json, args.output_dir / "topics.json")
    write_json(
        {
            "input_path": str(args.input),
            "raw_post_count": len(raw_posts),
            "processed_post_count": len(processed_posts),
            "grouped_document_count": len(grouped_docs),
            "train_document_count": len(train_docs),
            "dev_document_count": len(dev_docs),
            "test_document_count": len(test_docs),
            "selected_num_topics": best_config.num_topics,
            "coherence_metric": "u_mass",
            "coherence_scores": coherence_scores,
            "dictionary_size": len(dictionary),
            "output_dir": str(args.output_dir),
        },
        args.output_dir / "run_summary.json",
    )

    print(f"Wrote pipeline artifacts to {args.output_dir.resolve()}")
    print(
        "Documents:"
        f" total={len(grouped_docs)}, train={len(train_docs)},"
        f" dev={len(dev_docs)}, test={len(test_docs)}"
    )
    print(
        "Selected topics:"
        f" k={best_config.num_topics}, dictionary_size={len(dictionary)}"
    )


if __name__ == "__main__":
    main()
