# Implementation Details

## Overview
This project implements an LDA-based comparison pipeline for paired social feed snapshots. The main goal is to compare `for_you` and `following` feeds within the same `(user_id, session_id)` using topic-distribution metrics such as entropy, coverage, KL divergence, and JS divergence.

The runnable entrypoint is:

`run_pipeline.py`

Core code lives under:

`src/`

## End-to-End Flow
The current pipeline executes in this order:

1. Load raw posts from a CSV.
2. Normalize and tokenize each post.
3. Group short posts into chunked documents for topic modeling.
4. Split grouped documents by `(user_id, session_id)` into train, dev, and test sets.
5. Build a gensim dictionary from training documents.
6. Train candidate LDA models for the requested topic counts.
7. Select the best topic count by coherence score.
8. Infer topic distributions for all grouped documents.
9. Aggregate document-level topic vectors into feed-level topic vectors.
10. Compare paired `for_you` and `following` feed vectors.
11. Write model artifacts and CSV/JSON outputs.

## Module Breakdown

### `run_pipeline.py`
This is the CLI entrypoint.

Responsibilities:
- parse CLI arguments
- load raw input data
- run preprocessing, grouping, splitting, training, inference, aggregation, and comparison
- save outputs to the requested directory

Important arguments:
- `--input`: input CSV path
- `--output-dir`: output folder
- `--chunk-size`: posts per grouped LDA document
- `--topic-counts`: candidate topic counts, comma-separated
- `--workers`: LDA training workers
- `--no-below`: minimum document frequency for dictionary terms
- `--no-above`: maximum allowed document frequency ratio
- `--coverage-threshold`: threshold for counting active topics
- `--topn`: top words to export per topic

### `src/io_utils.py`
Handles input validation and output writing.

Current behavior:
- validates required columns: `user_id`, `session_id`, `feed_type`, `position`, `text`
- normalizes `feed_type` to lowercase
- rejects invalid `feed_type` values
- writes document-topic CSVs
- writes feed-topic CSVs
- writes feed-comparison CSVs
- writes JSON outputs

### `src/preprocess.py`
Handles text cleanup and tokenization.

Current preprocessing steps:
- lowercase text
- remove URLs
- remove `@mentions`
- remove most punctuation and non-alphanumeric symbols
- replace `#` with spaces so hashtags become regular tokens
- collapse repeated whitespace
- split on whitespace
- remove stopwords using gensim's stopword list

Important limitation:
- non-English characters, emojis, and some social-media-specific signals are stripped aggressively

### `src/corpus.py`
Builds grouped documents and dataset splits.

Current behavior:
- groups posts by `(user_id, session_id, feed_type)`
- sorts posts within each group by `position`
- merges consecutive posts into chunks of size `chunk_size`
- assigns chunk IDs per grouped feed
- splits sessions into train/dev/test at the session level

Why split by session:
- prevents the same session from leaking across train and evaluation partitions
- keeps `for_you` and `following` content for a session together in the same split

### `src/lda_pipeline.py`
Handles dictionary construction, model training, coherence evaluation, and topic inference.

Current behavior:
- builds a gensim `Dictionary` from training documents
- applies `filter_extremes(no_below, no_above)`
- falls back to the unfiltered dictionary if filtering removes everything
- trains `LdaModel` when `workers=1`
- trains `LdaMulticore` when `workers>1`
- evaluates candidate topic counts with coherence
- currently uses `u_mass` coherence by default for reliable Windows behavior
- infers dense topic probability vectors for each grouped document

Why `u_mass` coherence is used:
- `c_v` coherence in gensim may trigger multiprocessing behavior on Windows
- this caused permission issues in the local environment during validation
- `u_mass` is a safer current default for this repo

### `src/aggregate_topics.py`
Aggregates document-level topic vectors to feed-level vectors.

Current behavior:
- groups topic rows by `(user_id, session_id, feed_type)`
- computes a weighted average of document topic vectors
- uses `token_count` as the weight

Why token weighting matters:
- it prevents tiny leftover chunks from having the same influence as full chunks

### `src/metrics.py`
Computes feed comparison metrics.

Implemented metrics:
- entropy
- topic coverage
- KL divergence
- JS divergence

Current conventions:
- vectors are normalized before metric calculation
- entropy uses `log2`
- KL uses natural log
- coverage counts topics whose probability is at least `coverage_threshold`
- JS divergence is symmetric
- KL divergence is asymmetric

Delta columns in `feed_comparisons.csv`:
- `entropy_delta = entropy_following - entropy_for_you`
- `coverage_delta = coverage_following - coverage_for_you`

## Data Model
Dataclasses are defined in:

`src/types.py`

Key types:
- `RawPost`: one CSV row
- `ProcessedPost`: one post after normalization/tokenization
- `GroupedDocument`: one chunked LDA document
- `TopicRow`: one document with inferred topic probabilities
- `FeedTopicRow`: one feed-level topic vector
- `FeedComparisonRow`: one paired feed comparison result

## How Topic Probabilities Move Through The Pipeline

### Document level
Each grouped document gets a vector like:

`[topic_0, topic_1, ..., topic_k]`

This represents the model's inferred topic distribution for that chunk.

### Feed level
All grouped documents for the same `(user_id, session_id, feed_type)` are aggregated into one feed vector.

Example:
- `u01, s01, for_you -> [0.84, 0.16]`
- `u01, s01, following -> [0.04, 0.96]`

### Comparison level
The paired feed vectors are compared to produce:
- entropy per feed
- coverage per feed
- directional KL divergences
- symmetric JS divergence

## Output Files

### `lda_model.gensim`
Serialized trained LDA model.

### `lda_dictionary.gensim`
Serialized gensim dictionary mapping tokens to integer IDs.

### `all_document_topics.csv`
Topic distributions for every grouped document across the entire dataset.

Columns:
- `doc_id`
- `user_id`
- `session_id`
- `feed_type`
- `chunk_id`
- `token_count`
- `topic_0 ... topic_k`

### `train_document_topics.csv`
Same schema as `all_document_topics.csv`, but only training documents.

### `dev_document_topics.csv`
Same schema as `all_document_topics.csv`, but only dev documents.

This file is only written if the split contains dev sessions.

### `test_document_topics.csv`
Same schema as `all_document_topics.csv`, but only test documents.

This file is only written if the split contains test sessions.

### `feed_topics.csv`
Feed-level topic vectors after aggregation.

Columns:
- `user_id`
- `session_id`
- `feed_type`
- `topic_0 ... topic_k`

This is the main intermediate file used for feed-level comparison.

### `feed_comparisons.csv`
Main comparison output.

Columns:
- `user_id`
- `session_id`
- `entropy_for_you`
- `entropy_following`
- `entropy_delta`
- `coverage_for_you`
- `coverage_following`
- `coverage_delta`
- `kl_fy_to_following`
- `kl_following_to_fy`
- `js_divergence`

This is the primary output for answering the project question.

### `topics.json`
Human-readable topic summaries with top words and per-word probabilities.

### `run_summary.json`
Run metadata and high-level diagnostics.

Currently includes:
- input path
- raw post count
- processed post count
- grouped document count
- train/dev/test document counts
- selected topic count
- coherence metric
- coherence scores by candidate topic count
- dictionary size
- output directory

## Current Defaults
Current CLI defaults in `run_pipeline.py`:

- input: `data/raw_posts.csv`
- output dir: `outputs`
- chunk size: `10`
- topic counts: `2,3,4`
- workers: `1`
- no_below: `1`
- no_above: `0.8`
- coverage threshold: `0.05`
- topn: `10`

## Known Design Tradeoffs

### Small datasets
Small datasets can produce unstable topic models and weak coherence comparisons.

### Topic count sensitivity
The selected `k` depends heavily on:
- preprocessing quality
- chunking strategy
- dataset size
- repeated template text in the posts

### Synthetic data artifacts
If the input data contains repeated framing phrases, the model may learn style/template topics instead of semantic content topics.

### Preprocessing simplicity
The current tokenizer is intentionally simple and does not:
- lemmatize
- stem
- preserve emojis
- preserve richer hashtag structure
- detect n-grams

### Coverage interpretation
Coverage becomes more informative when the model has more than a very small number of topics. If `k=2`, coverage can only vary a little.

## Typical Analysis Workflow
For comparing `for_you` and `following` feeds:

1. Run the pipeline on a compatible raw-post CSV.
2. Open `run_summary.json` to verify the split and selected topic count.
3. Open `topics.json` to understand what each topic dimension represents.
4. Use `feed_topics.csv` to inspect feed-level topic mixtures.
5. Use `feed_comparisons.csv` as the main analysis table.
6. If a comparison looks odd, trace it back through `all_document_topics.csv`.

## Suggested Next Improvements
Likely next upgrades if the project grows:
- add a dedicated analysis script for summarizing `feed_comparisons.csv`
- add optional custom stopword files
- add phrase detection or n-grams
- export aggregate summary statistics across sessions
- add tests for preprocessing, splitting, and metric correctness
- support richer model-selection diagnostics
