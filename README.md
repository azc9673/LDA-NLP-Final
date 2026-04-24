# LDA Feed Diversity Project Starter

## What this pipeline does
1. Load paired `for_you` and `following` post data.
2. Clean and tokenize text.
3. Group short posts into larger LDA documents.
4. Split documents by `(user_id, session_id)` into train/dev/test.
5. Train one shared LDA model across both feed types.
6. Infer topic distributions for each grouped document.
7. Aggregate document-level topics to feed-level topics.
8. Compute entropy, coverage, KL divergence, and JS divergence.

## Expected input
By default, the pipeline reads:

`data/raw_posts.csv`

You can also point it at any compatible CSV with `--input`.

Required columns:
- `user_id`
- `session_id`
- `feed_type` (`for_you` or `following`)
- `position`
- `text`

Optional columns:
- `post_id`
- `author_handle`
- `collected_at`

## Quick start
Create and activate a virtual environment in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the pipeline:

```powershell
python .\run_pipeline.py
```

Artifacts will be written to `outputs/` by default.

## Useful options
```powershell
python .\run_pipeline.py --input data/raw_posts.csv --output-dir outputs --chunk-size 10 --topic-counts 2,3,4 --workers 1 --no-below 1 --no-above 0.8 --coverage-threshold 0.05 --topn 10
```

## Outputs
Each run writes a folder containing:

- `lda_model.gensim`: trained LDA model
- `lda_dictionary.gensim`: gensim dictionary used for bag-of-words conversion
- `all_document_topics.csv`: topic distribution for every grouped document
- `train_document_topics.csv`: topic distribution for train documents
- `dev_document_topics.csv`: topic distribution for dev documents, if any dev sessions exist
- `test_document_topics.csv`: topic distribution for test documents, if any test sessions exist
- `feed_topics.csv`: aggregated topic distribution for each `(user_id, session_id, feed_type)`
- `feed_comparisons.csv`: paired `for_you` vs `following` comparison metrics per session
- `topics.json`: top words for each discovered topic
- `run_summary.json`: run metadata including document counts, selected topic count, coherence scores, and dictionary size

## Notes
- The pipeline uses `gensim` stopwords during preprocessing.
- Document topic vectors are aggregated to the feed level using token-count weighting.
- Coverage is the number of topics with probability at least `--coverage-threshold`.
- Model selection currently evaluates candidate topic counts with `u_mass` coherence and picks the best score.
- `--workers 1` is the safest default on Windows.
