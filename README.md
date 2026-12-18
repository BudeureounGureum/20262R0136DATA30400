# Review-to-product matching baselines

This repository contains the reproducible random and lexical retrieval
baselines. Product documents use cleaned `title`, `store`, `features`, and
`description` values only. A query is formed from only the `text` field of its
five reviews; rating, helpful-vote, timestamp, and purchase metadata are not
retrieval inputs.

## Data

The provided files are required under `data/`:

- `data/catalog.json`
- `data/train_gold.json`
- `data/test_queries.json`
- `data/category_taxonomy.txt`

The retrieval submissions use the catalog and test queries. Methods are
compared using a seeded 20% query-level holdout from
`data/train_gold.json`; no test labels are used.

## Repository layout

- `data/`: provided datasets
- `notebooks/`: data exploration, random baseline, and lexical baseline runner
- `scripts/`: reusable baseline implementation and shell entry point
- `submissions/`: generated Kaggle CSVs and validation metrics

## Run

```bash
python3 -m pip install -r requirements.txt
./scripts/run_baselines.sh
```

The shell script runs the random, BM25, and TF-IDF cosine submissions with
seed 42. It saves three Kaggle-format files under `submissions/`:
`submission_random.csv`, `submission_bm25.csv`, and
`submission_tfidf_cosine.csv`. It also saves `submissions/baseline_validation.json` with
held-out Recall@1 and Recall@10 for BM25, TF-IDF cosine, and their optional
hybrid. The hybrid uses reciprocal-rank fusion, avoiding direct comparison of
BM25 and cosine score scales. Run `python3 scripts/run_baselines.py --mode hybrid`
to generate a hybrid test submission. `baseline_validation.json` reports
Recall@1 and Recall@10 for comparing the lexical methods.

The first lexical run builds a token-to-product inverted index with CSC
postings for both BM25 and TF-IDF. The index is cached under
`processed_data/` and reused when the catalog and retrieval settings match;
otherwise a fresh fingerprinted index is built from the catalog. Use
`--index-dir` to choose a different cache location.

To run a single method:

```bash
python3 scripts/run_baselines.py --mode bm25
python3 scripts/run_baselines.py --mode tfidf_cosine
python3 scripts/run_baselines.py --mode hybrid
python3 scripts/run_baselines.py --mode random
```

The supplied `notebooks/dummy_baseline.ipynb` is the original random baseline
example.

## Data exploration

Run `notebooks/data_exploration.ipynb` from the repository root or
`notebooks/`. The notebook loads only `catalog.json` and `train_gold.json`;
it does not read `test_queries.json`. Prompt lengths, carrier/store-name and
color mentions, review timestamps, temporal language, metadata coverage, and
review characteristics are explored using the catalog and training data.
Catalog item-ID mentions are also checked in training reviews and compared
with their known target IDs.

WordPiece statistics use `google/electra-base-discriminator` with uncased
tokenization (`do_lower_case=True`, vocabulary size 30,522). They include the
title/store header, features and description separately and together, the full
item string, and individual training review texts. Each reports the mean,
p50/p90/p95/p99, and maximum. The tokenizer adds no special tokens and
disables truncation, so long text is counted beyond 512 tokens. The first run
downloads the tokenizer files from the Hugging Face model repository.

| Text | p50 | p90 | p95 | p99 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Title \| Store | 36 | 52 | 56 | 64 | 155 |
| Features | 160 | 336 | 385 | 486 | 1,625 |
| Description | 42 | 268 | 346 | 462 | 4,169 |
| Features + Description | 240 | 487 | 589 | 790 | 4,269 |
| Full item string | 280 | 530 | 633 | 838 | 4,297 |
| Individual training review | 61 | 196 | 276 | 508 | 4,025 |

`notebooks/run_baselines.ipynb` is a notebook front end for the same reusable
implementation; the shell script is convenient for running it non-interactively.
