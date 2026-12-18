#!/usr/bin/env python3
"""Reproducible random, BM25, TF-IDF cosine, and hybrid retrieval baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 10
METHODS = ("bm25", "tfidf_cosine", "hybrid")
PRODUCT_FIELDS = ("title", "store", "features", "description")
HTML_TAG = re.compile(r"<[^>]*>")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = html.unescape(HTML_TAG.sub(" ", str(value)))
    return re.sub(r"\s+", " ", text).strip()


def product_document(product: dict[str, Any]) -> str:
    """Clean and join only the four catalog text fields used for retrieval."""
    return " ".join(
        text
        for field in PRODUCT_FIELDS
        if (text := clean_text(product.get(field)))
    )


def query_document(instance: dict[str, Any]) -> str:
    """Join only review text; ratings and other review metadata are excluded."""
    reviews = instance.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != 5:
        raise ValueError(f"{instance.get('query_id')!r} must have five reviews")
    if any(not isinstance(review, dict) for review in reviews):
        raise ValueError(f"{instance.get('query_id')!r} has an invalid review")
    return " ".join(
        text
        for review in reviews
        if (text := clean_text(review.get("text")))
    )


class LexicalRetriever:
    """Rank products using cached CSC term-to-product postings."""

    INDEX_SCHEMA_VERSION = 1

    def __init__(
        self,
        catalog: list[dict[str, Any]],
        min_df: int | float = 2,
        max_df: int | float = 0.85,
        ngram_range: tuple[int, int] = (1, 2),
        k1: float = 1.5,
        b: float = 0.75,
        rrf_constant: int = 60,
        index_dir: Path | None = None,
    ) -> None:
        if not catalog:
            raise ValueError("Catalog must not be empty")
        self.item_ids = np.asarray([str(item["item_id"]) for item in catalog])
        if len(set(self.item_ids.tolist())) != len(self.item_ids):
            raise ValueError("Catalog item_id values must be unique")
        documents = [product_document(item) for item in catalog]
        options = dict(
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words="english",
            dtype=np.float32,
        )
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and b between 0 and 1")
        self.k1, self.b, self.rrf_constant = k1, b, rrf_constant

        fingerprint_config = {
            "schema_version": self.INDEX_SCHEMA_VERSION,
            "min_df": min_df,
            "max_df": max_df,
            "ngram_range": ngram_range,
            "stop_words": "english",
            "k1": k1,
            "b": b,
        }
        self.index_fingerprint = self._fingerprint(
            self.item_ids, documents, fingerprint_config
        )
        self.index_dir = (
            Path(index_dir) / self.index_fingerprint
            if index_dir is not None
            else None
        )
        if self.index_dir is not None and (
            self.index_dir / "manifest.json"
        ).is_file():
            self._load_index(options)
        else:
            self._build_index(documents, options)
            if self.index_dir is not None:
                self._save_index()
        self.id_order = np.argsort(self.item_ids, kind="stable")

    @staticmethod
    def _fingerprint(
        item_ids: np.ndarray,
        documents: list[str],
        config: dict[str, Any],
    ) -> str:
        digest = hashlib.sha256()
        config_bytes = json.dumps(
            config, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(config_bytes).to_bytes(8, "big"))
        digest.update(config_bytes)
        for item_id, document in zip(item_ids, documents, strict=True):
            for value in (str(item_id).encode("utf-8"), document.encode("utf-8")):
                digest.update(len(value).to_bytes(8, "big"))
                digest.update(value)
        return digest.hexdigest()

    def _build_index(
        self, documents: list[str], options: dict[str, Any]
    ) -> None:
        self.bm25_vectorizer = CountVectorizer(**options)
        counts = self.bm25_vectorizer.fit_transform(documents).tocsr()
        document_lengths = np.asarray(counts.sum(axis=1)).ravel()
        average_length = max(float(document_lengths.mean()), 1.0)
        document_frequency = np.bincount(
            counts.indices, minlength=counts.shape[1]
        )

        self.idf = np.log1p(
            (len(self.item_ids) - document_frequency + 0.5)
            / (document_frequency + 0.5)
        ).astype(np.float32)
        row_lengths = np.repeat(document_lengths, np.diff(counts.indptr))
        bm25 = counts.copy()
        bm25.data = (
            self.idf[counts.indices]
            * counts.data
            * (self.k1 + 1)
            / (
                counts.data
                + self.k1
                * (
                    1
                    - self.b
                    + self.b * row_lengths / average_length
                )
            )
        )

        self.tfidf_idf = (
            np.log((1 + len(self.item_ids)) / (1 + document_frequency)) + 1
        ).astype(np.float32)
        tfidf = counts.copy()
        tfidf.data = 1 + np.log(tfidf.data)
        tfidf.data *= self.tfidf_idf[tfidf.indices]
        tfidf = normalize(tfidf, norm="l2", axis=1, copy=False)

        self.bm25 = bm25.tocsc()
        self.tfidf = tfidf.tocsc()

    def _load_index(self, options: dict[str, Any]) -> None:
        assert self.index_dir is not None
        manifest_path = self.index_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") != self.INDEX_SCHEMA_VERSION
            or manifest.get("fingerprint") != self.index_fingerprint
        ):
            raise ValueError(f"Invalid lexical index manifest: {manifest_path}")

        vocabulary = json.loads(
            (self.index_dir / "vocabulary.json").read_text(encoding="utf-8")
        )
        if not isinstance(vocabulary, dict):
            raise ValueError(f"Invalid lexical vocabulary: {self.index_dir}")
        self.bm25_vectorizer = CountVectorizer(
            **options, vocabulary=vocabulary
        )
        self.idf = np.load(self.index_dir / "bm25_idf.npy", allow_pickle=False)
        self.tfidf_idf = np.load(
            self.index_dir / "tfidf_idf.npy", allow_pickle=False
        )
        self.bm25 = load_npz(self.index_dir / "bm25_postings.npz").tocsc()
        self.tfidf = load_npz(self.index_dir / "tfidf_postings.npz").tocsc()

        expected_shape = (len(self.item_ids), len(vocabulary))
        if (
            self.bm25.shape != expected_shape
            or self.tfidf.shape != expected_shape
            or self.idf.shape != (expected_shape[1],)
            or self.tfidf_idf.shape != (expected_shape[1],)
        ):
            raise ValueError(f"Lexical index dimensions do not match: {self.index_dir}")

    def _save_index(self) -> None:
        assert self.index_dir is not None
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with (self.index_dir / "vocabulary.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                self.bm25_vectorizer.vocabulary_,
                file,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        np.save(self.index_dir / "bm25_idf.npy", self.idf, allow_pickle=False)
        np.save(
            self.index_dir / "tfidf_idf.npy",
            self.tfidf_idf,
            allow_pickle=False,
        )
        save_npz(self.index_dir / "bm25_postings.npz", self.bm25)
        save_npz(self.index_dir / "tfidf_postings.npz", self.tfidf)
        manifest = {
            "schema_version": self.INDEX_SCHEMA_VERSION,
            "fingerprint": self.index_fingerprint,
        }
        (self.index_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    def _tfidf_queries(self, counts: Any) -> Any:
        queries = counts.copy()
        queries.data = 1 + np.log(queries.data)
        queries.data *= self.tfidf_idf[queries.indices]
        return normalize(queries, norm="l2", axis=1, copy=False).tocsr()

    def _rank_postings(
        self,
        queries: Any,
        postings: Any,
        k: int,
        fill: bool = True,
    ) -> list[list[int]]:
        results: list[list[int]] = []
        for row in range(queries.shape[0]):
            document_chunks = []
            contribution_chunks = []
            start, end = queries.indptr[row : row + 2]
            for term, query_weight in zip(
                queries.indices[start:end],
                queries.data[start:end],
                strict=True,
            ):
                posting_start, posting_end = postings.indptr[term : term + 2]
                document_indices = postings.indices[posting_start:posting_end]
                if len(document_indices):
                    document_chunks.append(document_indices)
                    contribution_chunks.append(
                        query_weight * postings.data[posting_start:posting_end]
                    )

            if document_chunks:
                document_indices = np.concatenate(document_chunks)
                contributions = np.concatenate(contribution_chunks)
                scores = np.bincount(
                    document_indices,
                    weights=contributions,
                    minlength=len(self.item_ids),
                )
                candidates = np.flatnonzero(scores > 0)
                if len(candidates) > k:
                    threshold = np.partition(scores[candidates], -k)[-k]
                    candidates = candidates[scores[candidates] >= threshold]
                order = np.lexsort(
                    (self.item_ids[candidates], -scores[candidates])
                )
                ranked = candidates[order[:k]].tolist()
            else:
                ranked = []
            if fill and len(ranked) < k:
                chosen = set(ranked)
                ranked.extend(
                    int(i) for i in self.id_order if int(i) not in chosen
                )
            results.append(ranked[:k])
        return results

    def rank_many(
        self,
        texts: list[str],
        method: str,
        k: int = TOP_K,
        batch_size: int = 64,
    ) -> list[list[str]]:
        if not 1 <= k <= len(self.item_ids):
            raise ValueError("k must be between 1 and the catalog size")
        if method not in METHODS:
            raise ValueError(f"Unknown retrieval method: {method}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        results: list[list[str]] = []
        candidate_k = min(len(self.item_ids), max(100, k))
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            query_counts = self.bm25_vectorizer.transform(batch).tocsr()
            if method in ("bm25", "hybrid"):
                bm25_rankings = self._rank_postings(
                    query_counts,
                    self.bm25,
                    candidate_k if method == "hybrid" else k,
                    fill=method != "hybrid",
                )
            if method in ("tfidf_cosine", "hybrid"):
                tfidf_queries = self._tfidf_queries(query_counts)
                cosine_rankings = self._rank_postings(
                    tfidf_queries,
                    self.tfidf,
                    candidate_k if method == "hybrid" else k,
                    fill=method != "hybrid",
                )

            for row in range(len(batch)):
                if method == "bm25":
                    indices = bm25_rankings[row]
                elif method == "tfidf_cosine":
                    indices = cosine_rankings[row]
                else:
                    fused: dict[int, float] = {}
                    for ranking in (bm25_rankings[row], cosine_rankings[row]):
                        for rank, index in enumerate(ranking, start=1):
                            fused[index] = fused.get(index, 0.0) + 1.0 / (
                                self.rrf_constant + rank
                            )
                    candidates = np.fromiter(fused, dtype=np.int64)
                    values = np.fromiter(fused.values(), dtype=np.float64)
                    order = np.lexsort((self.item_ids[candidates], -values))
                    indices = candidates[order[:k]].tolist()
                    if len(indices) < k:
                        chosen = set(indices)
                        indices.extend(
                            int(i) for i in self.id_order if int(i) not in chosen
                        )
                results.append([str(self.item_ids[i]) for i in indices[:k]])
        return results

    def rank(self, text: str, method: str, k: int = TOP_K) -> list[str]:
        return self.rank_many([text], method, k=k)[0]


def recall_at_k(
    instances: list[dict[str, Any]], retriever: LexicalRetriever, method: str
) -> dict[str, float | int]:
    if not instances:
        raise ValueError("Validation set must not be empty")
    query_texts = [query_document(instance) for instance in instances]
    rankings = retriever.rank_many(query_texts, method)
    hit1 = hit10 = 0
    for instance, ranked in zip(instances, rankings, strict=True):
        gold = str(instance["item_id"])
        hit1 += bool(ranked and ranked[0] == gold)
        hit10 += gold in ranked
    return {
        "n_queries": len(instances),
        "recall_at_1": hit1 / len(instances),
        "recall_at_10": hit10 / len(instances),
    }


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def write_submission(
    instances: list[dict[str, Any]],
    catalog_ids: list[str],
    ranked_items: Any,
    path: Path,
) -> None:
    fields = ["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)]
    catalog_set = set(catalog_ids)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for instance, predictions in zip(instances, ranked_items, strict=True):
            if len(predictions) != TOP_K or len(set(predictions)) != TOP_K:
                raise ValueError(f"{instance['query_id']} must have 10 distinct IDs")
            if not set(predictions) <= catalog_set:
                raise ValueError(f"{instance['query_id']} contains a non-catalog ID")
            writer.writerow(
                {"query_id": instance["query_id"]}
                | {f"item_id_{i}": item for i, item in enumerate(predictions, 1)}
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submissions")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "processed_data")
    parser.add_argument("--mode", choices=("all", "random", *METHODS), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    catalog = load_json(args.data_dir / "catalog.json")
    test = load_json(args.data_dir / "test_queries.json")
    catalog_ids = [str(item["item_id"]) for item in catalog]
    if len(catalog_ids) < TOP_K or len(set(catalog_ids)) != len(catalog_ids):
        raise ValueError("Catalog must contain at least 10 unique item IDs")
    if len({x["query_id"] for x in test}) != len(test):
        raise ValueError("Test query_id values must be unique")
    test_texts = [query_document(instance) for instance in test]

    methods = METHODS if args.mode == "all" else (
        () if args.mode == "random" else (args.mode,)
    )
    retriever = None
    if methods:
        train = load_json(args.data_dir / "train_gold.json")
        if not 0 < args.validation_fraction < 1 or len(train) < 2:
            raise ValueError("Invalid validation fraction or too few training queries")
        order = np.random.default_rng(args.seed).permutation(len(train))
        n_val = max(1, min(len(train) - 1, round(len(train) * args.validation_fraction)))
        validation = [train[int(i)] for i in np.sort(order[:n_val])]
        retriever = LexicalRetriever(catalog, index_dir=args.index_dir)
        metrics = {
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "split": "random query-level holdout from train_gold.json",
            "methods": {},
        }
        for method in methods:
            metrics["methods"][method] = recall_at_k(validation, retriever, method)
            result = metrics["methods"][method]
            print(
                f"Validation {method}: Recall@1={result['recall_at_1']:.4f}, "
                f"Recall@10={result['recall_at_10']:.4f} "
                f"(n={result['n_queries']})"
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "baseline_validation.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )

    outputs = (
        ("random", "bm25", "tfidf_cosine")
        if args.mode == "all"
        else (args.mode,)
    )
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for method in outputs:
        if method == "random":
            rankings = (rng.sample(catalog_ids, TOP_K) for _ in test)
        else:
            assert retriever is not None
            rankings = retriever.rank_many(test_texts, method)
        path = args.output_dir / f"submission_{method}.csv"
        write_submission(test, catalog_ids, rankings, path)
        print(f"Saved {len(test):,} predictions to {path}")


if __name__ == "__main__":
    main()
