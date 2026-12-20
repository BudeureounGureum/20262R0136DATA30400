#!/usr/bin/env python3
"""Apply saved credibility/category fold models to merged test CE scores."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from build_cross_encoder_submission import load_ce_npz


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("category_only", "credibility_only", "category_credibility")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="category_credibility")
    parser.add_argument(
        "--ce-npz", type=Path, default=ROOT / "processed_data/ce_test_merged_logits.npz"
    )
    parser.add_argument("--queries", type=Path, default=ROOT / "data/test_queries.json")
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    parser.add_argument(
        "--category-features",
        type=Path,
        default=ROOT / "processed_data/cat_guesser/cat_features_test.npz",
    )
    parser.add_argument("--models-dir", type=Path, default=ROOT / "processed_data/credibility")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submissions")
    return parser


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_queries(path: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    rows = _read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}")
    query_ids = [str(row["query_id"]) for row in rows]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError(f"Duplicate query IDs in {path}")
    return rows, {
        str(row["query_id"]): row.get("reviews", [])
        for row in rows
    }


def _build_credibility_features(
    query_ids: list[str],
    queries: dict[str, list[dict[str, Any]]],
    records: dict[str, dict[str, Any]],
) -> np.ndarray:
    n_reviews = records[query_ids[0]]["logits"].shape[0]
    result = np.zeros((len(query_ids), n_reviews, 9), dtype=np.float32)
    for row_i, query_id in enumerate(query_ids):
        record = records[query_id]
        reviews = queries[query_id]
        logits = record["logits"]
        if logits.shape[0] != n_reviews or len(record["orig_rev_idxs"]) != n_reviews:
            raise ValueError(f"{query_id}: inconsistent review count in CE logits")
        for review_i, original_index in enumerate(record["orig_rev_idxs"]):
            if original_index < 0 or original_index >= len(reviews):
                raise ValueError(
                    f"{query_id}: review index {original_index} outside {len(reviews)} reviews"
                )
            review = reviews[int(original_index)]
            verified = 1.0 if bool(review.get("verified_purchase", False)) else 0.0
            helpful = max(float(review.get("helpful_vote", 0) or 0), 0.0)
            rating = review.get("rating")
            text = str(review.get("text", "") or "")
            result[row_i, review_i, 0] = verified
            result[row_i, review_i, 1] = np.log1p(helpful)
            if rating is not None and not (
                isinstance(rating, float) and np.isnan(rating)
            ):
                rating_index = int(round(max(1.0, min(5.0, float(rating)))))
                result[row_i, review_i, rating_index + 1] = 1.0
            result[row_i, review_i, 7] = np.log1p(len(text))
            result[row_i, review_i, 8] = float(logits[review_i].std())
    return result


def _load_category_features(
    path: Path,
    query_ids: list[str],
    candidates: dict[str, list[str]],
) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        feature_qids = archive["query_ids"].astype(str).tolist()
        feature_candidates = archive["candidate_ids"].astype(str)
        feature_values = archive["features"].astype(np.float32)
    if len(feature_qids) != len(set(feature_qids)):
        raise ValueError(f"Duplicate query IDs in {path}")
    by_query = {query_id: row for row, query_id in enumerate(feature_qids)}
    output = np.empty((len(query_ids), len(candidates[query_ids[0]]), 22), dtype=np.float32)
    for row_i, query_id in enumerate(query_ids):
        source_row = by_query.get(query_id)
        if source_row is None:
            raise KeyError(f"{path}: missing query {query_id}")
        if feature_candidates[source_row].tolist() != candidates[query_id]:
            raise ValueError(f"{path}: candidate order mismatch for {query_id}")
        raw = feature_values[source_row]
        if raw.shape[1] != 20:
            raise ValueError(f"{path}: expected 20 category features, got {raw.shape[1]}")
        keep = list(range(16)) + [17, 19]
        base = raw[:, keep]
        confidence = 1.0 - raw[:, 16:17]
        gated = np.concatenate(
            (
                raw[:, 13:14] * confidence,
                raw[:, 14:15] * confidence,
                raw[:, 15:16] * confidence,
                raw[:, 10:11] * confidence,
            ),
            axis=-1,
        )
        output[row_i] = np.concatenate((base, gated), axis=-1)
    return output


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    maximum = values.max(axis=axis, keepdims=True)
    return np.squeeze(
        maximum + np.log(np.exp(values - maximum).sum(axis=axis, keepdims=True)),
        axis=axis,
    )


def _score_fold(
    logits: np.ndarray,
    credibility: np.ndarray | None,
    category: np.ndarray | None,
    model: dict[str, Any],
    bundle: dict[str, Any],
) -> np.ndarray:
    x = logits
    clamp_mode = bundle["clamp_mode"]
    if clamp_mode == "fixed4":
        x = 4.0 * np.tanh(x / 4.0)
    elif clamp_mode == "learnable":
        cap = float(model["c_cap"])
        x = cap * np.tanh(x / cap)

    n_queries, n_reviews, _ = x.shape
    if bundle["use_credibility"]:
        cont_cols = model["cred_cont_cols"]
        mean = np.asarray(model["cred_mean"], dtype=np.float32)
        std = np.asarray(model["cred_std"], dtype=np.float32)
        cred = credibility.copy()
        cred[:, :, cont_cols] = np.clip(
            (cred[:, :, cont_cols] - mean) / std, -8.0, 8.0
        )
        weights_logits = cred @ np.asarray(model["w_cred"], dtype=np.float32)
        log_pi = weights_logits - _logsumexp(weights_logits, axis=1)[:, None]
        pi = np.exp(log_pi)
    else:
        log_pi = np.full(
            (n_queries, n_reviews), -np.log(n_reviews), dtype=np.float32
        )
        pi = np.full(
            (n_queries, n_reviews), 1.0 / n_reviews, dtype=np.float32
        )

    tau = float(model["tau"])
    s_lse = tau * _logsumexp(x / tau + log_pi[:, :, None], axis=1)
    s_mean = (pi[:, :, None] * x).sum(axis=1)
    scores = float(model["a_lse"]) * s_lse + float(model["a_mean"]) * s_mean

    if bundle["use_category"]:
        mean = np.asarray(model["cat_mean"], dtype=np.float32)
        std = np.asarray(model["cat_std"], dtype=np.float32)
        cat = np.clip((category - mean) / std, -8.0, 8.0)
        scores += cat @ np.asarray(model["w_cat"], dtype=np.float32)
    return scores


def main() -> None:
    args = build_parser().parse_args()
    model_path = args.models_dir / f"fold_models_{args.variant}.json"
    bundle = _read_json(model_path)
    if bundle.get("schema_version") != 1 or bundle.get("variant") != args.variant:
        raise ValueError(f"Unsupported or mismatched model bundle: {model_path}")

    query_rows, query_map = _load_queries(args.queries)
    query_ids = [str(row["query_id"]) for row in query_rows]
    catalog_rows = _read_json(args.catalog)
    if not isinstance(catalog_rows, list):
        raise ValueError(f"Expected a catalog list in {args.catalog}")
    catalog_ids = [str(row["item_id"]) for row in catalog_rows]
    if len(catalog_ids) != len(set(catalog_ids)):
        raise ValueError(f"Duplicate item IDs in {args.catalog}")

    records = load_ce_npz(str(args.ce_npz))
    missing = set(query_ids) - records.keys()
    extra = records.keys() - set(query_ids)
    if missing or extra:
        raise ValueError(
            f"Cross-Encoder query IDs differ from input queries "
            f"(missing={len(missing)}, extra={len(extra)})"
        )

    candidates: dict[str, list[str]] = {}
    logits = []
    for query_id in query_ids:
        record = records[query_id]
        indices = np.asarray(record["cands"], dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= len(catalog_ids)):
            raise ValueError(f"{query_id}: candidate catalog index is out of range")
        candidate_ids = [catalog_ids[int(index)] for index in indices]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"{query_id}: duplicate Cross-Encoder candidates")
        candidates[query_id] = candidate_ids
        logits.append(record["logits"])
    logits_array = np.stack(logits).astype(np.float32)
    credibility = None
    if bundle["use_credibility"]:
        credibility = _build_credibility_features(query_ids, query_map, records)

    category = None
    if bundle["use_category"]:
        category = _load_category_features(
            args.category_features, query_ids, candidates
        )

    accumulated_log_probs = np.zeros(
        (len(query_ids), logits_array.shape[2]), dtype=np.float64
    )
    fold_models = bundle["fold_models"]
    if not fold_models:
        raise ValueError(f"No fold models in {model_path}")
    for fold_model in fold_models:
        scores = _score_fold(
            logits_array, credibility, category, fold_model, bundle
        )
        accumulated_log_probs += scores - _logsumexp(scores, axis=1)[:, None]
    final_scores = accumulated_log_probs / len(fold_models)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / f"2026952442_final_{args.variant}.csv"
    fields = ["query_id", *(f"item_id_{i}" for i in range(1, 11))]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row_i, query_id in enumerate(query_ids):
            order = np.argsort(-final_scores[row_i], kind="stable")[:10]
            items = [candidates[query_id][int(i)] for i in order]
            if len(set(items)) != 10 or not set(items) <= set(catalog_ids):
                raise ValueError(f"{query_id}: invalid final top-10")
            writer.writerow(
                {"query_id": query_id}
                | {f"item_id_{i}": item for i, item in enumerate(items, start=1)}
            )

    manifest = {
        "variant": args.variant,
        "n_queries": len(query_ids),
        "n_candidates": int(logits_array.shape[2]),
        "n_folds": len(fold_models),
        "ce_logits": str(args.ce_npz),
        "queries": str(args.queries),
        "catalog": str(args.catalog),
        "model_bundle": str(model_path),
        "category_features": str(args.category_features) if bundle["use_category"] else None,
        "output": str(output_path),
        "validation_metrics": bundle["validation_metrics"],
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(query_ids):,} predictions to {output_path}")
    print(f"Recorded model provenance in {manifest_path}")


if __name__ == "__main__":
    main()
