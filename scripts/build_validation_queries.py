#!/usr/bin/env python3
"""Build the held-out 4,000-query validation set from the saved item split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-gold", type=Path, default=ROOT / "data/train_gold.json")
    parser.add_argument(
        "--split",
        type=Path,
        default=ROOT / "checkpoints/artifacts/split_ids.json",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "processed_data/val_candidates_late_interaction_top100.json",
    )
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "val_data")
    parser.add_argument("--expected-count", type=int, default=4000)
    parser.add_argument(
        "--skip-candidate-validation",
        action="store_true",
        help="Create the split before validation candidates have been generated.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_gold = json.loads(args.train_gold.read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    candidates_obj = None
    if not args.skip_candidate_validation:
        candidates_obj = json.loads(args.candidates.read_text(encoding="utf-8"))

    if not isinstance(train_gold, list):
        raise ValueError(f"Expected a JSON list in {args.train_gold}")
    val_ids = split.get("val_query_ids")
    candidates = candidates_obj.get("candidates") if candidates_obj is not None else None
    if not isinstance(val_ids, list) or (
        not args.skip_candidate_validation and not isinstance(candidates, dict)
    ):
        raise ValueError("Split or candidate file has an unexpected schema")
    val_id_set = set(val_ids)
    if len(val_id_set) != len(val_ids):
        raise ValueError(f"Duplicate validation query IDs in {args.split}")

    rows = [
        {"query_id": str(record["query_id"]), "reviews": record["reviews"]}
        for record in train_gold
        if str(record["query_id"]) in val_id_set
    ]
    row_ids = [record["query_id"] for record in rows]
    if len(row_ids) != len(val_ids) or set(row_ids) != val_id_set:
        raise ValueError(
            "Saved validation IDs do not match train_gold rows "
            f"(split={len(val_ids)}, found={len(row_ids)})"
        )
    if len(rows) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} validation rows, got {len(rows)}")

    if candidates is not None:
        missing_candidates = val_id_set - candidates.keys()
        if missing_candidates:
            raise ValueError(
                f"Missing {len(missing_candidates)} validation IDs in the candidate file "
                f"(sample: {sorted(missing_candidates)[:5]})"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    query_path = args.out_dir / "validation_queries.json"
    if query_path.exists():
        raise FileExistsError(f"Refusing to overwrite {query_path}")
    query_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    catalog_link = args.out_dir / "catalog.json"
    if catalog_link.exists() or catalog_link.is_symlink():
        if not catalog_link.is_file() or catalog_link.resolve() != args.catalog.resolve():
            raise FileExistsError(f"Refusing to replace existing {catalog_link}")
    else:
        try:
            relative_catalog = os.path.relpath(args.catalog.resolve(), args.out_dir.resolve())
            catalog_link.symlink_to(relative_catalog)
        except OSError:
            import shutil

            shutil.copy2(args.catalog, catalog_link)

    if candidates_obj is not None:
        print(f"Validation candidate aggregation: {candidates_obj.get('agg_mode')}")
    print(f"Wrote {len(rows):,} rows to {query_path}")
    print(f"Catalog linked at {catalog_link}")


if __name__ == "__main__":
    main()
