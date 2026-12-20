#!/usr/bin/env python3
"""Merge Cross-Encoder shards (.npz/.npz.bin, resume .jsonl, .csv) and backfill
any missing test queries from Stage-1 rankings to produce a full, validated
submission CSV (and optional canonical merged CE logits .npz + JSON manifest).

Dependencies: Python stdlib + numpy only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ITEM_RE = re.compile(r"^I\d{5}$")
SUB_COLS = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]


def fmt_item(x: Any) -> str:
    """Normalize an item ID (int, numeric str, or 'I00000') to 'Ixxxxx'."""
    if isinstance(x, (int, np.integer)):
        idx = int(x)
    elif isinstance(x, str):
        s = x.strip()
        if ITEM_RE.fullmatch(s):
            return s
        if s.startswith("I") and s[1:].isdigit():
            idx = int(s[1:])
        elif s.isdigit():
            idx = int(s)
        else:
            raise ValueError(f"Unrecognized item_id format: {x!r}")
    else:
        raise ValueError(f"Unsupported item_id type: {type(x).__name__} ({x!r})")
    if not (0 <= idx < 100000):
        raise ValueError(f"item_id index out of 5-digit range: {idx}")
    return f"I{idx:05d}"


def parse_item_int(x: Any) -> int:
    return int(fmt_item(x)[1:])


def stable_logsumexp(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """Overflow-safe float64 logsumexp using pure NumPy."""
    a = np.asarray(arr, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis=axis)


def aggregate_logits(
    logits: np.ndarray,
    agg: str,
    temp: float = 1.0,
    clamp_c: float = 4.0,
) -> np.ndarray:
    """Aggregate (n_reviews, n_cands) CE logits -> (n_cands,) float64 scores."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty logits (n_rev, n_cand), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite (NaN/Inf) values found in CE logits")

    if agg == "raw_lse":
        return stable_logsumexp(x, axis=0)
    if agg == "temp_lse":
        if temp <= 0:
            raise ValueError(f"--temp must be > 0, got {temp}")
        return stable_logsumexp(x / temp, axis=0)
    if agg == "clip_lse":
        return stable_logsumexp(np.clip(x, -clamp_c, clamp_c), axis=0)
    if agg == "tanh_lse":
        return stable_logsumexp(clamp_c * np.tanh(x / clamp_c), axis=0)
    if agg == "mean":
        return x.mean(axis=0)
    if agg == "max":
        return x.max(axis=0)
    raise ValueError(f"Unknown --agg mode: {agg!r}")


def rank_top10_from_logits(
    cands: np.ndarray,
    logits: np.ndarray,
    agg: str,
    temp: float,
    clamp_c: float,
) -> list[str]:
    scores = aggregate_logits(logits, agg=agg, temp=temp, clamp_c=clamp_c)
    if scores.shape[0] != len(cands):
        raise ValueError(f"Mismatch: {scores.shape[0]} scores vs {len(cands)} candidates")
    order = np.argsort(-scores, kind="stable")
    out: list[str] = []
    seen: set[str] = set()
    for pos in order:
        item = fmt_item(int(cands[pos]))
        if item not in seen:
            seen.add(item)
            out.append(item)
            if len(out) == 10:
                break
    if len(out) != 10:
        raise ValueError(f"Only {len(out)} unique candidates available to select top-10")
    return out


def dedup_top10(items: list[str], source_label: str, qid: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        s = fmt_item(x)
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) == 10:
                break
    if len(out) != 10:
        raise ValueError(f"{source_label} query {qid}: fewer than 10 unique items ({len(out)})")
    return out


def load_ce_npz(path: str) -> dict[str, dict[str, Any]]:
    """Load CSR-packed CE logits .npz (supports .npz.bin via binary handle)."""
    records: dict[str, dict[str, Any]] = {}
    with open(path, "rb") as fh:
        with np.load(fh, allow_pickle=False) as z:
            required = {
                "query_ids",
                "rev_counts",
                "orig_rev_idxs",
                "cand_offsets",
                "cand_flat",
                "logit_offsets",
                "logit_flat",
            }
            missing = required - set(z.files)
            if missing:
                raise KeyError(f"{path}: missing keys {sorted(missing)}; found {z.files}")
            qids = z["query_ids"]
            rev_counts = z["rev_counts"]
            orig_rev_idxs = z["orig_rev_idxs"]
            cand_offsets = z["cand_offsets"]
            cand_flat = z["cand_flat"]
            logit_offsets = z["logit_offsets"]
            logit_flat = z["logit_flat"]

    n = len(qids)
    rev_cursor = 0
    for i in range(n):
        qid = str(qids[i])
        n_rev = int(rev_counts[i])
        c0, c1 = int(cand_offsets[i]), int(cand_offsets[i + 1])
        l0, l1 = int(logit_offsets[i]), int(logit_offsets[i + 1])
        n_cand = c1 - c0
        if l1 - l0 != n_rev * n_cand:
            raise ValueError(
                f"{path} {qid}: logit span {l1 - l0} != n_rev({n_rev}) * n_cand({n_cand})"
            )
        cands = np.asarray(cand_flat[c0:c1], dtype=np.int32)
        logits = np.asarray(logit_flat[l0:l1], dtype=np.float32).reshape(n_rev, n_cand)
        rev_idxs = np.asarray(orig_rev_idxs[rev_cursor : rev_cursor + n_rev], dtype=np.int32)
        rev_cursor += n_rev
        if not np.all(np.isfinite(logits)):
            raise ValueError(f"{path} {qid}: non-finite logits detected")
        if qid in records:
            raise ValueError(f"{path}: duplicate query_id {qid}")
        records[qid] = {
            "cands": cands,
            "logits": logits,
            "orig_rev_idxs": rev_idxs,
            "source": path,
        }
    return records


def load_ce_jsonl(path: str) -> tuple[dict[str, dict[str, Any]], int]:
    """Load resume JSONL lines ({query_id, preds, cands, logits}).
    Skips a truncated/corrupt line (e.g. if killed mid-write) and returns skip count.
    """
    records: dict[str, dict[str, Any]] = {}
    bad_lines = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                print(f"[WARN] {path}:{line_no} skipped invalid JSON ({exc})", file=sys.stderr)
                bad_lines += 1
                continue
            if not {"query_id", "cands", "logits"}.issubset(obj.keys()):
                print(
                    f"[WARN] {path}:{line_no} skipped missing keys (found {sorted(obj.keys())})",
                    file=sys.stderr,
                )
                bad_lines += 1
                continue
            qid = str(obj["query_id"])
            cands = np.array([parse_item_int(c) for c in obj["cands"]], dtype=np.int32)
            logits = np.asarray(obj["logits"], dtype=np.float32)
            if logits.ndim != 2 or logits.shape[1] != len(cands):
                print(
                    f"[WARN] {path}:{line_no} {qid} skipped shape mismatch "
                    f"logits={logits.shape} vs cands={len(cands)}",
                    file=sys.stderr,
                )
                bad_lines += 1
                continue
            if not np.all(np.isfinite(logits)):
                print(f"[WARN] {path}:{line_no} {qid} skipped non-finite logits", file=sys.stderr)
                bad_lines += 1
                continue
            records[qid] = {
                "cands": cands,
                "logits": logits,
                "orig_rev_idxs": np.arange(logits.shape[0], dtype=np.int32),
                "source": path,
            }
    return records, bad_lines


def load_sub_csv(path: str) -> tuple[list[str], dict[str, list[str]]]:
    """Load a submission CSV into (ordered_qids, {qid: [Ixxxxx x10]})."""
    order: list[str] = []
    mapping: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != SUB_COLS:
            raise ValueError(f"{path}: expected columns {SUB_COLS}, got {reader.fieldnames}")
        for row_no, row in enumerate(reader, start=2):
            qid = str(row["query_id"]).strip()
            if not qid:
                raise ValueError(f"{path}:{row_no}: empty query_id")
            if qid in mapping:
                raise ValueError(f"{path}:{row_no}: duplicate query_id {qid}")
            raw_items = [row[f"item_id_{i}"] for i in range(1, 11)]
            items = dedup_top10(raw_items, path, qid)
            order.append(qid)
            mapping[qid] = items
    return order, mapping


def load_cands_json(path: str) -> dict[str, list[str]]:
    """Load the project candidate artifact, optionally wrapped with metadata."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and isinstance(data.get("candidates"), dict):
        data = data["candidates"]
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a query_id-to-candidates object")

    out: dict[str, list[str]] = {}
    items_iter = data.items()
    for qid, cand_list in items_iter:
        if not isinstance(cand_list, list):
            raise ValueError(f"{path} {qid}: candidates must be a list")
        parsed = []
        for c in cand_list:
            parsed.append(c)
        out[str(qid)] = dedup_top10(parsed, path, str(qid))
    return out


def load_query_order(path: str) -> list[str]:
    """Load canonical query_id ordering from test_queries.json."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        return [str(k) for k in data.keys()]
    if isinstance(data, list):
        out = []
        for entry in data:
            if isinstance(entry, dict) and "query_id" in entry:
                out.append(str(entry["query_id"]))
            else:
                raise ValueError(f"{path}: list entry missing 'query_id': {type(entry).__name__}")
        return out
    raise ValueError(f"{path}: unsupported JSON root type {type(data).__name__}")


def load_catalog_ids(path: str) -> set[str]:
    """Load valid item_id set from catalog.json."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        return {fmt_item(k) for k in data.keys()}
    if isinstance(data, list):
        if data and isinstance(data[0], dict):
            return {fmt_item(row["item_id"]) for row in data}
        return {fmt_item(row) for row in data}
    raise ValueError(f"{path}: unsupported JSON root type {type(data).__name__}")


def save_merged_ce_npz(
    path: str,
    ce_records: dict[str, dict[str, Any]],
    ordered_qids: list[str],
) -> None:
    """Save merged CE raw logits in the exact CSR schema of the original .npz."""
    qids_out = [q for q in ordered_qids if q in ce_records]
    extra = sorted(set(ce_records.keys()) - set(qids_out))
    qids_out.extend(extra)

    rev_counts = np.empty(len(qids_out), dtype=np.int32)
    cand_offsets = np.zeros(len(qids_out) + 1, dtype=np.int64)
    logit_offsets = np.zeros(len(qids_out) + 1, dtype=np.int64)
    cand_chunks, logit_chunks, rev_chunks = [], [], []

    for i, qid in enumerate(qids_out):
        rec = ce_records[qid]
        cands = np.asarray(rec["cands"], dtype=np.int32)
        logits = np.asarray(rec["logits"], dtype=np.float32)
        revs = np.asarray(rec["orig_rev_idxs"], dtype=np.int32)
        n_rev = logits.shape[0]
        rev_counts[i] = n_rev
        cand_chunks.append(cands)
        logit_chunks.append(logits.reshape(-1))
        rev_chunks.append(revs)
        cand_offsets[i + 1] = cand_offsets[i] + len(cands)
        logit_offsets[i + 1] = logit_offsets[i] + logits.size

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        query_ids=np.array(qids_out),
        rev_counts=rev_counts,
        orig_rev_idxs=np.concatenate(rev_chunks) if rev_chunks else np.array([], dtype=np.int32),
        cand_offsets=cand_offsets,
        cand_flat=np.concatenate(cand_chunks) if cand_chunks else np.array([], dtype=np.int32),
        logit_offsets=logit_offsets,
        logit_flat=np.concatenate(logit_chunks) if logit_chunks else np.array([], dtype=np.float32),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ce-npz", nargs="*", default=[], help="CE logit .npz or .npz.bin files")
    p.add_argument("--ce-jsonl", nargs="*", default=[], help="CE resume .jsonl files")
    p.add_argument("--ce-csv", nargs="*", default=[], help="Completed CE shard .csv files")
    p.add_argument("--stage1-csv", default=None, help="Primary fallback CSV (e.g. submission_late_interaction.csv)")
    p.add_argument("--stage1-cands", default=None, help="Fallback candidate JSON (e.g. candidates_late_interaction_top100.json)")
    p.add_argument("--bi-csv", default=None, help="Secondary fallback CSV (e.g. submission_bi_encoder.csv)")
    p.add_argument("--test-queries", default=None, help="Canonical test_queries.json for exact query set/order")
    p.add_argument("--catalog", default=None, help="Optional catalog.json to validate all item_ids")
    p.add_argument(
        "--agg",
        choices=["raw_lse", "temp_lse", "clip_lse", "tanh_lse", "mean", "max"],
        default="raw_lse",
        help="Review aggregation over raw CE logits (default: raw_lse)",
    )
    p.add_argument("--temp", type=float, default=1.0, help="Temperature for --agg temp_lse")
    p.add_argument("--clamp-c", type=float, default=4.0, help="Clamp bound for clip_lse / tanh_lse")
    p.add_argument("--out-csv", default="submissions/midway_submission.csv")
    p.add_argument("--out-ce-npz", default=None, help="Optional path to save merged CE-only logits .npz")
    p.add_argument("--out-manifest", default=None, help="Optional path to save JSON provenance manifest")
    p.add_argument("--allow-partial", action="store_true", help="Allow missing queries instead of failing")
    args = p.parse_args()

    # 1. Load CE logits (.npz > .jsonl > .csv priority)
    ce_records: dict[str, dict[str, Any]] = {}
    ce_csv_preds: dict[str, tuple[list[str], str]] = {}
    overlaps: list[dict[str, Any]] = []
    bad_jsonl_lines: dict[str, int] = {}

    for path in args.ce_npz:
        recs = load_ce_npz(path)
        dup = 0
        for qid, rec in recs.items():
            if qid in ce_records:
                dup += 1
                continue
            ce_records[qid] = rec
        if dup:
            overlaps.append({"file": path, "skipped_already_loaded": dup})
        print(f"[CE NPZ]   {path}: loaded {len(recs)} (kept {len(recs) - dup}, dup {dup})")

    for path in args.ce_jsonl:
        recs, n_bad = load_ce_jsonl(path)
        bad_jsonl_lines[path] = n_bad
        dup = 0
        for qid, rec in recs.items():
            if qid in ce_records:
                dup += 1
                continue
            ce_records[qid] = rec
        if dup:
            overlaps.append({"file": path, "skipped_already_loaded": dup})
        print(
            f"[CE JSONL] {path}: loaded {len(recs)} "
            f"(kept {len(recs) - dup}, dup {dup}, bad_lines {n_bad})"
        )

    for path in args.ce_csv:
        _, mp = load_sub_csv(path)
        dup = 0
        for qid, items in mp.items():
            if qid in ce_records or qid in ce_csv_preds:
                dup += 1
                continue
            ce_csv_preds[qid] = (items, path)
        if dup:
            overlaps.append({"file": path, "skipped_already_loaded": dup})
        print(f"[CE CSV]   {path}: loaded {len(mp)} (kept {len(mp) - dup}, dup {dup})")

    # 2. Load Stage-1 fallbacks
    stage1_order: list[str] = []
    stage1_csv_map: dict[str, list[str]] = {}
    if args.stage1_csv:
        stage1_order, stage1_csv_map = load_sub_csv(args.stage1_csv)
        print(f"[Stage1]   {args.stage1_csv}: {len(stage1_csv_map)} queries")

    stage1_cands_map: dict[str, list[str]] = {}
    if args.stage1_cands:
        stage1_cands_map = load_cands_json(args.stage1_cands)
        print(f"[Stage1]   {args.stage1_cands}: {len(stage1_cands_map)} queries")

    bi_order: list[str] = []
    bi_csv_map: dict[str, list[str]] = {}
    if args.bi_csv:
        bi_order, bi_csv_map = load_sub_csv(args.bi_csv)
        print(f"[BiEnc]    {args.bi_csv}: {len(bi_csv_map)} queries")

    # 3. Determine canonical query order & expected universe
    if args.test_queries:
        canonical_qids = load_query_order(args.test_queries)
        if stage1_csv_map and set(canonical_qids) != set(stage1_csv_map.keys()):
            diff_a = len(set(canonical_qids) - set(stage1_csv_map.keys()))
            diff_b = len(set(stage1_csv_map.keys()) - set(canonical_qids))
            print(
                f"[WARN] test_queries vs stage1_csv ID diff: "
                f"{diff_a} only in test_queries, {diff_b} only in stage1_csv",
                file=sys.stderr,
            )
    elif stage1_order:
        canonical_qids = stage1_order
    elif bi_order:
        canonical_qids = bi_order
    elif stage1_cands_map:
        canonical_qids = sorted(stage1_cands_map.keys())
    else:
        canonical_qids = sorted(set(ce_records.keys()) | set(ce_csv_preds.keys()))
        if not args.allow_partial:
            raise RuntimeError(
                "No full-query reference (--test-queries / --stage1-csv / --stage1-cands / --bi-csv) "
                "provided. Pass one for a full submission, or pass --allow-partial for CE-only output."
            )

    if len(canonical_qids) != len(set(canonical_qids)):
        raise ValueError("Duplicate query_ids in canonical query ordering")

    catalog_ids = load_catalog_ids(args.catalog) if args.catalog else None
    if catalog_ids is not None:
        print(f"[Catalog]  {args.catalog}: {len(catalog_ids)} valid item_ids")

    # 4. Assemble final rows (strictly one model per query — never mix raw scales!)
    source_counts = {
        "ce_logits": 0,
        "ce_csv_only": 0,
        "stage1_colbert_csv": 0,
        "stage1_colbert_cands": 0,
        "stage1_bi_csv": 0,
    }
    by_file_counts: dict[str, int] = {}
    missing_qids: list[str] = []
    final_rows: list[list[str]] = []

    for qid in canonical_qids:
        if qid in ce_records:
            rec = ce_records[qid]
            preds = rank_top10_from_logits(
                rec["cands"], rec["logits"], agg=args.agg, temp=args.temp, clamp_c=args.clamp_c
            )
            bucket = "ce_logits"
            src_file = rec["source"]
        elif qid in ce_csv_preds:
            preds, src_file = ce_csv_preds[qid]
            bucket = "ce_csv_only"
        elif qid in stage1_csv_map:
            preds = stage1_csv_map[qid]
            bucket = "stage1_colbert_csv"
            src_file = args.stage1_csv
        elif qid in stage1_cands_map:
            preds = stage1_cands_map[qid]
            bucket = "stage1_colbert_cands"
            src_file = args.stage1_cands
        elif qid in bi_csv_map:
            preds = bi_csv_map[qid]
            bucket = "stage1_bi_csv"
            src_file = args.bi_csv
        else:
            missing_qids.append(qid)
            continue

        if catalog_ids is not None:
            bad = [x for x in preds if x not in catalog_ids]
            if bad:
                raise ValueError(f"{qid} ({src_file}): item_ids not in catalog: {bad}")

        source_counts[bucket] += 1
        by_file_counts[src_file] = by_file_counts.get(src_file, 0) + 1
        final_rows.append([qid] + preds)

    if missing_qids and not args.allow_partial:
        raise RuntimeError(
            f"{len(missing_qids)} queries uncovered (sample: {missing_qids[:10]}). "
            "Provide --stage1-csv / --stage1-cands / --bi-csv, or pass --allow-partial."
        )

    # 5. Final hard integrity checks before writing
    seen_q: set[str] = set()
    top1_items: list[str] = []
    top10_set: set[str] = set()
    for row in final_rows:
        assert len(row) == 11, f"Bad row width: {len(row)}"
        qid, items = row[0], row[1:]
        assert qid not in seen_q, f"Duplicate query_id: {qid}"
        seen_q.add(qid)
        assert len(set(items)) == 10, f"Duplicate item_id in {qid}: {items}"
        assert all(ITEM_RE.fullmatch(x) for x in items), f"Bad item format in {qid}: {items}"
        top1_items.append(items[0])
        top10_set.update(items)

    # 6. Write outputs
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(SUB_COLS)
        writer.writerows(final_rows)

    if args.out_ce_npz:
        save_merged_ce_npz(args.out_ce_npz, ce_records, canonical_qids)
        print(f"[SAVED]    Merged CE logits NPZ -> {args.out_ce_npz} ({len(ce_records)} queries)")

    manifest = {
        "out_csv": args.out_csv,
        "total_rows": len(final_rows),
        "expected_queries": len(canonical_qids),
        "missing_queries": len(missing_qids),
        "agg": args.agg,
        "temp": args.temp if args.agg == "temp_lse" else None,
        "clamp_c": args.clamp_c if args.agg in ("clip_lse", "tanh_lse") else None,
        "source_counts": source_counts,
        "by_file_counts": by_file_counts,
        "overlaps_skipped": overlaps,
        "bad_jsonl_lines": bad_jsonl_lines,
        "unique_top1": len(set(top1_items)),
        "unique_in_top10": len(top10_set),
    }

    if args.out_manifest:
        Path(args.out_manifest).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_manifest, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        print(f"[SAVED]    Manifest -> {args.out_manifest}")

    print(f"\n[DONE]     {args.out_csv}: {len(final_rows)} rows written (missing: {len(missing_qids)})")
    print(f"           CE coverage: {source_counts['ce_logits'] + source_counts['ce_csv_only']} / {len(canonical_qids)} "
          f"({(source_counts['ce_logits'] + source_counts['ce_csv_only']) / max(1, len(canonical_qids)):.2%})")
    print(f"           Source breakdown: {source_counts}")
    print(f"           Unique top-1: {manifest['unique_top1']} | Unique in top-10: {manifest['unique_in_top10']}")


if __name__ == "__main__":
    main()


# python build_final_submission.py \
#   --ce-npz \
#     processed_data/ce_test_0_12730_logits.npz \
#     processed_data/ce_test_15098_16842_logits.npz \
#     processed_data/ce_test_18058_19858_logits.npz \
#   --ce-jsonl \
#     ce_resume_cross_encoder_12730_15098.jsonl \
#     ce_resume_cross_encoder_16842_18058.jsonl \
#   --test-queries data/test_queries.json \
#   --catalog data/catalog.json \
#   --out-csv submissions/midway_submission.csv \
#   --out-ce-npz processed_data/ce_test_merged_logits.npz \
#   --out-manifest submissions/midway_submission.manifest.json