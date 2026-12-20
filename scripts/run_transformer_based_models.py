#!/usr/bin/env python3
"""Generate predictions for one trained transformer-based model.

Supports checkpoints produced by train_transformer_based_models.ipynb:
  - bi_encoder       (google/electra-base-discriminator Siamese mean-pooled)
  - late_interaction (ColBERT: electra-base-discriminator + bias-free 768->128)
  - cross_encoder    (cross-encoder/qnli-electra-base, num_labels=1)

Strictly runs ONE model per invocation. Bi-Encoder and Late Interaction also
export top-K candidate pools (default K=50) as JSON under --cache-dir so the
Cross-Encoder can rerank them in a subsequent standalone invocation.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import html
import json
import os
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Must be set before PyTorch initializes CUDA contexts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 10

# Constants matching train_transformer_based_models.ipynb exactly
MAX_POSITION_LEN = 512
HEADER_CAP = 64
ITEM_MAX_CHUNKS = 3
REVIEW_MAX_CHUNKS = 2
CHUNK_OVERLAP_TOKENS = 64

COLBERT_DIM = 128
COLBERT_MAX_ITEM_TOKENS = 1024
COLBERT_MAX_REVIEW_TOKENS = 956

CE_REVIEW_FLOOR = 200
CE_ITEM_FLOOR = 309
CE_CLAMP_C = 4.0

MODEL_TYPES = ("bi_encoder", "late_interaction", "cross_encoder")
BI_AGG_MODES = ("max", "logsumexp", "cosine_mean", "rrf")
COL_AGG_MODES = ("max", "logsumexp", "mean", "item_to_review")
CE_AGG_MODES = ("sum", "clamped_sum", "mean", "logsumexp")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_NORM_LINE_RE = re.compile(r"[^a-z0-9]+")
_BOUNDARY_SPLIT_RE = re.compile(r"(?:\n+|[•▪●◦]+|(?<=[.!?])\s+)")


# ---------------------------------------------------------------------------
# Reproducibility & Runtime Helpers
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def resolve_device_and_precision(
    device_arg: str, precision_arg: str
) -> Tuple[torch.device, torch.dtype, bool]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    if device.type == "cpu":
        if precision_arg in ("fp16", "bf16"):
            print(f"NOTE: --precision {precision_arg} requested on CPU; using fp32.")
        return device, torch.float32, False

    if precision_arg == "auto":
        use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return device, (torch.bfloat16 if use_bf16 else torch.float16), True
    if precision_arg == "bf16":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("BF16 requested, but this GPU does not support native BF16.")
        return device, torch.bfloat16, True
    if precision_arg == "fp16":
        return device, torch.float16, True
    return device, torch.float32, False


def amp_ctx(device: torch.device, amp_dtype: torch.dtype, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def validate_model_name(model_name: str) -> str:
    cleaned = model_name.rstrip("/")
    if not cleaned or cleaned in (".", "..") or "/" in cleaned or "\\" in cleaned:
        raise ValueError(
            f"Invalid --model name {model_name!r}: pass a folder name inside checkpoints/ "
            "(no path separators)."
        )
    return cleaned


# ---------------------------------------------------------------------------
# Checkpoint Discovery & Metadata Resolution
# ---------------------------------------------------------------------------
def _has_weights(path: Path) -> bool:
    return (
        (path / "model.safetensors").is_file()
        or (path / "pytorch_model.bin").is_file()
    )


def _is_colbert_dir(path: Path) -> bool:
    return (
        (path / "colbert_config.json").is_file()
        and (path / "proj.pt").is_file()
        and (path / "encoder").is_dir()
        and _has_weights(path / "encoder")
    )


def _is_standard_model_dir(path: Path) -> bool:
    return (path / "config.json").is_file() and _has_weights(path)


def resolve_checkpoint_dir(
    checkpoints_dir: Path, model_name: str, ckpt_subdir: Optional[str] = None
) -> Path:
    base = checkpoints_dir / model_name
    if not base.is_dir():
        available = sorted(p.name for p in checkpoints_dir.iterdir() if p.is_dir()) if checkpoints_dir.is_dir() else []
        raise FileNotFoundError(
            f"Model folder not found: {base}\nAvailable folders in {checkpoints_dir}: {available}"
        )

    if ckpt_subdir:
        candidate = base / ckpt_subdir
        if not (_is_colbert_dir(candidate) or _is_standard_model_dir(candidate)):
            raise FileNotFoundError(f"No valid checkpoint weights found in {candidate}")
        return candidate

    # Prefer files placed directly inside checkpoints/<model_name>/
    if _is_colbert_dir(base) or _is_standard_model_dir(base):
        return base

    # Fallback if user extracted the notebook's nested checkpoints/<model_name>/best/ layout
    best = base / "best"
    if best.is_dir() and (_is_colbert_dir(best) or _is_standard_model_dir(best)):
        print(f"No weights directly in {base}; using nested best checkpoint: {best}")
        return best

    raise FileNotFoundError(
        f"No valid model checkpoint found in {base} (or {best}). Expected either:\n"
        "  - flat/cross-encoder: config.json + model.safetensors (or pytorch_model.bin)\n"
        "  - late_interaction:   colbert_config.json + proj.pt + encoder/{config.json,model.safetensors}"
    )


def detect_model_type(ckpt_dir: Path, override: str = "auto") -> str:
    if override != "auto":
        return override
    if _is_colbert_dir(ckpt_dir):
        return "late_interaction"
    cfg = AutoConfig.from_pretrained(str(ckpt_dir))
    archs = cfg.architectures or []
    if any("SequenceClassification" in a for a in archs):
        return "cross_encoder"
    return "bi_encoder"


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return None


def resolve_agg_modes(
    model_name: str,
    model_type: str,
    ckpt_dir: Path,
    checkpoints_dir: Path,
    agg_arg: str,
    export_agg_arg: str,
) -> Tuple[str, str, str]:
    """Returns (submission_agg_mode, export_agg_mode, source_description)."""
    search_dirs = [ckpt_dir]
    if ckpt_dir.parent != checkpoints_dir and ckpt_dir.parent.is_dir():
        search_dirs.append(ckpt_dir.parent)

    valid_modes = {
        "bi_encoder": BI_AGG_MODES,
        "late_interaction": COL_AGG_MODES,
        "cross_encoder": CE_AGG_MODES,
    }[model_type]

    default_mode = {
        "bi_encoder": "logsumexp",
        "late_interaction": "logsumexp",
        "cross_encoder": "logsumexp",
    }[model_type]

    resolved_sub = None
    resolved_src = "default"
    resolved_exp = None

    if model_type == "bi_encoder":
        local_s1 = [d / "stage1_val_candidates.json" for d in search_dirs]
        shared_s1 = [checkpoints_dir / "artifacts" / "stage1_val_candidates.json"] if model_name == "bi_encoder" else []
        for s1_p in [*local_s1, *shared_s1]:
            data = _load_json_if_exists(s1_p)
            if data:
                if resolved_sub is None and data.get("standalone_best_agg_r10") in valid_modes:
                    resolved_sub = data["standalone_best_agg_r10"]
                    resolved_src = str(s1_p)
                if resolved_exp is None and data.get("agg_mode") in valid_modes:
                    resolved_exp = data["agg_mode"]
        for d in search_dirs:
            meta = _load_json_if_exists(d / "train_meta.json")
            if meta:
                if resolved_sub is None and meta.get("val_subset_best_mode") in valid_modes:
                    resolved_sub = meta["val_subset_best_mode"]
                    resolved_src = str(d / "train_meta.json")
                if resolved_exp is None and meta.get("val_subset_stage1_best_mode_r50") in valid_modes:
                    resolved_exp = meta["val_subset_stage1_best_mode_r50"]

    elif model_type == "late_interaction":
        for d in search_dirs:
            fv = _load_json_if_exists(d / "full_val_metrics.json")
            if fv and fv.get("best_mode") in valid_modes:
                resolved_sub = fv["best_mode"]
                resolved_src = str(d / "full_val_metrics.json")
                break
        if resolved_sub is None:
            for d in search_dirs:
                cfg = _load_json_if_exists(d / "colbert_config.json")
                if cfg and cfg.get("val_subset_best_mode") in valid_modes:
                    resolved_sub = cfg["val_subset_best_mode"]
                    resolved_src = str(d / "colbert_config.json")
                    break

    elif model_type == "cross_encoder":
        for d in search_dirs:
            fv = _load_json_if_exists(d / "full_val_metrics.json")
            if fv and fv.get("best_mode") in valid_modes:
                resolved_sub = fv["best_mode"]
                resolved_src = str(d / "full_val_metrics.json")
                break
        if resolved_sub is None:
            for d in search_dirs:
                meta = _load_json_if_exists(d / "train_meta.json")
                if meta and meta.get("val_subset_best_agg") in valid_modes:
                    resolved_sub = meta["val_subset_best_agg"]
                    resolved_src = str(d / "train_meta.json")
                    break

    if agg_arg != "auto":
        if agg_arg not in valid_modes:
            raise ValueError(
                f"Invalid --agg-mode {agg_arg!r} for {model_type}. Choices: {valid_modes}"
            )
        sub_mode = agg_arg
        src = "cli"
    else:
        sub_mode = resolved_sub if resolved_sub is not None else default_mode
        src = resolved_src if resolved_sub is not None else "default"

    if export_agg_arg != "auto":
        if export_agg_arg not in valid_modes:
            raise ValueError(
                f"Invalid --export-agg-mode {export_agg_arg!r} for {model_type}. "
                f"Choices: {valid_modes}"
            )
        exp_mode = export_agg_arg
    else:
        exp_mode = resolved_exp if resolved_exp is not None else sub_mode

    return sub_mode, exp_mode, src


# ---------------------------------------------------------------------------
# Text Cleaning, Deduplication & Chunking
# ---------------------------------------------------------------------------
def clean_text_field(val: Any, keep_lines: bool = True) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        parts = [str(x) for x in val if x is not None and str(x).strip()]
        raw = "\n".join(parts)
    else:
        raw = str(val)
    raw = html.unescape(raw)
    raw = raw.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    raw = raw.replace("</li>", "\n").replace("</p>", "\n").replace("</div>", "\n")
    raw = _HTML_TAG_RE.sub(" ", raw)
    if keep_lines:
        lines = []
        for ln in raw.splitlines():
            ln = _MULTI_SPACE_RE.sub(" ", ln).strip()
            if ln:
                lines.append(ln)
        return "\n".join(lines)
    return _MULTI_SPACE_RE.sub(" ", raw.replace("\n", " ")).strip()


def _norm_key(line: str) -> str:
    return _NORM_LINE_RE.sub(" ", line.lower()).strip()


def dedup_features_and_description(features_raw: Any, desc_raw: Any) -> str:
    feat_txt = clean_text_field(features_raw, keep_lines=True)
    desc_txt = clean_text_field(desc_raw, keep_lines=True)
    seen = set()
    out_lines = []
    for ln in feat_txt.splitlines():
        k = _norm_key(ln)
        if k and k not in seen:
            seen.add(k)
            out_lines.append(ln)
    for ln in desc_txt.splitlines():
        k = _norm_key(ln)
        if k and k not in seen:
            seen.add(k)
            out_lines.append(ln)
    return "\n".join(out_lines)


def split_into_boundary_segments(text: str) -> List[str]:
    if not text:
        return []
    return [p.strip() for p in _BOUNDARY_SPLIT_RE.split(text) if p and p.strip()]


def tokenize_batch(tokenizer: Any, texts: List[str], batch_size: int = 2048) -> List[List[int]]:
    out: List[List[int]] = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        out.extend(enc["input_ids"])
    return out


def _build_chunks_clean(
    seg_id_lists: List[List[int]],
    budget: int,
    overlap_tokens: int,
    max_chunks: int,
    always_overlap: bool = False,
) -> List[Tuple[List[int], int]]:
    if budget <= 0 or not seg_id_lists:
        return []
    flat: List[int] = []
    seg_ends: List[int] = []
    for seg in seg_id_lists:
        if not seg:
            continue
        flat.extend(seg)
        seg_ends.append(len(flat))
    n = len(flat)
    if n == 0:
        return []
    chunks: List[Tuple[List[int], int]] = []
    seg_end_idx = 0
    pos = 0
    prev_end = 0
    while pos < n and len(chunks) < max_chunks:
        hard_end = min(n, pos + budget)
        if hard_end == n:
            end = n
            used_fallback = False
        else:
            snapped = None
            while seg_end_idx < len(seg_ends) and seg_ends[seg_end_idx] <= pos:
                seg_end_idx += 1
            j = seg_end_idx
            while j < len(seg_ends) and seg_ends[j] <= hard_end:
                snapped = seg_ends[j]
                j += 1
            if snapped is not None and (snapped - pos) >= max(16, int(0.35 * budget)):
                end = snapped
                used_fallback = False
            else:
                end = hard_end
                used_fallback = True
        ov = max(0, prev_end - pos) if chunks else 0
        if ov >= (end - pos):
            pos = prev_end
            end = min(n, pos + budget)
            ov = 0
            if pos >= n:
                break
            used_fallback = end < n
        chunks.append((flat[pos:end], ov))
        prev_end = end
        if end >= n:
            break
        if always_overlap or used_fallback:
            pos = max(pos + 1, end - min(overlap_tokens, max(0, budget - 1)))
        else:
            pos = end
    return chunks


def make_item_chunks(
    header_ids: List[int],
    body_seg_ids: List[List[int]],
    cls_id: int,
    sep_id: int,
    sep_pipe_ids: List[int],
    header_cap: int = HEADER_CAP,
    max_chunks: int = ITEM_MAX_CHUNKS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
    max_len: int = MAX_POSITION_LEN,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    hdr = header_ids[:header_cap]
    flat_body = [tid for s in body_seg_ids for tid in s]
    if not flat_body:
        ids = [cls_id] + hdr + [sep_id]
        return [
            {
                "input_ids": ids,
                "keep_start": 0,
                "keep_end": 1 + len(hdr),
                "body_start": 0,
                "body_end": 0,
            }
        ], []
    prefix_sep = sep_pipe_ids if hdr else []
    prefix_len = len(hdr) + len(prefix_sep)
    body_budget = (max_len - 2) - prefix_len
    raw_chunks = _build_chunks_clean(
        body_seg_ids, body_budget, overlap, max_chunks, always_overlap=False
    )
    chunks = []
    body_cursor = 0
    for k, (body_toks, ov) in enumerate(raw_chunks):
        ids = [cls_id] + hdr + prefix_sep + body_toks + [sep_id]
        if k == 0:
            keep_start = 0
            b_start = 0
        else:
            keep_start = 1 + prefix_len + ov
            b_start = max(0, body_cursor - ov)
        keep_end = 1 + prefix_len + len(body_toks)
        b_end = b_start + len(body_toks)
        body_cursor = b_end
        chunks.append(
            {
                "input_ids": ids,
                "keep_start": keep_start,
                "keep_end": keep_end,
                "body_start": b_start,
                "body_end": b_end,
            }
        )
    return chunks, flat_body


def make_review_chunks(
    tokenizer: Any,
    rev_text: str,
    rev_ids: Optional[List[int]],
    cls_id: int,
    sep_id: int,
    max_chunks: int = REVIEW_MAX_CHUNKS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
    max_len: int = MAX_POSITION_LEN,
) -> List[Dict[str, Any]]:
    budget = max_len - 2
    if rev_ids is not None and len(rev_ids) <= budget:
        ids = [cls_id] + rev_ids + [sep_id]
        return [{"input_ids": ids, "keep_start": 0, "keep_end": 1 + len(rev_ids)}]
    segs = split_into_boundary_segments(rev_text)
    seg_ids = (
        [s for s in tokenize_batch(tokenizer, segs, batch_size=256) if s]
        if segs
        else ([rev_ids] if rev_ids else [])
    )
    if not seg_ids:
        return [{"input_ids": [cls_id, sep_id], "keep_start": 0, "keep_end": 1}]
    raw_chunks = _build_chunks_clean(
        seg_ids, budget, overlap, max_chunks, always_overlap=True
    )
    chunks = []
    for k, (toks, ov) in enumerate(raw_chunks):
        ids = [cls_id] + toks + [sep_id]
        keep_start = 0 if k == 0 else (1 + ov)
        keep_end = 1 + len(toks)
        chunks.append({"input_ids": ids, "keep_start": keep_start, "keep_end": keep_end})
    return chunks


class PreparedCatalog:
    def __init__(
        self,
        catalog_records: List[Dict[str, Any]],
        tokenizer: Any,
        cls_id: int,
        sep_id: int,
        pad_id: int,
        sep_pipe_ids: List[int],
        build_idf: bool = False,
        build_bi_chunks: bool = True,
    ) -> None:
        self.item_ids: List[str] = [r["item_id"] for r in catalog_records]
        self.item_ids_np = np.asarray(self.item_ids)
        self.item_id_to_idx: Dict[str, int] = {iid: i for i, iid in enumerate(self.item_ids)}
        self.n_items = len(catalog_records)
        self.id_order = np.argsort(self.item_ids_np, kind="stable")

        self.cls_id = cls_id
        self.sep_id = sep_id
        self.pad_id = pad_id
        self.sep_pipe_ids = sep_pipe_ids

        t0 = time.time()
        print(f"Pre-tokenizing {self.n_items:,} catalog items...")
        all_header_ids = tokenize_batch(
            tokenizer, [r["header_text"] for r in catalog_records], batch_size=2048
        )
        body_seg_counts = []
        all_body_segs_flat = []
        for r in catalog_records:
            segs = split_into_boundary_segments(r["body_text"])
            body_seg_counts.append(len(segs))
            all_body_segs_flat.extend(segs)
        all_body_seg_ids_flat = tokenize_batch(
            tokenizer, all_body_segs_flat, batch_size=4096
        )

        self.item_header_ids: List[List[int]] = []
        self.item_body_flat_ids: List[List[int]] = []
        self.item_chunks_list: List[List[Dict[str, Any]]] = []
        self.bi_chunk_item_idx: List[int] = []
        self.bi_chunk_input_ids: List[List[int]] = []

        df_counts = np.zeros(tokenizer.vocab_size, dtype=np.int32) if build_idf else None
        cursor = 0
        for idx in range(self.n_items):
            n_seg = body_seg_counts[idx]
            seg_ids = [s for s in all_body_seg_ids_flat[cursor : cursor + n_seg] if s]
            cursor += n_seg
            hdr_ids = all_header_ids[idx]
            chunks, flat_body = make_item_chunks(
                hdr_ids, seg_ids, cls_id, sep_id, sep_pipe_ids
            )
            self.item_header_ids.append(hdr_ids)
            self.item_body_flat_ids.append(flat_body)
            self.item_chunks_list.append(chunks)
            if build_bi_chunks:
                for ch in chunks:
                    self.bi_chunk_item_idx.append(idx)
                    self.bi_chunk_input_ids.append(ch["input_ids"])
            if df_counts is not None:
                uniq = set(hdr_ids) | set(flat_body)
                if uniq:
                    df_counts[list(uniq)] += 1

        self.bi_chunk_item_idx_np = np.asarray(self.bi_chunk_item_idx, dtype=np.int32)
        if df_counts is not None:
            idf = np.log(
                (self.n_items - df_counts + 0.5) / (df_counts + 0.5) + 1.0
            ).astype(np.float32)
            idf[pad_id] = 0.0
            idf[cls_id] = 0.0
            idf[sep_id] = 0.0
            self.vocab_idf: Optional[np.ndarray] = idf
        else:
            self.vocab_idf = None

        extra = (
            f" | {len(self.bi_chunk_input_ids):,} bi-chunks "
            f"({len(self.bi_chunk_input_ids) / self.n_items:.3f}/item)"
            if build_bi_chunks
            else ""
        )
        print(f"Catalog tokenized in {time.time() - t0:.1f}s{extra}.")


def idf_overlap_score(
    q_tok_set: set, cand_toks: Sequence[int], vocab_idf: np.ndarray
) -> float:
    return sum(float(vocab_idf[tid]) for tid in sorted(set(cand_toks) & q_tok_set))


def _best_windows(
    query_tok_set: set,
    doc_ids: List[int],
    win_len: int,
    vocab_idf: np.ndarray,
    top_n: int = 1,
) -> List[List[int]]:
    if win_len <= 0:
        return [[]]
    if len(doc_ids) <= win_len:
        return [doc_ids]
    stride = max(32, win_len // 2)
    offsets = list(range(0, len(doc_ids) - win_len + 1, stride))
    last_off = len(doc_ids) - win_len
    if offsets[-1] != last_off:
        offsets.append(last_off)
    if top_n == 1:
        best_off, best_sc = 0, -1.0
        for off in offsets:
            sc = idf_overlap_score(query_tok_set, doc_ids[off : off + win_len], vocab_idf)
            if sc > best_sc:
                best_sc = sc
                best_off = off
        return [doc_ids[best_off : best_off + win_len]]
    if len(offsets) == 1:
        return [doc_ids[0:win_len]]
    best_tail_off, best_tail_sc = offsets[-1], -1.0
    for off in offsets[1:]:
        sc = idf_overlap_score(query_tok_set, doc_ids[off : off + win_len], vocab_idf)
        if sc > best_tail_sc:
            best_tail_sc = sc
            best_tail_off = off
    return [doc_ids[0:win_len], doc_ids[best_tail_off : best_tail_off + win_len]]


def pack_cross_encoder_pair(
    rev_ids: List[int],
    item_idx: int,
    catalog: PreparedCatalog,
    review_floor: int = CE_REVIEW_FLOOR,
    item_floor: int = CE_ITEM_FLOOR,
    header_cap: int = HEADER_CAP,
    max_len: int = MAX_POSITION_LEN,
    chunk_mode: str = "top2",
) -> List[Tuple[List[int], List[int]]]:
    assert catalog.vocab_idf is not None
    total_budget = max_len - 3
    hdr_full = catalog.item_header_ids[item_idx]
    body_full = catalog.item_body_flat_ids[item_idx]
    sep_ids = catalog.sep_pipe_ids if (hdr_full and body_full) else []
    l_r = len(rev_ids)
    l_i = len(hdr_full) + len(sep_ids) + len(body_full)

    if l_r + l_i <= total_budget:
        b_r, b_i = l_r, l_i
    elif l_r <= review_floor:
        b_r, b_i = l_r, total_budget - l_r
    elif l_i <= item_floor:
        b_i, b_r = l_i, total_budget - l_i
    else:
        b_r, b_i = review_floor, item_floor

    top_n = 2 if (chunk_mode == "top2" and l_i > b_i) else 1
    if l_i <= b_i:
        item_wins = [hdr_full + sep_ids + body_full]
    else:
        hdr_lim = min(header_cap, max(0, b_i - 32)) if body_full else b_i
        hdr = hdr_full[:hdr_lim]
        sep = catalog.sep_pipe_ids if (hdr and body_full) else []
        body_budget = max(0, b_i - len(hdr) - len(sep))
        b_wins = _best_windows(
            set(rev_ids), body_full, body_budget, catalog.vocab_idf, top_n=top_n
        )
        item_wins = [hdr + sep + bw for bw in b_wins]

    if l_r <= b_r:
        rev_win = rev_ids
    else:
        rev_win = _best_windows(
            set(item_wins[0]), rev_ids, b_r, catalog.vocab_idf, top_n=1
        )[0]

    pairs = []
    for iw in item_wins:
        input_ids = [catalog.cls_id] + rev_win + [catalog.sep_id] + iw + [catalog.sep_id]
        token_type_ids = [0] * (len(rev_win) + 2) + [1] * (len(iw) + 1)
        pairs.append((input_ids, token_type_ids))
    return pairs


# ---------------------------------------------------------------------------
# Tensor Padding & Score Aggregation
# ---------------------------------------------------------------------------
def pad_2d(seqs: List[List[int]], pad_val: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_l = max(len(s) for s in seqs)
    b = len(seqs)
    ids = torch.full((b, max_l), pad_val, dtype=torch.long)
    mask = torch.zeros((b, max_l), dtype=torch.long)
    for i, s in enumerate(seqs):
        l = len(s)
        ids[i, :l] = torch.tensor(s, dtype=torch.long)
        mask[i, :l] = 1
    return ids, mask


def pad_ce_pairs(
    pairs: List[Tuple[List[int], List[int]]], pad_val: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x[0]) for x in pairs)
    b = len(pairs)
    ids = torch.full((b, max_l), pad_val, dtype=torch.long)
    mask = torch.zeros((b, max_l), dtype=torch.long)
    tti = torch.zeros((b, max_l), dtype=torch.long)
    for i, (inp, tt) in enumerate(pairs):
        l = len(inp)
        ids[i, :l] = torch.tensor(inp, dtype=torch.long)
        mask[i, :l] = 1
        tti[i, :l] = torch.tensor(tt, dtype=torch.long)
    return ids, mask, tti


def aggregate_scores_matrix(
    rev_scores: np.ndarray, mode: str, clamp_c: float = CE_CLAMP_C, rrf_k: int = 60
) -> np.ndarray:
    if mode == "sum":
        return rev_scores.sum(axis=0)
    if mode == "clamped_sum":
        return np.clip(rev_scores, -clamp_c, clamp_c).sum(axis=0)
    if mode in ("mean", "cosine_mean"):
        return rev_scores.mean(axis=0)
    if mode == "max":
        return rev_scores.max(axis=0)
    if mode == "logsumexp":
        mx = rev_scores.max(axis=0, keepdims=True)
        return (mx + np.log(np.exp(rev_scores - mx).sum(axis=0, keepdims=True))).squeeze(0)
    if mode == "rrf":
        m, n_c = rev_scores.shape
        out = np.zeros(n_c, dtype=np.float32)
        for r in range(m):
            order = np.argsort(-rev_scores[r], kind="stable")
            ranks = np.empty(n_c, dtype=np.int32)
            ranks[order] = np.arange(1, n_c + 1)
            out += 1.0 / (rrf_k + ranks)
        return out
    raise ValueError(f"Unknown aggregation mode: {mode}")


# ---------------------------------------------------------------------------
# Model Definitions
# ---------------------------------------------------------------------------
class BiEncoder(nn.Module):
    def __init__(self, ckpt_dir: Path) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(ckpt_dir))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        return F.normalize(pooled.float(), p=2, dim=-1)


class ColBERTModel(nn.Module):
    def __init__(self, ckpt_dir: Path, device: torch.device) -> None:
        super().__init__()
        cfg_path = ckpt_dir / "colbert_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.dim = int(cfg.get("dim", COLBERT_DIM))
        self.bias = bool(cfg.get("bias", False))
        self.max_item_tokens = int(cfg.get("max_item_tokens", COLBERT_MAX_ITEM_TOKENS))
        self.max_review_tokens = int(cfg.get("max_review_tokens", COLBERT_MAX_REVIEW_TOKENS))

        self.encoder = AutoModel.from_pretrained(str(ckpt_dir / "encoder"))
        self.proj = nn.Linear(self.encoder.config.hidden_size, self.dim, bias=self.bias)
        proj_sd = torch.load(ckpt_dir / "proj.pt", map_location=device, weights_only=True)
        self.proj.load_state_dict(proj_sd)
        self.float().to(device)

    def encode_unified(
        self,
        chunk_lists: List[List[Dict[str, Any]]],
        max_unified_tokens: int,
        pad_id: int,
        device: torch.device,
    ) -> List[torch.Tensor]:
        flat_seqs: List[List[int]] = []
        meta: List[Tuple[int, int, int]] = []
        for s_idx, chunks in enumerate(chunk_lists):
            for ch in chunks:
                flat_seqs.append(ch["input_ids"])
                meta.append((s_idx, ch["keep_start"], ch["keep_end"]))

        ids, mask = pad_2d(flat_seqs, pad_val=pad_id)
        ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        tok_embs = F.normalize(self.proj(hidden.float()), p=2, dim=-1)

        per_sample: List[List[torch.Tensor]] = [[] for _ in range(len(chunk_lists))]
        for row_i, (s_idx, ks, ke) in enumerate(meta):
            per_sample[s_idx].append(tok_embs[row_i, ks:ke])

        unified = []
        for parts in per_sample:
            cat = torch.cat(parts, dim=0)
            if cat.shape[0] > max_unified_tokens:
                cat = cat[:max_unified_tokens]
            unified.append(cat)
        return unified


# ---------------------------------------------------------------------------
# Data Loading & I/O
# ---------------------------------------------------------------------------
def load_json_list(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def load_catalog_records(path: Path) -> List[Dict[str, Any]]:
    raw = load_json_list(path)
    records = []
    seen = set()
    for rec in raw:
        iid = str(rec["item_id"])
        if iid in seen:
            raise ValueError(f"Duplicate catalog item_id: {iid}")
        seen.add(iid)
        title = clean_text_field(rec.get("title"), keep_lines=False)
        store = clean_text_field(rec.get("store"), keep_lines=False)
        header_text = f"{title} | {store}" if (title and store) else (title or store)
        body_text = dedup_features_and_description(rec.get("features"), rec.get("description"))
        records.append(
            {
                "item_id": iid,
                "header_text": header_text,
                "body_text": body_text,
            }
        )
    if len(records) < TOP_K:
        raise ValueError(f"Catalog must contain at least {TOP_K} unique items.")
    return records


def load_test_queries(path: Path) -> Tuple[List[Dict[str, Any]], int, int]:
    raw = load_json_list(path)
    queries = []
    seen_qids = set()
    non_five_count = 0
    empty_query_count = 0
    for rec in raw:
        qid = str(rec["query_id"])
        if qid in seen_qids:
            raise ValueError(f"Duplicate test query_id: {qid}")
        seen_qids.add(qid)
        reviews_raw = rec.get("reviews", [])
        if not isinstance(reviews_raw, list):
            raise ValueError(f"Query {qid!r} reviews field must be a list.")
        if len(reviews_raw) != 5:
            non_five_count += 1
        rev_texts, rev_orig_idxs = [], []
        for ri, r in enumerate(reviews_raw):
            txt = clean_text_field(r.get("text") if isinstance(r, dict) else r, keep_lines=False)
            if txt:
                rev_texts.append(txt)
                rev_orig_idxs.append(ri)
        if not rev_texts:
            empty_query_count += 1
        queries.append({"query_id": qid, "reviews": rev_texts, "review_orig_idxs": rev_orig_idxs})
    return queries, non_five_count, empty_query_count


def load_candidates_file(
    path: Path, queries: List[Dict[str, Any]], catalog: PreparedCatalog, max_cands: int
) -> Dict[str, List[int]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "candidates" in data and isinstance(data["candidates"], dict):
        cand_raw = data["candidates"]
    elif isinstance(data, dict):
        cand_raw = data
    else:
        raise ValueError(f"Unexpected candidates JSON format in {path}")

    cand_map: Dict[str, List[int]] = {}
    for q in queries:
        qid = q["query_id"]
        if qid not in cand_raw:
            raise KeyError(f"Query ID {qid!r} missing from candidates file {path}")
        raw_list = cand_raw[qid]
        if not isinstance(raw_list, list) or not raw_list:
            raise ValueError(f"Empty/invalid candidate list for {qid!r} in {path}")
        idxs: List[int] = []
        seen = set()
        for entry in raw_list[:max_cands]:
            if isinstance(entry, int) and not isinstance(entry, bool):
                idx = entry
                if not 0 <= idx < catalog.n_items:
                    raise ValueError(f"Candidate index {idx} out of range for {qid!r}")
            else:
                key = str(entry)
                if key not in catalog.item_id_to_idx:
                    raise ValueError(f"Candidate item_id {key!r} not in catalog for {qid!r}")
                idx = catalog.item_id_to_idx[key]
            if idx in seen:
                raise ValueError(f"Duplicate candidate ID in {path} for {qid!r}")
            seen.add(idx)
            idxs.append(idx)
        if len(idxs) < TOP_K:
            raise ValueError(
                f"Query {qid!r} has only {len(idxs)} candidates in {path}; need >= {TOP_K}."
            )
        cand_map[qid] = idxs
    return cand_map


def save_candidates_file(
    path: Path,
    model_name: str,
    model_type: str,
    export_mode: str,
    top_k: int,
    export_map: Dict[str, List[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "model_type": model_type,
        "agg_mode": export_mode,
        "top_k": top_k,
        "candidates": export_map,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved top-{top_k} candidates ({export_mode}) -> {path}")


def write_submission(
    queries: List[Dict[str, Any]],
    catalog_ids: List[str],
    ranked_items: Sequence[List[str]],
    path: Path,
) -> None:
    fields = ["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)]
    catalog_set = set(catalog_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for q, preds in zip(queries, ranked_items, strict=True):
            if len(preds) != TOP_K or len(set(preds)) != TOP_K:
                raise ValueError(f"{q['query_id']} must have {TOP_K} distinct IDs")
            if not set(preds) <= catalog_set:
                raise ValueError(f"{q['query_id']} contains a non-catalog ID")
            writer.writerow(
                {"query_id": q["query_id"]}
                | {f"item_id_{i}": item for i, item in enumerate(preds, 1)}
            )


# ---------------------------------------------------------------------------
# Inference Engines (1 model at a time)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _encode_bi_sequences(
    model: BiEncoder,
    seqs: List[List[int]],
    pad_id: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    desc: str = "Encoding",
) -> torch.Tensor:
    model.eval()
    n = len(seqs)
    order = np.argsort([len(s) for s in seqs], kind="stable")
    store_dtype = torch.float16 if device.type == "cuda" else torch.float32
    out = torch.empty((n, model.encoder.config.hidden_size), dtype=store_dtype, device=device)
    for start in tqdm(range(0, n, batch_size), desc=desc, leave=False):
        b_idx = order[start : start + batch_size]
        ids, mask = pad_2d([seqs[int(i)] for i in b_idx], pad_val=pad_id)
        ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with amp_ctx(device, amp_dtype, use_amp):
            emb = model(ids, mask)
        out[torch.as_tensor(b_idx, dtype=torch.long, device=device)] = emb.to(store_dtype)
    return out


@torch.no_grad()
def run_bi_encoder_inference(
    ckpt_dir: Path,
    tokenizer: Any,
    catalog: PreparedCatalog,
    queries: List[Dict[str, Any]],
    sub_agg_mode: str,
    export_agg_mode: str,
    export_topk: int,
    item_dedup_mode: str,
    encode_batch: int,
    query_batch: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[List[List[str]], Dict[str, List[str]]]:
    model = BiEncoder(ckpt_dir).float().to(device)
    model.eval()

    item_chunk_embs = _encode_bi_sequences(
        model,
        catalog.bi_chunk_input_ids,
        catalog.pad_id,
        encode_batch,
        device,
        amp_dtype,
        use_amp,
        desc="Bi-Encoder indexing catalog",
    )
    item_chunk_embs_t = item_chunk_embs.T.contiguous()
    chunk_item_t = torch.as_tensor(catalog.bi_chunk_item_idx_np, dtype=torch.long, device=device)
    n_items = catalog.n_items
    n_chunks = len(catalog.bi_chunk_item_idx_np)
    chunk_pos = torch.arange(n_chunks, dtype=torch.long, device=device)
    big_pos = n_chunks + 1
    item_chunk_counts = torch.bincount(chunk_item_t, minlength=n_items)
    has_multi_chunk = item_chunk_counts >= 2

    # Done with transformer encoder for items; still needed for review chunks
    ranked_sub: List[List[str]] = []
    export_map: Dict[str, List[str]] = {}
    need_both = export_agg_mode != sub_agg_mode
    max_exp = min(max(export_topk, TOP_K), n_items)
    fallback_ids = [catalog.item_ids[int(i)] for i in catalog.id_order[:max_exp]]

    for qs in tqdm(range(0, len(queries), query_batch), desc="Bi-Encoder scoring test queries"):
        q_slice = queries[qs : qs + query_batch]
        rev_chunk_seqs: List[List[int]] = []
        slice_spans: List[List[Tuple[int, int]]] = []

        for q in q_slice:
            spans = []
            for rev_txt in q["reviews"]:
                r_ids = tokenizer.encode(rev_txt, add_special_tokens=False, truncation=False)
                r_chunks = make_review_chunks(
                    tokenizer, rev_txt, r_ids, catalog.cls_id, catalog.sep_id
                )
                s = len(rev_chunk_seqs)
                for ch in r_chunks:
                    rev_chunk_seqs.append(ch["input_ids"])
                spans.append((s, len(rev_chunk_seqs)))
            slice_spans.append(spans)

        if rev_chunk_seqs:
            rev_embs = _encode_bi_sequences(
                model,
                rev_chunk_seqs,
                catalog.pad_id,
                encode_batch,
                device,
                amp_dtype,
                use_amp,
                desc="Encoding query batch",
            )
            # Single batched Tensor Core GEMM in sub-blocks to cap VRAM
            sim_all = torch.empty((len(rev_chunk_seqs), n_chunks), dtype=torch.float32, device=device)
            gemm_bs = 128
            for rs in range(0, len(rev_chunk_seqs), gemm_bs):
                re_end = min(len(rev_chunk_seqs), rs + gemm_bs)
                sim_all[rs:re_end] = (rev_embs[rs:re_end] @ item_chunk_embs_t).float()
            del rev_embs
        else:
            sim_all = None

        for q, spans in zip(q_slice, slice_spans):
            if not spans:
                ranked_sub.append(fallback_ids[:TOP_K])
                if export_topk > 0:
                    export_map[q["query_id"]] = fallback_ids[:max_exp]
                continue

            m_rev = len(spans)
            per_rev_scores = torch.empty((m_rev, n_items), dtype=torch.float32, device=device)
            assert sim_all is not None
            for ri, (cs, ce) in enumerate(spans):
                sim_ch_r = sim_all[cs:ce].mean(dim=0)
                if item_dedup_mode == "max":
                    item_sc = torch.full((n_items,), -1e4, dtype=torch.float32, device=device)
                    item_sc.scatter_reduce_(0, chunk_item_t, sim_ch_r, reduce="amax", include_self=True)
                elif item_dedup_mode == "top2_mean":
                    top1 = torch.full((n_items,), -1e4, dtype=torch.float32, device=device)
                    top1.scatter_reduce_(0, chunk_item_t, sim_ch_r, reduce="amax", include_self=True)
                    is_max = sim_ch_r == top1[chunk_item_t]
                    cand_pos = torch.where(is_max, chunk_pos, torch.full_like(chunk_pos, big_pos))
                    first_argmax = torch.full((n_items,), big_pos, dtype=torch.long, device=device)
                    first_argmax.scatter_reduce_(0, chunk_item_t, cand_pos, reduce="amin", include_self=True)
                    sim_masked = torch.where(
                        chunk_pos != first_argmax[chunk_item_t],
                        sim_ch_r,
                        torch.full_like(sim_ch_r, -1e4),
                    )
                    top2 = torch.full((n_items,), -1e4, dtype=torch.float32, device=device)
                    top2.scatter_reduce_(0, chunk_item_t, sim_masked, reduce="amax", include_self=True)
                    item_sc = torch.where(has_multi_chunk, 0.5 * (top1 + top2), top1)
                else:
                    raise ValueError(f"Unknown item_dedup_mode: {item_dedup_mode}")
                per_rev_scores[ri] = item_sc

            pr_np = per_rev_scores.cpu().numpy()
            agg_sub = aggregate_scores_matrix(pr_np, sub_agg_mode)
            order_sub = np.argsort(-agg_sub, kind="stable")
            ranked_sub.append([catalog.item_ids[int(i)] for i in order_sub[:TOP_K]])

            if export_topk > 0:
                if need_both:
                    agg_exp = aggregate_scores_matrix(pr_np, export_agg_mode)
                    order_exp = np.argsort(-agg_exp, kind="stable")
                else:
                    order_exp = order_sub
                export_map[q["query_id"]] = [
                    catalog.item_ids[int(i)] for i in order_exp[:max_exp]
                ]

        del sim_all

    del item_chunk_embs, item_chunk_embs_t, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ranked_sub, export_map


@torch.no_grad()
def run_colbert_inference(
    ckpt_dir: Path,
    tokenizer: Any,
    catalog: PreparedCatalog,
    queries: List[Dict[str, Any]],
    sub_agg_mode: str,
    export_agg_mode: str,
    export_topk: int,
    encode_batch: int,
    bucket_docs: int,
    score_query_batch: int,
    q_tok_tile: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[List[List[str]], Dict[str, List[str]]]:
    model = ColBERTModel(ckpt_dir, device=device)
    model.eval()
    n_items = catalog.n_items

    # Build length-bucketed FP16 index (matches evaluate_colbert in training notebook)
    approx_lens = [
        min(
            model.max_item_tokens,
            sum(c["keep_end"] - c["keep_start"] for c in catalog.item_chunks_list[i]),
        )
        for i in range(n_items)
    ]
    item_order = np.argsort(approx_lens, kind="stable").tolist()
    index_device = (
        device
        if (device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory > 18e9)
        else torch.device("cpu")
    )
    idx_dtype = torch.float16 if device.type == "cuda" else torch.float32

    doc_buckets = []
    for s in tqdm(range(0, n_items, bucket_docs), desc="ColBERT indexing catalog"):
        b_iids = item_order[s : s + bucket_docs]
        embs = []
        for ss in range(0, len(b_iids), encode_batch):
            sub_ids = b_iids[ss : ss + encode_batch]
            with amp_ctx(device, amp_dtype, use_amp):
                embs.extend(
                    model.encode_unified(
                        [catalog.item_chunks_list[i] for i in sub_ids],
                        model.max_item_tokens,
                        catalog.pad_id,
                        device,
                    )
                )
        max_ld = max(e.shape[0] for e in embs)
        bd = len(b_iids)
        d_pad = torch.zeros((bd, max_ld, model.dim), dtype=idx_dtype, device=index_device)
        d_mask = torch.zeros((bd, max_ld), dtype=torch.bool, device=index_device)
        for j, ej in enumerate(embs):
            lj = ej.shape[0]
            d_pad[j, :lj] = ej.to(idx_dtype).to(index_device)
            d_mask[j, :lj] = True
        doc_lens = d_mask.sum(dim=1).float().clamp(min=1.0)
        d_flat_t = d_pad.view(bd * max_ld, model.dim).T.contiguous()
        doc_buckets.append((b_iids, d_flat_t, d_mask, doc_lens, max_ld))

    need_i2r = (sub_agg_mode == "item_to_review") or (export_topk > 0 and export_agg_mode == "item_to_review")
    need_per_rev = (sub_agg_mode != "item_to_review") or (export_topk > 0 and export_agg_mode != "item_to_review")
    need_both = export_agg_mode != sub_agg_mode
    max_exp = min(max(export_topk, TOP_K), n_items)
    fallback_ids = [catalog.item_ids[int(i)] for i in catalog.id_order[:max_exp]]

    ranked_sub: List[List[str]] = []
    export_map: Dict[str, List[str]] = {}

    for qs in tqdm(range(0, len(queries), score_query_batch), desc="ColBERT scoring test queries"):
        q_slice = queries[qs : qs + score_query_batch]
        flat_rev_chunks: List[List[Dict[str, Any]]] = []
        rev_counts: List[int] = []
        for q in q_slice:
            cnt = 0
            for rev_txt in q["reviews"]:
                r_ids = tokenizer.encode(rev_txt, add_special_tokens=False, truncation=False)
                rc = make_review_chunks(
                    tokenizer, rev_txt, r_ids, catalog.cls_id, catalog.sep_id
                )
                flat_rev_chunks.append(rc)
                cnt += 1
            rev_counts.append(cnt)

        all_rev_embs: List[torch.Tensor] = []
        for s in range(0, len(flat_rev_chunks), encode_batch):
            with amp_ctx(device, amp_dtype, use_amp):
                all_rev_embs.extend(
                    model.encode_unified(
                        flat_rev_chunks[s : s + encode_batch],
                        model.max_review_tokens,
                        catalog.pad_id,
                        device,
                    )
                )

        # Group review embeddings back per non-empty query
        active_indices: List[int] = []
        active_q_cats: List[torch.Tensor] = []
        active_r_lens: List[List[int]] = []
        cur = 0
        for local_i, m in enumerate(rev_counts):
            if m == 0:
                continue
            r_list = [t.to(idx_dtype) for t in all_rev_embs[cur : cur + m]]
            cur += m
            active_indices.append(local_i)
            active_q_cats.append(torch.cat(r_list, dim=0))
            active_r_lens.append([r.shape[0] for r in r_list])
        del all_rev_embs

        n_act = len(active_indices)
        per_rev_all = (
            [
                torch.empty((len(active_r_lens[ai]), n_items), dtype=torch.float32, device=device)
                for ai in range(n_act)
            ]
            if need_per_rev
            else None
        )
        i2r_all = (
            torch.empty((n_act, n_items), dtype=torch.float32, device=device)
            if need_i2r
            else None
        )

        # Stream each catalog bucket ONCE per query batch to minimize VRAM bandwidth traffic
        if n_act > 0:
            for b_iids, d_flat_t_store, d_mask_store, doc_lens_store, max_ld in doc_buckets:
                bd = len(b_iids)
                d_flat_t = d_flat_t_store.to(device, non_blocking=True)
                d_mask = d_mask_store.to(device, non_blocking=True)
                doc_lens = doc_lens_store.to(device, non_blocking=True)
                neg_mask = (~d_mask).unsqueeze(0)
                b_idx_t = torch.as_tensor(b_iids, dtype=torch.long, device=device)

                # Keep peak FP32 sim tensor <= ~128 MiB regardless of max_ld
                tile = max(32, min(q_tok_tile, (128 * 1024 * 1024) // max(1, bd * max_ld * 4)))

                for ai in range(n_act):
                    q_cat = active_q_cats[ai]
                    sum_lq = q_cat.shape[0]
                    max_per_qtok = (
                        torch.empty((sum_lq, bd), dtype=torch.float32, device=device)
                        if need_per_rev
                        else None
                    )
                    running_d_max = (
                        torch.full((bd, max_ld), -1e4, dtype=torch.float32, device=device)
                        if need_i2r
                        else None
                    )
                    for t_s in range(0, sum_lq, tile):
                        t_e = min(sum_lq, t_s + tile)
                        sim = (q_cat[t_s:t_e] @ d_flat_t).view(t_e - t_s, bd, max_ld)
                        if running_d_max is not None:
                            running_d_max = torch.maximum(running_d_max, sim.amax(dim=0).float())
                        if max_per_qtok is not None:
                            sim_m = sim.masked_fill(neg_mask, -1e4)
                            max_per_qtok[t_s:t_e] = sim_m.amax(dim=2).float()

                    if per_rev_all is not None and max_per_qtok is not None:
                        rc = 0
                        for ri, rl in enumerate(active_r_lens[ai]):
                            per_rev_all[ai][ri, b_idx_t] = max_per_qtok[rc : rc + rl].mean(dim=0)
                            rc += rl
                    if i2r_all is not None and running_d_max is not None:
                        valid_d_max = torch.where(
                            d_mask, running_d_max, torch.zeros_like(running_d_max)
                        )
                        i2r_all[ai, b_idx_t] = valid_d_max.sum(dim=1) / doc_lens

        active_pos_map = {local_i: ai for ai, local_i in enumerate(active_indices)}
        i2r_np = i2r_all.cpu().numpy() if i2r_all is not None else None
        for local_i, q in enumerate(q_slice):
            if local_i not in active_pos_map:
                ranked_sub.append(fallback_ids[:TOP_K])
                if export_topk > 0:
                    export_map[q["query_id"]] = fallback_ids[:max_exp]
                continue
            ai = active_pos_map[local_i]
            pr_np = per_rev_all[ai].cpu().numpy() if per_rev_all is not None else None

            def _score_for(mode: str) -> np.ndarray:
                if mode == "item_to_review":
                    assert i2r_np is not None
                    return i2r_np[ai]
                assert pr_np is not None
                return aggregate_scores_matrix(pr_np, mode)

            agg_sub = _score_for(sub_agg_mode)
            order_sub = np.argsort(-agg_sub, kind="stable")
            ranked_sub.append([catalog.item_ids[int(i)] for i in order_sub[:TOP_K]])

            if export_topk > 0:
                if need_both:
                    agg_exp = _score_for(export_agg_mode)
                    order_exp = np.argsort(-agg_exp, kind="stable")
                else:
                    order_exp = order_sub
                export_map[q["query_id"]] = [
                    catalog.item_ids[int(i)] for i in order_exp[:max_exp]
                ]

        del active_q_cats, per_rev_all, i2r_all

    del doc_buckets, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ranked_sub, export_map


@torch.no_grad()
def run_cross_encoder_inference(
    ckpt_dir: Path,
    tokenizer: Any,
    catalog: PreparedCatalog,
    queries: List[Dict[str, Any]],
    cand_map: Dict[str, List[int]],
    agg_mode: str,
    chunk_mode: str,
    clamp_c: float,
    eval_batch: int,
    query_chunk_size: int,
    resume_path: Optional[Path],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    save_logits_path: Optional[Path] = None,
) -> List[List[str]]:
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).float().to(device)
    if model.config.num_labels != 1:
        raise ValueError(
            f"Expected num_labels=1 for Cross-Encoder at {ckpt_dir}, got {model.config.num_labels}"
        )
    model.eval()

    # Optional crash-safe JSONL resume (deletes temp file once submission is written)
    completed: Dict[str, List[str]] = {}
    completed_logits: Dict[str, Tuple[List[int], List[List[float]]]] = {}
    if resume_path is not None and resume_path.is_file():
        with resume_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                completed[rec["query_id"]] = rec["preds"]
                if save_logits_path is not None:
                    completed_logits[rec["query_id"]] = (rec["cands"], rec["logits"])
        print(f"Resumed {len(completed):,} / {len(queries):,} Cross-Encoder predictions from {resume_path}")

    pending = [q for q in queries if q["query_id"] not in completed]
    if resume_path is not None and pending:
        resume_path.parent.mkdir(parents=True, exist_ok=True)

    for qs in tqdm(range(0, len(pending), query_chunk_size), desc="Cross-Encoder reranking"):
        q_slice = pending[qs : qs + query_chunk_size]
        all_pairs: List[Tuple[List[int], List[int]]] = []
        spans: List[Tuple[int, int, int, int, int]] = []
        slice_cands: List[np.ndarray] = []
        slice_rev_counts: List[int] = []

        for qi, q in enumerate(q_slice):
            cands = cand_map[q["query_id"]]
            slice_cands.append(np.asarray(cands, dtype=np.int32))
            rev_id_lists = tokenize_batch(tokenizer, q["reviews"], batch_size=16) if q["reviews"] else []
            slice_rev_counts.append(len(rev_id_lists))
            for ri, r_ids in enumerate(rev_id_lists):
                for ci, item_idx in enumerate(cands):
                    ps = pack_cross_encoder_pair(
                        r_ids, item_idx, catalog, chunk_mode=chunk_mode
                    )
                    st = len(all_pairs)
                    all_pairs.extend(ps)
                    spans.append((qi, ri, ci, st, len(all_pairs)))

        if all_pairs:
            order = np.argsort([len(p[0]) for p in all_pairs], kind="stable")
            raw_logits = np.empty(len(all_pairs), dtype=np.float32)
            for s in range(0, len(all_pairs), eval_batch):
                b_idx = order[s : s + eval_batch]
                ids, mask, tti = pad_ce_pairs(
                    [all_pairs[int(i)] for i in b_idx], pad_val=catalog.pad_id
                )
                ids = ids.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tti = tti.to(device, non_blocking=True)
                with amp_ctx(device, amp_dtype, use_amp):
                    logits = model(
                        input_ids=ids, attention_mask=mask, token_type_ids=tti
                    ).logits.squeeze(-1)
                raw_logits[b_idx] = logits.float().cpu().numpy()
        else:
            raw_logits = np.empty(0, dtype=np.float32)

        q_mats = [
            np.zeros((slice_rev_counts[qi], len(slice_cands[qi])), dtype=np.float32)
            for qi in range(len(q_slice))
        ]
        for qi, ri, ci, st, en in spans:
            if en - st == 1:
                q_mats[qi][ri, ci] = raw_logits[st]
            else:
                vals = raw_logits[st:en]
                mx = vals.max()
                q_mats[qi][ri, ci] = float(mx + np.log(np.exp(vals - mx).sum()))

        chunk_records = []
        for qi, q in enumerate(q_slice):
            cands = slice_cands[qi]
            if slice_rev_counts[qi] == 0:
                preds = [catalog.item_ids[int(i)] for i in cands[:TOP_K]]
            else:
                agg = aggregate_scores_matrix(q_mats[qi], agg_mode, clamp_c=clamp_c)
                ranked_cands = cands[np.argsort(-agg, kind="stable")]
                preds = [catalog.item_ids[int(i)] for i in ranked_cands[:TOP_K]]
            completed[q["query_id"]] = preds
            rec_out: Dict[str, Any] = {"query_id": q["query_id"], "preds": preds}
            if save_logits_path is not None:
                c_list = cands.tolist()
                l_list = q_mats[qi].tolist()
                completed_logits[q["query_id"]] = (c_list, l_list)
                rec_out["cands"] = c_list
                rec_out["logits"] = l_list
            chunk_records.append(rec_out)

        if resume_path is not None:
            with resume_path.open("a", encoding="utf-8") as f:
                for rec in chunk_records:
                    f.write(json.dumps(rec) + "\n")

    if save_logits_path is not None:
        q_ids, rev_cnts, orig_flat, c_offs, c_flat, l_offs, l_flat = [], [], [], [0], [], [0], []
        for q in queries:
            qid = q["query_id"]
            c_list, l_list = completed_logits[qid]
            q_ids.append(qid)
            rev_cnts.append(len(l_list))
            orig_flat.extend(q["review_orig_idxs"])
            c_flat.extend(c_list)
            c_offs.append(len(c_flat))
            for row in l_list:
                l_flat.extend(row)
            l_offs.append(len(l_flat))
        save_logits_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            save_logits_path,
            query_ids=np.asarray(q_ids),
            rev_counts=np.asarray(rev_cnts, dtype=np.int32),
            orig_rev_idxs=np.asarray(orig_flat, dtype=np.int32),
            cand_offsets=np.asarray(c_offs, dtype=np.int64),
            cand_flat=np.asarray(c_flat, dtype=np.int32),
            logit_offsets=np.asarray(l_offs, dtype=np.int64),
            logit_flat=np.asarray(l_flat, dtype=np.float32),
        )
        print(f"Saved raw CE logits -> {save_logits_path}")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return [completed[q["query_id"]] for q in queries]


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Folder name of a single trained model inside --checkpoints-dir "
        "(e.g., bi_encoder, late_interaction, cross_encoder).",
    )
    parser.add_argument(
        "--model-type",
        choices=("auto", *MODEL_TYPES),
        default="auto",
        help="Override checkpoint architecture detection (default: auto).",
    )
    parser.add_argument(
        "--ckpt-subdir",
        default=None,
        help="Optional subfolder inside checkpoints/<model>/ (e.g., best, final, epoch_4).",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--queries-path",
        type=Path,
        default=None,
        help="Query JSON to score (default: <data-dir>/test_queries.json).",
    )
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submissions")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "processed_data")
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Explicit CSV output path (default: <output-dir>/submission_<model>.csv).",
    )
    parser.add_argument(
        "--agg-mode",
        default="logsumexp",
        help="Multi-review score aggregation mode for submission (default: logsumexp; pass auto to read metadata).",
    )
    parser.add_argument(
        "--export-agg-mode",
        default="logsumexp",
        help="Aggregation mode for exported top-K Stage-1 candidates (default: logsumexp).",
    )
    parser.add_argument(
        "--top-k-candidates",
        type=int,
        default=100,
        help="Top-K candidates exported by Stage-1 models / reranked by Cross-Encoder (default: 100).",
    )
    parser.add_argument(
        "--candidates-path",
        type=Path,
        default=None,
        help="Stage-1 test candidates JSON required for cross_encoder "
        "(auto-checks processed_data/candidates_bi_encoder_top<K>.json if omitted).",
    )
    parser.add_argument(
        "--bi-item-dedup",
        choices=("max", "top2_mean"),
        default="max",
        help="Bi-Encoder item chunk deduplication mode (default: max).",
    )
    parser.add_argument(
        "--ce-chunk-mode",
        choices=("top1", "top2"),
        default="top2",
        help="Cross-Encoder overflow item chunk policy (default: top2).",
    )
    parser.add_argument(
        "--ce-clamp-c",
        type=float,
        default=CE_CLAMP_C,
        help="Clamp bound for Cross-Encoder clamped_sum aggregation (default: 4.0).",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=None,
        help="Override encoder batch size (defaults: 256 bi_encoder, 128 late_interaction/cross_encoder).",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=None,
        help="Outer query chunk size for scoring (defaults: 128 bi_encoder, 32 late_interaction, 256 cross_encoder).",
    )
    parser.add_argument("--colbert-bucket-docs", type=int, default=512)
    parser.add_argument("--colbert-q-tile", type=int, default=512)
    parser.add_argument("--no-export-candidates", action="store_true")
    parser.add_argument("--no-ce-resume", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu.")
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="Inference precision (default: auto -> bf16 if supported else fp16 on CUDA, fp32 on CPU).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-ce-logits", type=Path, default=None,
                        help="Save raw (m_rev, K) CE logits + candidate IDs + orig review indices to .npz.")
    parser.add_argument("--no-fill-uninit", action="store_true",
                        help="Disable fill_uninitialized_memory overhead while keeping deterministic algorithms on.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    t_start = time.time()

    model_name = validate_model_name(args.model)
    seed_everything(args.seed)

    if args.no_fill_uninit:
        torch.utils.deterministic.fill_uninitialized_memory = False

    device, amp_dtype, use_amp = resolve_device_and_precision(args.device, args.precision)

    ckpt_dir = resolve_checkpoint_dir(args.checkpoints_dir, model_name, args.ckpt_subdir)
    model_type = detect_model_type(ckpt_dir, args.model_type)
    sub_agg, exp_agg, agg_src = resolve_agg_modes(
        model_name, model_type, ckpt_dir, args.checkpoints_dir, args.agg_mode, args.export_agg_mode
    )

    if args.top_k_candidates < TOP_K:
        raise ValueError(f"--top-k-candidates must be >= {TOP_K}")

    # Load Stage-1 candidate file early for cross_encoder so we fail fast before tokenizing
    cand_path_used: Optional[Path] = None
    if model_type == "cross_encoder":
        if args.candidates_path is not None:
            cand_path_used = args.candidates_path
        else:
            auto_cand = args.cache_dir / f"candidates_late_interaction_top{args.top_k_candidates}.json"
            if auto_cand.is_file():
                cand_path_used = auto_cand
            else:
                matches = sorted(args.cache_dir.glob("candidates_*_top*.json")) if args.cache_dir.is_dir() else []
                raise FileNotFoundError(
                    f"Cross-Encoder requires Stage-1 test candidates, but {auto_cand} was not found.\n"
                    "Generate them first by running:\n"
                    "  ./scripts/run_transformer_based_models.sh late_interaction\n"
                    "or pass --candidates-path <file.json> explicitly."
                    + (f"\nOther candidate files found in {args.cache_dir}: {[m.name for m in matches]}" if matches else "")
                )
        if not cand_path_used.is_file():
            raise FileNotFoundError(f"Candidates file not found: {cand_path_used}")

    print(
        f"Model: {model_name} (type={model_type}) | ckpt={ckpt_dir}\n"
        f"Device: {device} | AMP: {use_amp} ({amp_dtype}) | seed={args.seed}\n"
        f"Agg mode: {sub_agg} (from {agg_src})"
        + (f" | export agg: {exp_agg} (top-{args.top_k_candidates})" if model_type != "cross_encoder" and not args.no_export_candidates else "")
        + (f" | candidates: {cand_path_used} | ce_chunk_mode: {args.ce_chunk_mode}" if model_type == "cross_encoder" else "")
    )

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), use_fast=True)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if cls_id is None or sep_id is None or pad_id is None:
        raise ValueError(f"Tokenizer at {ckpt_dir} is missing CLS/SEP/PAD token IDs.")
    sep_pipe_ids = tokenizer.encode(" | ", add_special_tokens=False)

    catalog_records = load_catalog_records(args.data_dir / "catalog.json")
    queries_path = args.queries_path or args.data_dir / "test_queries.json"
    queries, non_five_count, empty_query_count = load_test_queries(queries_path)
    print(f"Loaded {len(catalog_records):,} catalog items and {len(queries):,} test queries.")
    if non_five_count:
        print(f"NOTE: {non_five_count:,} test queries did not have exactly 5 reviews (handled dynamically).")
    if empty_query_count:
        print(f"WARNING: {empty_query_count:,} test queries had 0 non-empty reviews after cleaning (deterministic fallback applied).")

    catalog = PreparedCatalog(
        catalog_records,
        tokenizer=tokenizer,
        cls_id=cls_id,
        sep_id=sep_id,
        pad_id=pad_id,
        sep_pipe_ids=sep_pipe_ids,
        build_idf=(model_type == "cross_encoder"),
        build_bi_chunks=(model_type == "bi_encoder"),
    )

    out_path = args.output_file or (args.output_dir / f"submission_{model_name}.csv")
    export_topk = 0 if args.no_export_candidates else args.top_k_candidates
    export_path: Optional[Path] = None

    if model_type == "bi_encoder":
        enc_bs = args.encode_batch_size or 256
        q_bs = args.query_batch_size or 128
        ranked_items, export_map = run_bi_encoder_inference(
            ckpt_dir=ckpt_dir,
            tokenizer=tokenizer,
            catalog=catalog,
            queries=queries,
            sub_agg_mode=sub_agg,
            export_agg_mode=exp_agg,
            export_topk=export_topk,
            item_dedup_mode=args.bi_item_dedup,
            encode_batch=enc_bs,
            query_batch=q_bs,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        if export_topk > 0:
            export_path = args.cache_dir / f"candidates_{model_name}_top{export_topk}.json"
            save_candidates_file(export_path, model_name, model_type, exp_agg, export_topk, export_map)

    elif model_type == "late_interaction":
        enc_bs = args.encode_batch_size or 128
        q_bs = args.query_batch_size or 32
        ranked_items, export_map = run_colbert_inference(
            ckpt_dir=ckpt_dir,
            tokenizer=tokenizer,
            catalog=catalog,
            queries=queries,
            sub_agg_mode=sub_agg,
            export_agg_mode=exp_agg,
            export_topk=export_topk,
            encode_batch=enc_bs,
            bucket_docs=args.colbert_bucket_docs,
            score_query_batch=q_bs,
            q_tok_tile=args.colbert_q_tile,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        if export_topk > 0:
            export_path = args.cache_dir / f"candidates_{model_name}_top{export_topk}.json"
            save_candidates_file(export_path, model_name, model_type, exp_agg, export_topk, export_map)

    elif model_type == "cross_encoder":
        assert cand_path_used is not None
        cand_map = load_candidates_file(cand_path_used, queries, catalog, args.top_k_candidates)
        enc_bs = args.encode_batch_size or 128
        q_bs = args.query_batch_size or 256
        resume_file: Optional[Path] = None
        if not args.no_ce_resume:
            sig_payload = {
                "model": model_name,
                "ckpt": str(ckpt_dir.resolve()),
                "cands": str(cand_path_used.resolve()),
                "cands_mtime": cand_path_used.stat().st_mtime_ns,
                "top_k": args.top_k_candidates,
                "agg": sub_agg,
                "chunk_mode": args.ce_chunk_mode,
                "clamp_c": args.ce_clamp_c,
                "precision": str(amp_dtype) if use_amp else "fp32",
                "save_logits": args.save_ce_logits is not None,
            }
            sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
            resume_file = args.cache_dir / f"ce_resume_{model_name}_{sig}.jsonl"
        ranked_items = run_cross_encoder_inference(
            ckpt_dir=ckpt_dir,
            tokenizer=tokenizer,
            catalog=catalog,
            queries=queries,
            cand_map=cand_map,
            agg_mode=sub_agg,
            chunk_mode=args.ce_chunk_mode,
            clamp_c=args.ce_clamp_c,
            eval_batch=enc_bs,
            query_chunk_size=q_bs,
            resume_path=resume_file,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            save_logits_path=args.save_ce_logits,
        )
        write_submission(queries, catalog.item_ids, ranked_items, out_path)
        if resume_file is not None and resume_file.is_file():
            resume_file.unlink()
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    if model_type != "cross_encoder":
        write_submission(queries, catalog.item_ids, ranked_items, out_path)

    elapsed = time.time() - t_start
    meta_path = out_path.with_suffix(".meta.json") if out_path.suffix == ".csv" else out_path.with_name(out_path.name + ".meta.json")
    meta = {
        "model_name": model_name,
        "model_type": model_type,
        "checkpoint_dir": str(ckpt_dir),
        "submission_path": str(out_path),
        "n_catalog_items": catalog.n_items,
        "n_test_queries": len(queries),
        "non_five_review_queries": non_five_count,
        "empty_review_queries": empty_query_count,
        "agg_mode": sub_agg,
        "agg_mode_source": agg_src,
        "export_agg_mode": exp_agg if export_path else None,
        "candidates_exported": str(export_path) if export_path else None,
        "candidates_used": str(cand_path_used) if cand_path_used else None,
        "bi_item_dedup": args.bi_item_dedup if model_type == "bi_encoder" else None,
        "ce_chunk_mode": args.ce_chunk_mode if model_type == "cross_encoder" else None,
        "ce_clamp_c": args.ce_clamp_c if model_type == "cross_encoder" else None,
        "seed": args.seed,
        "device": str(device),
        "precision": str(amp_dtype) if use_amp else "fp32",
        "elapsed_seconds": round(elapsed, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(queries):,} predictions to {out_path} ({elapsed:.1f}s)")
    print(f"Saved run metadata to {meta_path}")


if __name__ == "__main__":
    main()
