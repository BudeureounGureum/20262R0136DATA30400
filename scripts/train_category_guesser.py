#!/usr/bin/env python3
"""
Dual-role hierarchical category classifier (ELECTRA-base) for the 500-class
4-level taxonomy ("a > b > c > d").

Key design choices:
- Shared encoder with explicit [REVIEWS] and [ITEM] special tokens.
- Per-review head+tail token budgeting so reviews 3-5 are never silently truncated.
- Single 500-way leaf head with exact marginalized NLL across all 4 tree levels.
- Item-side inverse-frequency loss weighting (each unique train item has weight 1.0/epoch).
- Paired detached-KL alignment loss between query and item distributions.
- Internal dev split carved from train\\val (leaves val_4000 untouched for Stage-3 CV).
- Exports aligned (N, K, 20) float32 compatibility features for val and test.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax as np_log_softmax
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


# ---------------------------------------------------------------------------
# Reproducibility & flexible schema loaders
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _as_text(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (list, tuple)):
        return " ".join(str(x).strip() for x in val if x is not None and str(x).strip())
    return str(val).strip()


def normalize_cat(cat_raw) -> str:
    if isinstance(cat_raw, (list, tuple)):
        parts = [str(p).strip() for p in cat_raw]
    else:
        parts = [p.strip() for p in str(cat_raw).split(">")]
    if len(parts) != 4 or any(not p for p in parts):
        raise ValueError(f"Expected 4-level category path 'a > b > c > d', got: {cat_raw!r}")
    return " > ".join(parts)


def format_item_text(item: dict) -> str:
    chunks = []
    for key in ("title", "store", "features", "description"):
        txt = _as_text(item.get(key))
        if txt:
            chunks.append(f"{key}: {txt}")
    return " | ".join(chunks)


def load_catalog(path: str) -> Tuple[List[str], Dict[str, int], List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    item_ids: List[str] = []
    item_texts: List[str] = []
    if isinstance(raw, list):
        for row in raw:
            iid = str(row["item_id"])
            item_ids.append(iid)
            item_texts.append(format_item_text(row))
    elif isinstance(raw, dict):
        for k, row in raw.items():
            iid = str(row.get("item_id", k)) if isinstance(row, dict) else str(k)
            item_ids.append(iid)
            item_texts.append(format_item_text(row) if isinstance(row, dict) else _as_text(row))
    else:
        raise ValueError(f"Unsupported catalog JSON type: {type(raw)}")
    id2idx = {iid: idx for idx, iid in enumerate(item_ids)}
    if len(id2idx) != len(item_ids):
        raise ValueError("Duplicate item_id detected in catalog.json")
    return item_ids, id2idx, item_texts


def _extract_reviews(val) -> List[dict]:
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        for k in ("reviews", "review_list", "texts"):
            if k in val and isinstance(val[k], list):
                return val[k]
        raise ValueError(f"Cannot locate reviews list inside keys: {list(val.keys())}")
    raise ValueError(f"Unsupported query entry type: {type(val)}")


def load_queries(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, List[dict]] = {}
    if isinstance(raw, list):
        for row in raw:
            qid = str(row.get("query_id", row.get("id")))
            if qid == "None":
                raise ValueError(f"Missing query_id/id in row keys: {list(row.keys())}")
            out[qid] = _extract_reviews(row)
    elif isinstance(raw, dict):
        for k, row in raw.items():
            if isinstance(row, dict):
                qid = str(row.get("query_id", k))
                out[qid] = _extract_reviews(row)
            else:
                out[str(k)] = _extract_reviews(row)
    else:
        raise ValueError(f"Unsupported queries JSON type: {type(raw)}")
    return out


def load_gold(path: str) -> Dict[str, dict]:
    """Returns {query_id: {'item_id': str, 'category_path': Optional[str]}}."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, dict] = {}

    def _parse_entry(entry):
        if isinstance(entry, str):
            return {"item_id": entry, "category_path": None}
        if isinstance(entry, dict):
            iid = entry.get("item_id", entry.get("target_item_id", entry.get("gold_item_id")))
            if iid is None:
                raise ValueError(f"Missing item_id in gold entry keys: {list(entry.keys())}")
            cat = entry.get("category_path", entry.get("category"))
            return {"item_id": str(iid), "category_path": normalize_cat(cat) if cat is not None else None}
        raise ValueError(f"Unsupported gold entry type: {type(entry)}")

    if isinstance(raw, list):
        for row in raw:
            qid = str(row.get("query_id", row.get("id")))
            if qid == "None":
                raise ValueError(f"Missing query_id/id in gold row keys: {list(row.keys())}")
            out[qid] = _parse_entry(row)
    elif isinstance(raw, dict):
        for k, row in raw.items():
            qid = str(row.get("query_id", k)) if isinstance(row, dict) else str(k)
            out[qid] = _parse_entry(row)
    else:
        raise ValueError(f"Unsupported gold JSON type: {type(raw)}")
    return out


ITEM_ID_WIDTH = 5
ITEM_ID_RE = re.compile(rf"^I\d{{{ITEM_ID_WIDTH}}}$")
DIGITS_RE = re.compile(rf"^\d{{1,{ITEM_ID_WIDTH}}}$")


def _decode_str(x) -> str:
    return x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)


def _normalize_item_id(x) -> Tuple[str, bool]:
    """Normalize a single item ID to 'IXXXXX' (5-digit zero-padded). Returns (id_str, was_converted)."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"Invalid item_id (bool): {x!r}")
    if isinstance(x, (int, np.integer)):
        v = int(x)
        if not (0 <= v < 10 ** ITEM_ID_WIDTH):
            raise ValueError(f"Integer item_id out of range [0, {10**ITEM_ID_WIDTH - 1}]: {v}")
        return f"I{v:0{ITEM_ID_WIDTH}d}", True
    if isinstance(x, (bytes, np.bytes_)):
        s = x.decode("utf-8").strip()
    elif isinstance(x, (str, np.str_)):
        s = str(x).strip()
    else:
        raise ValueError(f"Unsupported item_id type {type(x).__name__}: {x!r}")

    if ITEM_ID_RE.fullmatch(s):
        return s, False
    if DIGITS_RE.fullmatch(s):
        return f"I{int(s):0{ITEM_ID_WIDTH}d}", True
    raise ValueError(f"Invalid item_id format (expected 'I' + {ITEM_ID_WIDTH} digits): {s!r}")


def _normalize_cand_slice(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    """Convert and validate a 1D slice of candidate IDs into fixed-width '<U6' strings."""
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D candidate slice, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        if len(arr) == 0:
            return np.empty(0, dtype=f"<U{1 + ITEM_ID_WIDTH}"), 0
        mn, mx = int(arr.min()), int(arr.max())
        if mn < 0 or mx >= 10 ** ITEM_ID_WIDTH:
            raise ValueError(f"Integer item_id out of range [0, {10**ITEM_ID_WIDTH - 1}]: min={mn}, max={mx}")
        vals = [f"I{int(v):0{ITEM_ID_WIDTH}d}" for v in arr]
        return np.asarray(vals, dtype=f"<U{1 + ITEM_ID_WIDTH}"), len(vals)

    out = np.empty(len(arr), dtype=f"<U{1 + ITEM_ID_WIDTH}")
    converted = 0
    for j, x in enumerate(arr):
        s, was_conv = _normalize_item_id(x)
        out[j] = s
        converted += int(was_conv)
    return out, converted


def load_ce_candidates(npz_paths: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    """Reads query IDs and (N, K) validated 'IXXXXX' candidate item_id matrix from CSR CE .npz shards."""
    seen: Dict[str, np.ndarray] = {}
    qids_order: List[str] = []
    total_converted = 0

    for p in npz_paths:
        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)
            qid_key = "qury_ids" if "qury_ids" in keys else ("query_ids" if "query_ids" in keys else None)
            required = {"cand_flat", "cand_offsets"}
            if qid_key is None or not required.issubset(keys):
                raise KeyError(f"{p}: expected qury_ids/query_ids + {sorted(required)}, got {sorted(keys)}")

            qids = [_decode_str(x) for x in z[qid_key]]
            cand_flat = z["cand_flat"]
            cand_offsets = z["cand_offsets"]

            if cand_offsets.ndim != 1 or len(cand_offsets) != len(qids) + 1:
                raise ValueError(f"{p}: cand_offsets shape {cand_offsets.shape} != ({len(qids) + 1},)")

            for i, qid in enumerate(qids):
                c0, c1 = int(cand_offsets[i]), int(cand_offsets[i + 1])
                if c0 < 0 or c1 < c0 or c1 > len(cand_flat):
                    raise ValueError(f"{p}: invalid cand_offsets[{i}:{i+2}]=({c0}, {c1}) for len={len(cand_flat)}")
                if qid in seen:
                    continue
                c_norm, n_conv = _normalize_cand_slice(cand_flat[c0:c1])
                seen[qid] = c_norm
                total_converted += n_conv
                qids_order.append(qid)

    if not qids_order:
        raise ValueError("No queries loaded from --val-ce-npz / --test-ce-npz")
    ks = {len(seen[q]) for q in qids_order}
    if len(ks) != 1:
        raise ValueError(f"Non-uniform candidate count K across shards: {sorted(ks)}")
    cand_mat = np.stack([seen[q] for q in qids_order], axis=0).astype(f"<U{1 + ITEM_ID_WIDTH}")
    if total_converted:
        print(f"[INFO] Normalized {total_converted} numeric candidate ID(s) to IXXXXX format.")
    return qids_order, cand_mat


# ---------------------------------------------------------------------------
# Taxonomy & hierarchical marginalization
# ---------------------------------------------------------------------------

def build_taxonomy_maps(taxonomy: Sequence[str]):
    leaves = sorted({normalize_cat(c) for c in taxonomy})
    C = len(leaves)
    leaf2idx = {c: i for i, c in enumerate(leaves)}
    anc_names: List[List[str]] = []
    leaf_to_anc: List[np.ndarray] = []
    agg_mats: List[np.ndarray] = []

    for depth in range(4):
        prefixes = [" > ".join(c.split(" > ")[:depth + 1]) for c in leaves]
        uniq = sorted(set(prefixes))
        p2i = {p: i for i, p in enumerate(uniq)}
        arr = np.array([p2i[p] for p in prefixes], dtype=np.int64)
        M = np.zeros((len(uniq), C), dtype=np.float32)
        M[arr, np.arange(C)] = 1.0
        anc_names.append(uniq)
        leaf_to_anc.append(arr)
        agg_mats.append(M)
    return leaves, leaf2idx, anc_names, leaf_to_anc, agg_mats


def hier_nll(
    logits: torch.Tensor,
    targets: torch.Tensor,
    anc_masks: Sequence[torch.Tensor],
    leaf_to_anc_t: Sequence[torch.Tensor],
    weights: Tuple[float, float, float, float],
) -> torch.Tensor:
    log_p = F.log_softmax(logits.float(), dim=-1)
    total = torch.zeros(logits.size(0), device=logits.device, dtype=torch.float32)
    last_d = len(weights) - 1
    for d, w in enumerate(weights):
        if w <= 0.0:
            continue
        if d == last_d:
            nll_d = F.nll_loss(log_p, targets, reduction="none")
        else:
            t_anc = leaf_to_anc_t[d][targets]
            mask = anc_masks[d][t_anc]
            log_p_anc = torch.logsumexp(log_p.masked_fill(~mask, float("-inf")), dim=-1)
            nll_d = -log_p_anc
        total = total + w * nll_d
    return total


def sym_detached_kl(logits_q: torch.Tensor, logits_i: torch.Tensor) -> torch.Tensor:
    lq = F.log_softmax(logits_q.float(), dim=-1)
    li = F.log_softmax(logits_i.float(), dim=-1)
    pq_sg = lq.exp().detach()
    pi_sg = li.exp().detach()
    kl_i_from_q = (pq_sg * (lq.detach() - li)).sum(dim=-1)
    kl_q_from_i = (pi_sg * (li.detach() - lq)).sum(dim=-1)
    return 0.5 * (kl_i_from_q + kl_q_from_i)


# ---------------------------------------------------------------------------
# Tokenization (head+tail per review) & datasets
# ---------------------------------------------------------------------------

def encode_reviews_balanced(
    reviews: Sequence[dict],
    tokenizer,
    role_id: int,
    max_total_len: int = 512,
    max_rev_tokens: int = 96,
) -> List[int]:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    n_rev = max(len(reviews), 1)
    # [CLS] [REVIEWS] r0 [SEP] r1 [SEP] ... r_{n-1} [SEP]
    budget = min(max_rev_tokens, (max_total_len - 2 - n_rev) // n_rev)
    budget = max(budget, 8)
    head_len = (budget * 2) // 3
    tail_len = budget - head_len

    ids = [cls_id, role_id]
    for r in reviews:
        txt = _as_text(r.get("text"))
        toks = tokenizer.encode(txt, add_special_tokens=False) if txt else []
        if len(toks) > budget:
            toks = toks[:head_len] + toks[-tail_len:] if tail_len > 0 else toks[:head_len]
        ids.extend(toks)
        ids.append(sep_id)
    return ids[:max_total_len]


def encode_item(
    text: str,
    tokenizer,
    role_id: int,
    max_item_len: int = 256,
) -> List[int]:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    toks = tokenizer.encode(text, add_special_tokens=False)[: max_item_len - 3]
    return [cls_id, role_id] + toks + [sep_id]


def pad_batch(seqs: Sequence[List[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_l = max(len(s) for s in seqs)
    bs = len(seqs)
    input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
    for idx, s in enumerate(seqs):
        L = len(s)
        input_ids[idx, :L] = torch.tensor(s, dtype=torch.long)
        attn_mask[idx, :L] = 1
    return input_ids, attn_mask


class PairedCatDataset(Dataset):
    def __init__(self, q_ids_tok, i_ids_tok, targets, item_weights):
        self.q_ids_tok = q_ids_tok
        self.i_ids_tok = i_ids_tok
        self.targets = targets
        self.item_weights = item_weights

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.q_ids_tok[idx], self.i_ids_tok[idx], self.targets[idx], self.item_weights[idx]


class SeqDataset(Dataset):
    def __init__(self, seqs: List[List[int]]):
        self.seqs = seqs

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx]


# ---------------------------------------------------------------------------
# Model & inference helpers
# ---------------------------------------------------------------------------

class DualRoleCategoryModel(nn.Module):
    def __init__(self, backbone_name: str, vocab_size: int, num_classes: int, dropout: float = 0.1, grad_ckpt: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        self.encoder.resize_token_embeddings(vocab_size)
        if grad_ckpt:
            self.encoder.gradient_checkpointing_enable()
        h = self.encoder.config.hidden_size
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.head(self.drop(self.norm(pooled)))


@torch.no_grad()
def predict_logits(
    model: DualRoleCategoryModel,
    seqs: List[List[int]],
    pad_id: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> np.ndarray:
    model.eval()
    # Sort by length for minimal padding, then unsort back to original order.
    order = np.argsort([len(s) for s in seqs])
    sorted_seqs = [seqs[i] for i in order]
    ds = SeqDataset(sorted_seqs)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: pad_batch(b, pad_id))
    preds = []
    use_amp = (device.type == "cuda" and amp_dtype is not None)
    for input_ids, attn_mask in dl:
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float16):
            logits = model(input_ids, attn_mask)
        preds.append(logits.float().cpu().numpy())
    arr = np.concatenate(preds, axis=0)
    out = np.empty_like(arr)
    out[order] = arr
    return out


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    logits64 = logits.astype(np.float64)
    idx = np.arange(len(targets))

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        lp = np_log_softmax(logits64 / t, axis=-1)
        return float(-lp[idx, targets].mean())

    res = minimize_scalar(nll, bounds=(-2.0, 2.0), method="bounded")
    return float(math.exp(res.x))


def eval_hierarchy_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    agg_mats: Sequence[np.ndarray],
    leaf_to_anc: Sequence[np.ndarray],
    temp: float = 1.0,
) -> dict:
    if len(targets) == 0:
        return {}
    lp_leaf = np_log_softmax(logits.astype(np.float64) / temp, axis=-1)
    p_leaf = np.exp(lp_leaf)
    nll = float(-lp_leaf[np.arange(len(targets)), targets].mean())
    metrics = {"nll_leaf": round(nll, 5), "n": int(len(targets))}
    for d in range(4):
        p_d = p_leaf if d == 3 else (p_leaf @ agg_mats[d].T)
        t_d = leaf_to_anc[d][targets]
        top5 = np.argsort(-p_d, axis=-1)[:, :5]
        metrics[f"L{d+1}_top1"] = round(float((top5[:, 0] == t_d).mean()), 5)
        metrics[f"L{d+1}_top5"] = round(float((top5 == t_d[:, None]).any(axis=-1).mean()), 5)
    return metrics


def build_cat_features(
    q_probs_leaf: np.ndarray,
    item_probs_leaf: np.ndarray,
    cand_item_idx: np.ndarray,
    agg_mats: Sequence[np.ndarray],
    priors: Sequence[np.ndarray],
    chunk_size: int = 256,
) -> Tuple[np.ndarray, List[str]]:
    """
    Returns (N, K, 20) float32 compatibility features:
      per depth d in {1,2,3,4}: dot_d, log_dot_d, pmi_d, cos_d
      plus: H_Q_norm, H_I_norm, maxp_Q, maxp_I
    """
    N_q, K_c = cand_item_idx.shape
    C = q_probs_leaf.shape[1]
    log_C = math.log(C)
    eps = 1e-7

    # Pre-marginalize item probs for L1..L3 once (fast & compact in RAM)
    item_probs_d = [item_probs_leaf @ agg_mats[d].T for d in range(3)]
    item_norms_d = [np.linalg.norm(item_probs_d[d], axis=-1) + 1e-12 for d in range(3)]
    item_norms_d.append(np.linalg.norm(item_probs_leaf, axis=-1) + 1e-12)
    h_item_all = -(item_probs_leaf * np.log(np.clip(item_probs_leaf, 1e-12, 1.0))).sum(axis=-1) / log_C
    maxp_item_all = item_probs_leaf.max(axis=-1)
    inv_priors = [1.0 / p for p in priors]

    out = np.zeros((N_q, K_c, 20), dtype=np.float32)
    for start in range(0, N_q, chunk_size):
        end = min(start + chunk_size, N_q)
        pq_leaf = q_probs_leaf[start:end].astype(np.float32)
        ci = cand_item_idx[start:end]
        col = 0
        for d in range(4):
            if d < 3:
                pq_d = pq_leaf @ agg_mats[d].T
                pi_d = item_probs_d[d][ci]
            else:
                pq_d = pq_leaf
                pi_d = item_probs_leaf[ci]
            dot_d = (pi_d * pq_d[:, None, :]).sum(axis=-1)
            log_dot_d = np.log(np.clip(dot_d, eps, 1.0))
            pmi_raw = (pi_d * (pq_d * inv_priors[d][None, :])[:, None, :]).sum(axis=-1)
            pmi_d = np.log(np.clip(pmi_raw, eps, 1e6))
            nq = np.linalg.norm(pq_d, axis=-1, keepdims=True) + 1e-12
            ni = item_norms_d[d][ci]
            cos_d = dot_d / (nq * ni)
            out[start:end, :, col] = dot_d
            out[start:end, :, col + 1] = log_dot_d
            out[start:end, :, col + 2] = pmi_d
            out[start:end, :, col + 3] = cos_d
            col += 4
        h_q = -(pq_leaf * np.log(np.clip(pq_leaf, 1e-12, 1.0))).sum(axis=-1) / log_C
        out[start:end, :, 16] = h_q[:, None]
        out[start:end, :, 17] = h_item_all[ci]
        out[start:end, :, 18] = pq_leaf.max(axis=-1)[:, None]
        out[start:end, :, 19] = maxp_item_all[ci]

    names = []
    for d in range(1, 5):
        names.extend([f"dot_L{d}", f"log_dot_L{d}", f"pmi_L{d}", f"cos_L{d}"])
    names.extend(["H_Q_norm", "H_I_norm", "maxp_Q", "maxp_I"])
    return out, names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="google/electra-base-discriminator")
    p.add_argument("--catalog", required=True)
    p.add_argument("--train-queries", required=True)
    p.add_argument("--train-gold", required=True, help="JSON with query_id -> item_id, category_path")
    p.add_argument("--val-queries", required=True)
    p.add_argument("--val-gold", required=True)
    p.add_argument("--test-queries", required=True)
    p.add_argument("--taxonomy", default=None, help="Optional JSON list or one-path-per-line taxonomy file")
    p.add_argument("--val-ce-npz", nargs="+", required=True)
    p.add_argument("--test-ce-npz", nargs="+", required=True)
    p.add_argument("--out-dir", default="processed_data/cat_guesser")
    p.add_argument("--internal-dev-size", type=int, default=1000,
                   help="Held out from train\\val for early stopping + T calibration (0 uses val_4000).")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8, help="Paired (q,i) per micro-step (2x seqs/step)")
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--max-rev-tokens", type=int, default=96)
    p.add_argument("--max-item-len", type=int, default=256)
    p.add_argument("--hier-weights", type=float, nargs=4, default=[0.15, 0.20, 0.25, 0.40])
    p.add_argument("--lambda-align", type=float, default=0.10)
    p.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[args.amp]
    if device.type != "cuda":
        amp_dtype = None
    print(f"Device: {device} | AMP: {amp_dtype}")

    # Load data
    item_ids, item2idx, item_texts = load_catalog(args.catalog)
    train_q_all = load_queries(args.train_queries)
    train_g_all = load_gold(args.train_gold)
    val_q_map = load_queries(args.val_queries)
    val_g_map = load_gold(args.val_gold)
    test_q_map = load_queries(args.test_queries)

    # Strictly exclude val query_ids from train (zero leakage even if train file has all 20k)
    val_qid_set = set(val_q_map.keys())
    train_qids_pool = sorted(q for q in train_q_all if q in train_g_all and q not in val_qid_set)
    print(f"Train pool loaded: {len(train_q_all)} | excluded (in val): {len(set(train_q_all) & val_qid_set)} | remaining: {len(train_qids_pool)}")

    # Taxonomy construction
    if args.taxonomy:
        taxonomy_text = Path(args.taxonomy).read_text(encoding="utf-8")
        try:
            tax_raw = json.loads(taxonomy_text)
        except json.JSONDecodeError:
            tax_raw = [line.strip() for line in taxonomy_text.splitlines() if line.strip()]
        if isinstance(tax_raw, dict):
            tax_raw = list(tax_raw.values()) if isinstance(next(iter(tax_raw.values())), str) else list(tax_raw.keys())
    else:
        tax_raw = [train_g_all[q]["category_path"] for q in train_qids_pool if train_g_all[q]["category_path"] is not None]
    leaves, leaf2idx, anc_names, leaf_to_anc, agg_mats = build_taxonomy_maps(tax_raw)
    print(f"Taxonomy levels: {[len(a) for a in anc_names]}")

    # Check item_id -> category_path consistency strictly on train pool
    item_cat_votes: Dict[str, Counter] = defaultdict(Counter)
    for q in train_qids_pool:
        g = train_g_all[q]
        if g["category_path"] is None or g["category_path"] not in leaf2idx:
            raise ValueError(f"Train query {q} missing valid category_path: {g['category_path']!r}")
        if g["item_id"] not in item2idx:
            raise KeyError(f"Train query {q} item_id {g['item_id']} missing from catalog")
        item_cat_votes[g["item_id"]][g["category_path"]] += 1

    conflicts = sum(1 for c in item_cat_votes.values() if len(c) > 1)
    if conflicts:
        print(f"[WARN] {conflicts} train items had >1 category_path label; using majority vote.")

    # Split train_qids_pool -> train_fit + internal_dev
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(train_qids_pool))
    n_dev = args.internal_dev_size
    if n_dev > 0:
        dev_qids = [train_qids_pool[i] for i in perm[:n_dev]]
        fit_qids = [train_qids_pool[i] for i in perm[n_dev:]]
    else:
        dev_qids = sorted(val_q_map.keys())
        fit_qids = train_qids_pool
    print(f"Split -> fit: {len(fit_qids)} | early-stop/cal dev: {len(dev_qids)} ({'internal' if n_dev > 0 else 'val_4000'})")

    # Priors strictly from fit_qids (Laplace-smoothed per level)
    fit_leaf_counts = np.zeros(len(leaves), dtype=np.float64)
    fit_item_counts: Counter = Counter()
    for q in fit_qids:
        g = train_g_all[q]
        fit_leaf_counts[leaf2idx[g["category_path"]]] += 1.0
        fit_item_counts[g["item_id"]] += 1
    priors = []
    for d in range(4):
        cd = agg_mats[d] @ fit_leaf_counts
        priors.append(((cd + 1.0) / (cd.sum() + len(cd))).astype(np.float32))

    # Candidate alignment from CE .npz
    val_ce_qids, val_cand_ids = load_ce_candidates(args.val_ce_npz)
    test_ce_qids, test_cand_ids = load_ce_candidates(args.test_ce_npz)
    print(f"CE candidates loaded -> val: {val_cand_ids.shape} | test: {test_cand_ids.shape}")

    def map_cands(cand_mat: np.ndarray, split_name: str) -> np.ndarray:
        out = np.empty(cand_mat.shape, dtype=np.int64)
        missing = 0
        for r in range(cand_mat.shape[0]):
            for c in range(cand_mat.shape[1]):
                iid = str(cand_mat[r, c])
                idx = item2idx.get(iid)
                if idx is None:
                    missing += 1
                    raise KeyError(f"{split_name}: candidate item_id {iid!r} missing from catalog.json")
                out[r, c] = idx
        return out

    val_cand_idx = map_cands(val_cand_ids, "val")
    test_cand_idx = map_cands(test_cand_ids, "test")

    # Leakage/overlap diagnostic (train_fit items vs val/test)
    train_item_set = set(fit_item_counts.keys())
    val_gt_seen = [val_g_map[q]["item_id"] in train_item_set for q in val_ce_qids if q in val_g_map]
    val_cand_seen_rate = float(np.mean([[iid in train_item_set for iid in row] for row in val_cand_ids]))
    test_cand_seen_rate = float(np.mean([[iid in train_item_set for iid in row] for row in test_cand_ids]))
    print(
        f"Overlap vs train_fit items ({len(train_item_set)} unique): "
        f"val GT seen={np.mean(val_gt_seen)*100:.2f}% | "
        f"val top-K cand seen={val_cand_seen_rate*100:.2f}% | "
        f"test top-K cand seen={test_cand_seen_rate*100:.2f}%"
    )

    # Tokenizer with explicit role tokens
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[REVIEWS]", "[ITEM]"]})
    rev_role_id = tokenizer.convert_tokens_to_ids("[REVIEWS]")
    item_role_id = tokenizer.convert_tokens_to_ids("[ITEM]")
    pad_id = tokenizer.pad_token_id
    print(f"Special token ids: [REVIEWS]={rev_role_id}, [ITEM]={item_role_id}, pad={pad_id}, vocab={len(tokenizer)}")

    # Pre-tokenize once
    print("Pre-tokenizing train, dev, val, test queries and 50k catalog items...")
    N_fit = len(fit_qids)
    N_unique_items = len(fit_item_counts)
    fit_q_toks = [encode_reviews_balanced(train_q_all[q], tokenizer, rev_role_id, 512, args.max_rev_tokens) for q in fit_qids]
    fit_i_toks = [encode_item(item_texts[item2idx[train_g_all[q]["item_id"]]], tokenizer, item_role_id, args.max_item_len) for q in fit_qids]
    fit_targets = [leaf2idx[train_g_all[q]["category_path"]] for q in fit_qids]
    # Exact inverse-frequency weight so each unique item has total expected weight 1.0 per epoch
    fit_item_weights = [(N_fit / N_unique_items) / fit_item_counts[train_g_all[q]["item_id"]] for q in fit_qids]

    dev_q_src = train_q_all if n_dev > 0 else val_q_map
    dev_g_src = train_g_all if n_dev > 0 else val_g_map
    dev_q_toks = [encode_reviews_balanced(dev_q_src[q], tokenizer, rev_role_id, 512, args.max_rev_tokens) for q in dev_qids]
    dev_i_toks = [encode_item(item_texts[item2idx[dev_g_src[q]["item_id"]]], tokenizer, item_role_id, args.max_item_len) for q in dev_qids]
    dev_targets = np.array([leaf2idx[dev_g_src[q]["category_path"]] for q in dev_qids], dtype=np.int64)

    val_q_toks = [encode_reviews_balanced(val_q_map[q], tokenizer, rev_role_id, 512, args.max_rev_tokens) for q in val_ce_qids]
    test_q_toks = [encode_reviews_balanced(test_q_map[q], tokenizer, rev_role_id, 512, args.max_rev_tokens) for q in test_ce_qids]
    all_item_toks = [encode_item(t, tokenizer, item_role_id, args.max_item_len) for t in item_texts]

    def collate_paired(batch):
        qs, its, tgts, ws = zip(*batch)
        q_ids, q_mask = pad_batch(qs, pad_id)
        i_ids, i_mask = pad_batch(its, pad_id)
        return q_ids, q_mask, i_ids, i_mask, torch.tensor(tgts, dtype=torch.long), torch.tensor(ws, dtype=torch.float32)

    train_loader = DataLoader(
        PairedCatDataset(fit_q_toks, fit_i_toks, fit_targets, fit_item_weights),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_paired,
        pin_memory=(device.type == "cuda"),
    )

    model = DualRoleCategoryModel(
        args.backbone, len(tokenizer), len(leaves), grad_ckpt=args.grad_checkpointing
    ).to(device)
    anc_masks_t = [torch.from_numpy(M > 0.5).to(device) for M in agg_mats]
    leaf_to_anc_t = [torch.from_numpy(a).long().to(device) for a in leaf_to_anc]
    hier_w = tuple(args.hier_weights)

    total_opt_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    use_amp = (device.type == "cuda" and amp_dtype is not None)

    best_score = float("inf")
    ckpt_path = out_dir / "best_category_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, (q_ids, q_mask, i_ids, i_mask, targets, iw) in enumerate(train_loader, start=1):
            q_ids = q_ids.to(device, non_blocking=True)
            q_mask = q_mask.to(device, non_blocking=True)
            i_ids = i_ids.to(device, non_blocking=True)
            i_mask = i_mask.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            iw = iw.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype or torch.float16):
                zq = model(q_ids, q_mask)
                zi = model(i_ids, i_mask)
                loss_q = hier_nll(zq, targets, anc_masks_t, leaf_to_anc_t, hier_w).mean()
                loss_i = (hier_nll(zi, targets, anc_masks_t, leaf_to_anc_t, hier_w) * iw).mean()
                loss_align = sym_detached_kl(zq, zi).mean() if args.lambda_align > 0 else 0.0
                loss = 0.5 * (loss_q + loss_i) + args.lambda_align * loss_align

            scaler.scale(loss / args.grad_accum).backward()
            run_loss += float(loss.detach().cpu().item())

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        # Dev evaluation
        dq_logits = predict_logits(model, dev_q_toks, pad_id, args.eval_batch_size, device, amp_dtype)
        di_logits = predict_logits(model, dev_i_toks, pad_id, args.eval_batch_size, device, amp_dtype)
        mq = eval_hierarchy_metrics(dq_logits, dev_targets, agg_mats, leaf_to_anc)
        mi = eval_hierarchy_metrics(di_logits, dev_targets, agg_mats, leaf_to_anc)
        score = 0.5 * (mq["nll_leaf"] + mi["nll_leaf"])
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={run_loss/len(train_loader):.4f} | "
            f"dev_Q: nll={mq['nll_leaf']:.4f} L1={mq['L1_top1']:.3f} L4={mq['L4_top1']:.3f} | "
            f"dev_I: nll={mi['nll_leaf']:.4f} L1={mi['L1_top1']:.3f} L4={mi['L4_top1']:.3f}"
        )
        if score < best_score:
            best_score = score
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> saved best checkpoint ({ckpt_path}, mean_dev_nll={best_score:.4f})")

    # Load best checkpoint & calibrate scalar temperatures T_Q, T_I strictly on dev
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    dq_logits = predict_logits(model, dev_q_toks, pad_id, args.eval_batch_size, device, amp_dtype)
    di_logits = predict_logits(model, dev_i_toks, pad_id, args.eval_batch_size, device, amp_dtype)
    T_q = fit_temperature(dq_logits, dev_targets)
    T_i = fit_temperature(di_logits, dev_targets)
    print(f"Calibrated temperatures (on dev): T_Q={T_q:.4f}, T_I={T_i:.4f}")

    # Full inference on catalog (50k), val_4000 queries, and test queries
    print("Scoring 50k catalog items, val queries, and test queries...")
    item_logits = predict_logits(model, all_item_toks, pad_id, args.eval_batch_size, device, amp_dtype)
    val_q_logits = predict_logits(model, val_q_toks, pad_id, args.eval_batch_size, device, amp_dtype)
    test_q_logits = predict_logits(model, test_q_toks, pad_id, args.eval_batch_size, device, amp_dtype)

    item_probs = np.exp(np_log_softmax(item_logits.astype(np.float64) / T_i, axis=-1)).astype(np.float32)
    val_q_probs = np.exp(np_log_softmax(val_q_logits.astype(np.float64) / T_q, axis=-1)).astype(np.float32)
    test_q_probs = np.exp(np_log_softmax(test_q_logits.astype(np.float64) / T_q, axis=-1)).astype(np.float32)

    # Evaluate on val_4000 (if category_path labels exist in val_gold)
    val_report = {}
    has_val_cats = all((q in val_g_map and val_g_map[q]["category_path"] in leaf2idx) for q in val_ce_qids)
    if has_val_cats:
        val_targets = np.array([leaf2idx[val_g_map[q]["category_path"]] for q in val_ce_qids], dtype=np.int64)
        val_gt_item_idx = np.array([item2idx[val_g_map[q]["item_id"]] for q in val_ce_qids], dtype=np.int64)
        val_gt_item_logits = item_logits[val_gt_item_idx]
        seen_mask = np.array([val_g_map[q]["item_id"] in train_item_set for q in val_ce_qids], dtype=bool)
        val_report = {
            "val_Q_all": eval_hierarchy_metrics(val_q_logits, val_targets, agg_mats, leaf_to_anc, temp=T_q),
            "val_I_all": eval_hierarchy_metrics(val_gt_item_logits, val_targets, agg_mats, leaf_to_anc, temp=T_i),
            "val_I_seen": eval_hierarchy_metrics(val_gt_item_logits[seen_mask], val_targets[seen_mask], agg_mats, leaf_to_anc, temp=T_i),
            "val_I_unseen": eval_hierarchy_metrics(val_gt_item_logits[~seen_mask], val_targets[~seen_mask], agg_mats, leaf_to_anc, temp=T_i),
        }
        print("Val report (calibrated):", json.dumps(val_report, indent=2))
    else:
        print("[INFO] val_gold lacks category_path for some/all queries; skipping val taxonomy accuracy printout.")

    # Save raw probability matrices (compact float32)
    np.save(out_dir / "item_probs_500.npy", item_probs)
    np.save(out_dir / "val_query_probs_500.npy", val_q_probs)
    np.save(out_dir / "test_query_probs_500.npy", test_q_probs)

    # Compute & save aligned (N, K, 20) compatibility features
    print("Building (N, K, 20) hierarchical compatibility features...")
    val_feats, feat_names = build_cat_features(val_q_probs, item_probs, val_cand_idx, agg_mats, priors)
    test_feats, _ = build_cat_features(test_q_probs, item_probs, test_cand_idx, agg_mats, priors)

    np.savez(
        out_dir / "cat_features_val.npz",
        query_ids=np.array(val_ce_qids),
        candidate_ids=val_cand_ids.astype(str),
        features=val_feats,
        feature_names=np.array(feat_names),
    )
    np.savez(
        out_dir / "cat_features_test.npz",
        query_ids=np.array(test_ce_qids),
        candidate_ids=test_cand_ids.astype(str),
        features=test_feats,
        feature_names=np.array(feat_names),
    )

    report = {
        "backbone": args.backbone,
        "taxonomy_level_sizes": [len(a) for a in anc_names],
        "n_fit": len(fit_qids),
        "n_dev": len(dev_qids),
        "dev_source": "internal" if n_dev > 0 else "val_4000",
        "T_Q": T_q,
        "T_I": T_i,
        "overlap": {
            "train_unique_items": len(train_item_set),
            "val_gt_item_seen_rate": float(np.mean(val_gt_seen)) if val_gt_seen else None,
            "val_topK_cand_seen_rate": val_cand_seen_rate,
            "test_topK_cand_seen_rate": test_cand_seen_rate,
        },
        "val_metrics": val_report,
    }
    with open(out_dir / "cat_guesser_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Done. Saved outputs under {out_dir}")


if __name__ == "__main__":
    main()

