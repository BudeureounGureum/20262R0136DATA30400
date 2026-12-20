#!/usr/bin/env python3
"""Train and save fold-specific review-credibility/category rerankers."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.model_selection import KFold


# ---------------------------------------------------------------------------
# Flexible loaders (dense & CSR .npz shards)
# ---------------------------------------------------------------------------

def load_queries(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, List[dict]] = {}
    if isinstance(raw, list):
        for row in raw:
            qid = str(row.get("query_id", row.get("id")))
            out[qid] = row["reviews"] if isinstance(row, dict) and "reviews" in row else row
    elif isinstance(raw, dict):
        for k, row in raw.items():
            if isinstance(row, dict):
                qid = str(row.get("query_id", k))
                out[qid] = row["reviews"]
            else:
                out[str(k)] = row
    else:
        raise ValueError(f"Unsupported queries JSON type: {type(raw)}")
    return out


def load_gold_item_ids(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, str] = {}
    if isinstance(raw, list):
        for row in raw:
            qid = str(row.get("query_id", row.get("id")))
            iid = row.get("item_id", row.get("target_item_id", row.get("gold_item_id")))
            out[qid] = str(iid)
    elif isinstance(raw, dict):
        for k, row in raw.items():
            if isinstance(row, dict):
                qid = str(row.get("query_id", k))
                iid = row.get("item_id", row.get("target_item_id", row.get("gold_item_id")))
                out[qid] = str(iid)
            else:
                out[str(k)] = str(row)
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


def load_ce_shards(paths: Sequence[str]):
    """
    Merges CSR Cross-Encoder logits .npz shards with keys:
      'qury_ids', 'cand_flat', 'cand_offsets', 'logit_flat',
      'logit_offsets', 'rev_counts', 'orig_rev_idxs'
    Returns:
      qids: List[str]
      cand_ids: (N, K) '<U6' array formatted as 'IXXXXX'
      logits: (N, R, K) float32 array
      orig_rev_idxs: (N, R) int64 array
      is_overflow: None
    """
    records = {}
    qids_order: List[str] = []
    overlaps = 0
    total_converted = 0

    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)
            qid_key = "qury_ids" if "qury_ids" in keys else ("query_ids" if "query_ids" in keys else None)
            required = {"cand_flat", "cand_offsets", "logit_flat", "logit_offsets", "rev_counts", "orig_rev_idxs"}
            if qid_key is None or not required.issubset(keys):
                raise KeyError(f"{p}: expected qury_ids/query_ids + {sorted(required)}, got {sorted(keys)}")

            qids = [_decode_str(x) for x in z[qid_key]]
            n_q = len(qids)
            cand_flat = z["cand_flat"]
            cand_offsets = z["cand_offsets"]
            logit_flat = z["logit_flat"]
            logit_offsets = z["logit_offsets"]
            rev_counts_i64 = np.asarray(z["rev_counts"], dtype=np.int64)
            ridx_arr = z["orig_rev_idxs"]

            if len(cand_offsets) != n_q + 1 or len(logit_offsets) != n_q + 1 or len(rev_counts_i64) != n_q:
                raise ValueError(
                    f"{p}: shape mismatch for n_q={n_q}: "
                    f"cand_offsets={cand_offsets.shape}, logit_offsets={logit_offsets.shape}, rev_counts={rev_counts_i64.shape}"
                )
            if (rev_counts_i64 < 0).any():
                raise ValueError(f"{p}: negative entry in rev_counts")

            if ridx_arr.ndim == 1:
                total_revs = int(rev_counts_i64.sum())
                if len(ridx_arr) != total_revs:
                    raise ValueError(f"{p}: 1D orig_rev_idxs len={len(ridx_arr)} != sum(rev_counts)={total_revs}")
                rev_offsets = np.concatenate(([0], np.cumsum(rev_counts_i64)))
            elif ridx_arr.ndim == 2:
                if ridx_arr.shape[0] != n_q:
                    raise ValueError(f"{p}: 2D orig_rev_idxs shape={ridx_arr.shape} incompatible with n_q={n_q}")
                rev_offsets = None
            else:
                raise ValueError(f"{p}: unsupported orig_rev_idxs ndim={ridx_arr.ndim}")

            for i, qid in enumerate(qids):
                c0, c1 = int(cand_offsets[i]), int(cand_offsets[i + 1])
                l0, l1 = int(logit_offsets[i]), int(logit_offsets[i + 1])
                nr = int(rev_counts_i64[i])
                nc = c1 - c0
                if c0 < 0 or c1 < c0 or c1 > len(cand_flat):
                    raise ValueError(f"{p}: invalid cand_offsets[{i}:{i+2}]=({c0}, {c1}) for len={len(cand_flat)}")
                if l0 < 0 or l1 < l0 or l1 > len(logit_flat):
                    raise ValueError(f"{p}: invalid logit_offsets[{i}:{i+2}]=({l0}, {l1}) for len={len(logit_flat)}")
                if (l1 - l0) != nr * nc:
                    raise ValueError(
                        f"{p}: query {qid} logit span {l1 - l0} != rev_counts*n_cands ({nr}*{nc}={nr*nc})"
                    )
                if qid in records:
                    overlaps += 1
                    continue

                if rev_offsets is not None:
                    ridx = np.asarray(ridx_arr[int(rev_offsets[i]):int(rev_offsets[i + 1])], dtype=np.int64)
                else:
                    if nr > ridx_arr.shape[1]:
                        raise ValueError(f"{p}: query {qid} nr={nr} > orig_rev_idxs.shape[1]={ridx_arr.shape[1]}")
                    ridx = np.asarray(ridx_arr[i, :nr], dtype=np.int64)

                c_norm, n_conv = _normalize_cand_slice(cand_flat[c0:c1])
                total_converted += n_conv
                mat = np.asarray(logit_flat[l0:l1], dtype=np.float32).reshape(nr, nc)
                records[qid] = (c_norm, mat, ridx)
                qids_order.append(qid)

    if not qids_order:
        raise ValueError("No queries loaded from CE shards")
    shapes_rk = {(records[q][1].shape[0], records[q][1].shape[1]) for q in qids_order}
    if len(shapes_rk) != 1:
        raise ValueError(f"Non-uniform (R, K) shapes across queries: {sorted(shapes_rk)}")
    cand_ids = np.stack([records[q][0] for q in qids_order], axis=0).astype(f"<U{1 + ITEM_ID_WIDTH}")
    logits = np.stack([records[q][1] for q in qids_order], axis=0).astype(np.float32)
    orig_rev_idxs = np.stack([records[q][2] for q in qids_order], axis=0).astype(np.int64)

    if not np.isfinite(logits).all():
        bad = int((~np.isfinite(logits)).sum())
        raise ValueError(f"Non-finite values detected in CE logits: {bad}")
    if (orig_rev_idxs < 0).any():
        raise ValueError("Negative index detected in orig_rev_idxs")
    if total_converted:
        print(f"[INFO] Normalized {total_converted} numeric candidate ID(s) to IXXXXX format.")
    print(f"Loaded {len(qids_order)} queries from {len(paths)} shard(s) | shape={logits.shape} | overlaps_skipped={overlaps}")
    return qids_order, cand_ids, logits, orig_rev_idxs, None


def load_aligned_cat_features(path: str, expected_qids: Sequence[str], expected_cands: np.ndarray) -> np.ndarray:
    """Loads (N, K, 20) features, strictly aligning row/query order & verifying candidate IDs."""
    z = np.load(path, allow_pickle=False)
    qids = [str(x) for x in z["query_ids"]]
    cands = z["candidate_ids"].astype(str)
    feats = z["features"].astype(np.float32)
    q2i = {q: i for i, q in enumerate(qids)}
    out = np.empty((len(expected_qids), expected_cands.shape[1], feats.shape[2]), dtype=np.float32)
    for row_i, q in enumerate(expected_qids):
        if q not in q2i:
            raise KeyError(f"{path}: missing query_id {q}")
        src_i = q2i[q]
        if not np.array_equal(cands[src_i], expected_cands[row_i]):
            raise ValueError(f"{path}: candidate order mismatch on query_id {q}")
        out[row_i] = feats[src_i]
    return out


def expand_cat_features(f20: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Drops bare query-constant cols (16=H_Q_norm, 18=maxp_Q) that have zero gradient
    in listwise softmax, and adds 4 confidence-gated interactions.
    """
    keep_idx = list(range(16)) + [17, 19]
    base = f20[:, :, keep_idx]
    conf_q = 1.0 - f20[:, :, 16:17]
    gated = np.concatenate([
        f20[:, :, 13:14] * conf_q,  # log_dot_L4 * (1 - H_Q)
        f20[:, :, 14:15] * conf_q,  # pmi_L4     * (1 - H_Q)
        f20[:, :, 15:16] * conf_q,  # cos_L4     * (1 - H_Q)
        f20[:, :, 10:11] * conf_q,  # pmi_L3     * (1 - H_Q)
    ], axis=-1)
    names = []
    for d in range(1, 5):
        names.extend([f"dot_L{d}", f"log_dot_L{d}", f"pmi_L{d}", f"cos_L{d}"])
    names.extend(["H_I_norm", "maxp_I", "log_dot_L4*confQ", "pmi_L4*confQ", "cos_L4*confQ", "pmi_L3*confQ"])
    return np.concatenate([base, gated], axis=-1).astype(np.float32), names


def load_optional_s1_scores(path: str, qids: Sequence[str], cand_ids: np.ndarray) -> np.ndarray:
    """Loads optional Stage-1 scores (e.g., ColBERT/BM25) aligned to cand_ids, z-scored per query."""
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    sqids = [str(x) for x in z["query_ids"]]
    ck = next(k for k in ("candidate_ids", "cand_ids", "item_ids") if k in keys)
    sk = next(k for k in ("scores", "logits", "raw_scores") if k in keys)
    scands = z[ck].astype(str)
    svals = z[sk].astype(np.float32)
    q2i = {q: i for i, q in enumerate(sqids)}
    out = np.zeros(cand_ids.shape, dtype=np.float32)
    for i, q in enumerate(qids):
        si = q2i[q]
        id2sc = dict(zip(scands[si], svals[si]))
        row = np.array([id2sc.get(c, 0.0) for c in cand_ids[i]], dtype=np.float32)
        sd = float(row.std())
        out[i] = (row - float(row.mean())) / (sd if sd > 1e-6 else 1.0)
    return out[:, :, None]


# ---------------------------------------------------------------------------
# Review credibility features & variance diagnostics
# ---------------------------------------------------------------------------

def build_cred_features(
    qids: Sequence[str],
    queries_map: Dict[str, List[dict]],
    logits: np.ndarray,
    orig_rev_idxs: np.ndarray,
    is_overflow: Optional[np.ndarray],
) -> Tuple[np.ndarray, List[str], List[int]]:
    N, R, _ = logits.shape
    names = [
        "verified_purchase", "log1p_helpful",
        "rating_1", "rating_2", "rating_3", "rating_4", "rating_5",
        "log1p_rev_len", "logit_std_c",
    ]
    cont_cols = [1, 7, 8]
    if is_overflow is not None:
        names.append("is_overflow_rate")
        cont_cols.append(9)

    X = np.zeros((N, R, len(names)), dtype=np.float32)
    for i, q in enumerate(qids):
        revs = queries_map[q]
        for r in range(R):
            rv = revs[int(orig_rev_idxs[i, r])]
            vp = 1.0 if bool(rv.get("verified_purchase", False)) else 0.0
            hv = float(rv.get("helpful_vote", 0) or 0)
            hv = max(hv, 0.0)
            rt = rv.get("rating", None)
            txt = str(rv.get("text", "") or "")

            X[i, r, 0] = vp
            X[i, r, 1] = math.log1p(hv)
            if rt is not None and not (isinstance(rt, float) and math.isnan(rt)):
                b = int(round(max(1.0, min(5.0, float(rt)))))
                X[i, r, 1 + b] = 1.0
            X[i, r, 7] = math.log1p(len(txt))
            X[i, r, 8] = float(logits[i, r].std())
            if is_overflow is not None:
                X[i, r, 9] = float(is_overflow[i, r].mean())
    return X, names, cont_cols


def print_within_query_diagnostics(X: np.ndarray, names: Sequence[str], split_name: str) -> dict:
    print(f"\n--- Within-query review feature variance ({split_name}, N={X.shape[0]}) ---")
    stats = {}
    for j, nm in enumerate(names):
        vals = X[:, :, j]
        w_std = vals.std(axis=1)
        const_frac = float((w_std < 1e-8).mean())
        stats[nm] = {
            "global_mean": round(float(vals.mean()), 4),
            "mean_within_q_std": round(float(w_std.mean()), 4),
            "frac_queries_constant": round(const_frac, 4),
        }
        print(f"  {nm:18s}: mean={vals.mean():6.3f} | within_q_std={w_std.mean():6.3f} | constant_q={const_frac*100:5.1f}%")
    return stats


# ---------------------------------------------------------------------------
# Stage-3 Reranker & CV training
# ---------------------------------------------------------------------------

class Stage3Reranker(nn.Module):
    def __init__(self, f_cred: int = 0, f_cat: int = 0, clamp_mode: str = "none"):
        super().__init__()
        self.use_cred = f_cred > 0
        self.use_cat = f_cat > 0
        self.clamp_mode = clamp_mode
        # tau = softplus(theta_tau) + 0.1; init at tau = 1.0
        self.theta_tau = nn.Parameter(torch.tensor(math.log(math.expm1(0.9))))
        self.a_lse = nn.Parameter(torch.tensor(1.0))
        self.a_mean = nn.Parameter(torch.tensor(0.0))
        if clamp_mode == "learnable":
            self.theta_c = nn.Parameter(torch.tensor(math.log(math.expm1(7.0))))
        if self.use_cred:
            self.w_cred = nn.Parameter(torch.zeros(f_cred))
        if self.use_cat:
            self.w_cat = nn.Parameter(torch.zeros(f_cat))

    def forward(
        self,
        logits: torch.Tensor,
        x_cred: Optional[torch.Tensor] = None,
        f_cat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.clamp_mode == "fixed4":
            x = 4.0 * torch.tanh(logits / 4.0)
        elif self.clamp_mode == "learnable":
            c_cap = F.softplus(self.theta_c) + 1.0
            x = c_cap * torch.tanh(logits / c_cap)
        else:
            x = logits

        tau = F.softplus(self.theta_tau) + 0.1
        if self.use_cred:
            log_pi = F.log_softmax(x_cred @ self.w_cred, dim=-1)
            pi = log_pi.exp()
        else:
            R = logits.shape[1]
            log_pi = logits.new_full((logits.shape[0], R), -math.log(R))
            pi = logits.new_full((logits.shape[0], R), 1.0 / R)

        s_lse = tau * torch.logsumexp(x / tau + log_pi.unsqueeze(-1), dim=1)
        s_mean = (pi.unsqueeze(-1) * x).sum(dim=1)
        scores = self.a_lse * s_lse + self.a_mean * s_mean
        if self.use_cat:
            scores = scores + (f_cat @ self.w_cat)
        return scores


def fit_apply_cred_std(x_tr, x_ev, cont_cols, x_te=None):
    mean = x_tr[:, :, cont_cols].mean(axis=(0, 1), keepdims=True)
    std = x_tr[:, :, cont_cols].std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)

    def tx(a):
        b = a.copy()
        b[:, :, cont_cols] = np.clip((b[:, :, cont_cols] - mean) / std, -8.0, 8.0)
        return b

    return tx(x_tr), tx(x_ev), (tx(x_te) if x_te is not None else None)


def fit_apply_cat_std(c_tr, c_ev, c_te=None):
    mean = c_tr.mean(axis=(0, 1), keepdims=True)
    std = c_tr.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)

    def tx(a):
        return np.clip((a - mean) / std, -8.0, 8.0)

    return tx(c_tr), tx(c_ev), (tx(c_te) if c_te is not None else None)


def train_one_model(
    l_tr, y_tr,
    x_tr, c_tr,
    l2: float,
    use_cred: bool,
    use_cat: bool,
    clamp_mode: str,
    steps: int = 350,
    lr: float = 0.05,
    seed: int = 42,
) -> Stage3Reranker:
    torch.manual_seed(seed)
    f_cred = x_tr.shape[-1] if use_cred else 0
    f_cat = c_tr.shape[-1] if use_cat else 0
    model = Stage3Reranker(f_cred=f_cred, f_cat=f_cat, clamp_mode=clamp_mode)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    lt = torch.from_numpy(l_tr)
    yt = torch.from_numpy(y_tr).long()
    xt = torch.from_numpy(x_tr) if use_cred else None
    ct = torch.from_numpy(c_tr) if use_cat else None

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        sc = model(lt, xt, ct)
        loss = F.cross_entropy(sc, yt)
        reg = 0.0
        if use_cred:
            reg = reg + l2 * model.w_cred.pow(2).sum()
        if use_cat:
            reg = reg + l2 * model.w_cat.pow(2).sum()
        (loss + reg).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    return model


def eval_ranking(scores: np.ndarray, gt_idx: np.ndarray) -> dict:
    order = np.argsort(-scores, axis=-1, kind="stable")
    n = len(gt_idx)
    r1 = np.zeros(n, dtype=np.int32)
    r5 = np.zeros(n, dtype=np.int32)
    r10 = np.zeros(n, dtype=np.int32)
    rr10 = np.zeros(n, dtype=np.float64)
    hit50 = gt_idx >= 0
    for i in range(n):
        if gt_idx[i] < 0:
            continue
        pos = int(np.where(order[i] == gt_idx[i])[0][0])
        if pos < 1:
            r1[i] = 1
        if pos < 5:
            r5[i] = 1
        if pos < 10:
            r10[i] = 1
            rr10[i] = 1.0 / (pos + 1)
    nll = float(F.cross_entropy(torch.from_numpy(scores[hit50]), torch.from_numpy(gt_idx[hit50]).long()).item())
    return {
        "r1": float(r1.mean()),
        "r5": float(r5.mean()),
        "r10": float(r10.mean()),
        "mrr10": float(rr10.mean()),
        "oracle_r50": float(hit50.mean()),
        "nll_hit50": nll,
        "hits10": r10,
    }


def mcnemar_vs(hits_cand: np.ndarray, hits_ref: np.ndarray) -> dict:
    wins = int(((hits_cand == 1) & (hits_ref == 0)).sum())
    losses = int(((hits_cand == 0) & (hits_ref == 1)).sum())
    disc = wins + losses
    pval = float(binomtest(wins, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {"wins": wins, "losses": losses, "net": wins - losses, "p_exact": pval}


def run_cv_variant(
    name: str,
    use_cred: bool,
    use_cat: bool,
    logits_val: np.ndarray,
    gt_idx: np.ndarray,
    x_cred_val: np.ndarray,
    cont_cols: List[int],
    f_cat_val: Optional[np.ndarray],
    splits,
    l2_grid: Sequence[float],
    clamp_mode: str,
    seed: int,
):
    N_val, _, K = logits_val.shape
    oof_scores = np.zeros((N_val, K), dtype=np.float32)
    chosen_l2s = []
    fold_params = []

    for fold_i, (tr_idx, ev_idx) in enumerate(splits):
        tr_hit = tr_idx[gt_idx[tr_idx] >= 0]

        # Inner 80/20 split inside tr_hit for leak-free L2 selection
        if (use_cred or use_cat) and len(l2_grid) > 1:
            rng = np.random.default_rng(seed + fold_i)
            perm = rng.permutation(len(tr_hit))
            n_in_ev = max(1, int(0.2 * len(tr_hit)))
            in_ev = tr_hit[perm[:n_in_ev]]
            in_tr = tr_hit[perm[n_in_ev:]]
            xi_tr, xi_ev, _ = fit_apply_cred_std(x_cred_val[in_tr], x_cred_val[in_ev], cont_cols)
            ci_tr, ci_ev, _ = fit_apply_cat_std(f_cat_val[in_tr], f_cat_val[in_ev]) if use_cat else (None, None, None)

            best_l2, best_nll = l2_grid[0], float("inf")
            for l2 in l2_grid:
                m_in = train_one_model(
                    logits_val[in_tr], gt_idx[in_tr], xi_tr, ci_tr,
                    l2=l2, use_cred=use_cred, use_cat=use_cat,
                    clamp_mode=clamp_mode, seed=seed + fold_i,
                )
                with torch.no_grad():
                    sc = m_in(
                        torch.from_numpy(logits_val[in_ev]),
                        torch.from_numpy(xi_ev) if use_cred else None,
                        torch.from_numpy(ci_ev) if use_cat else None,
                    )
                    nll = float(F.cross_entropy(sc, torch.from_numpy(gt_idx[in_ev]).long()).item())
                if nll < best_nll:
                    best_nll = nll
                    best_l2 = l2
        else:
            best_l2 = l2_grid[0]
        chosen_l2s.append(best_l2)

        # Refit on full outer train fold (hit50 subset)
        x_tr_s, x_ev_s, _ = fit_apply_cred_std(x_cred_val[tr_hit], x_cred_val[ev_idx], cont_cols)
        if use_cat:
            c_tr_s, c_ev_s, _ = fit_apply_cat_std(f_cat_val[tr_hit], f_cat_val[ev_idx])
        else:
            c_tr_s = c_ev_s = None

        model = train_one_model(
            logits_val[tr_hit], gt_idx[tr_hit], x_tr_s, c_tr_s,
            l2=best_l2, use_cred=use_cred, use_cat=use_cat,
            clamp_mode=clamp_mode, seed=seed + fold_i,
        )
        with torch.no_grad():
            sc_ev = model(
                torch.from_numpy(logits_val[ev_idx]),
                torch.from_numpy(x_ev_s) if use_cred else None,
                torch.from_numpy(c_ev_s) if use_cat else None,
            ).numpy()

        oof_scores[ev_idx] = sc_ev
        pdict = {
            "tau": float(F.softplus(model.theta_tau).item() + 0.1),
            "a_lse": float(model.a_lse.item()),
            "a_mean": float(model.a_mean.item()),
            "l2": float(best_l2),
        }
        if clamp_mode == "learnable":
            pdict["c_cap"] = float(F.softplus(model.theta_c).item() + 1.0)
        if use_cred:
            pdict["w_cred"] = model.w_cred.detach().numpy().tolist()
            cred_mean = x_cred_val[tr_hit][:, :, cont_cols].mean(axis=(0, 1))
            cred_std = x_cred_val[tr_hit][:, :, cont_cols].std(axis=(0, 1))
            pdict["cred_mean"] = cred_mean.tolist()
            pdict["cred_std"] = np.where(cred_std < 1e-6, 1.0, cred_std).tolist()
            pdict["cred_cont_cols"] = list(cont_cols)
        if use_cat:
            pdict["w_cat"] = model.w_cat.detach().numpy().tolist()
            cat_mean = f_cat_val[tr_hit].mean(axis=(0, 1))
            cat_std = f_cat_val[tr_hit].std(axis=(0, 1))
            pdict["cat_mean"] = cat_mean.tolist()
            pdict["cat_std"] = np.where(cat_std < 1e-6, 1.0, cat_std).tolist()
        fold_params.append(pdict)

    metrics = eval_ranking(oof_scores, gt_idx)
    return metrics, oof_scores, fold_params, chosen_l2s


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--val-ce-npz", type=Path, default=root / "processed_data/val_ce_merged_logits.npz")
    parser.add_argument("--val-queries", type=Path, default=root / "val_data/validation_queries.json")
    parser.add_argument("--val-gold", type=Path, default=root / "data/train_gold.json")
    parser.add_argument("--cat-val-npz", type=Path, default=root / "processed_data/cat_guesser/cat_features_val.npz")
    parser.add_argument(
        "--variant",
        choices=("category_only", "credibility_only", "category_credibility"),
        default="category_credibility",
    )
    parser.add_argument("--out-dir", type=Path, default=root / "processed_data/credibility")
    parser.add_argument("--clamp-mode", choices=("none", "fixed4", "learnable"), default="none")
    parser.add_argument("--l2-grid", type=float, nargs="+", default=(1e-4, 1e-3, 1e-2, 1e-1, 1.0))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    qids, cand_ids, logits, review_indices, _ = load_ce_shards([str(args.val_ce_npz)])
    gold = load_gold_item_ids(str(args.val_gold))
    gt_idx = np.full(len(qids), -1, dtype=np.int64)
    gt_ids = []
    for row_i, query_id in enumerate(qids):
        target = gold[query_id]
        gt_ids.append(target)
        match = np.flatnonzero(cand_ids[row_i] == target)
        if match.size:
            gt_idx[row_i] = int(match[0])
    print(f"Validation candidate recall: {(gt_idx >= 0).mean():.4f}")

    query_map = load_queries(str(args.val_queries))
    x_cred, cred_names, cont_cols = build_cred_features(
        qids, query_map, logits, review_indices, None
    )
    use_cred = args.variant in ("credibility_only", "category_credibility")
    use_cat = args.variant in ("category_only", "category_credibility")
    f_cat = None
    cat_names = []
    if use_cat:
        cat_raw = load_aligned_cat_features(str(args.cat_val_npz), qids, cand_ids)
        f_cat, cat_names = expand_cat_features(cat_raw)

    splits = list(
        KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed).split(
            np.arange(len(qids))
        )
    )
    metrics, oof_scores, fold_models, chosen_l2s = run_cv_variant(
        name=args.variant,
        use_cred=use_cred,
        use_cat=use_cat,
        logits_val=logits,
        gt_idx=gt_idx,
        x_cred_val=x_cred,
        cont_cols=cont_cols,
        f_cat_val=f_cat,
        splits=splits,
        l2_grid=args.l2_grid,
        clamp_mode=args.clamp_mode,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / f"fold_models_{args.variant}.json"
    payload = {
        "schema_version": 1,
        "variant": args.variant,
        "use_credibility": use_cred,
        "use_category": use_cat,
        "clamp_mode": args.clamp_mode,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "l2_grid": list(args.l2_grid),
        "credibility_feature_names": cred_names,
        "credibility_continuous_columns": cont_cols,
        "category_feature_names": cat_names,
        "fold_models": fold_models,
        "validation_metrics": {
            key: value for key, value in metrics.items() if key != "hits10"
        },
        "chosen_l2": chosen_l2s,
    }
    model_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    oof_path = args.out_dir / f"oof_{args.variant}.npz"
    np.savez_compressed(
        oof_path,
        query_ids=np.asarray(qids),
        candidate_ids=cand_ids,
        scores=oof_scores,
        gold_item_ids=np.asarray(gt_ids),
    )
    print(f"OOF Recall@10: {metrics['r10']:.4f} | MRR@10: {metrics['mrr10']:.4f}")
    print(f"Saved fold weights and feature scalers -> {model_path}")
    print(f"Saved out-of-fold predictions -> {oof_path}")


if __name__ == "__main__":
    main()