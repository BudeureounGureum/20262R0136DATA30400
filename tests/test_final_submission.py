import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDER = PROJECT_ROOT / "scripts" / "build_final_submission.py"
VARIANTS = ("category_only", "credibility_only", "category_credibility")


class FinalSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.query_ids = ["q1", "q2"]
        self.n_reviews = 5
        self.n_candidates = 12
        self.items = [
            {"item_id": f"I{i:05d}", "title": f"Product {i}", "store": "Shop"}
            for i in range(self.n_candidates)
        ]
        self.queries = [
            {
                "query_id": query_id,
                "reviews": [
                    {
                        "text": "Product fits well",
                        "verified_purchase": True,
                        "helpful_vote": 2,
                        "rating": 5,
                    }
                    for _ in range(self.n_reviews)
                ],
            }
            for query_id in self.query_ids
        ]
        (self.root / "catalog.json").write_text(json.dumps(self.items))
        (self.root / "queries.json").write_text(json.dumps(self.queries))
        self._write_ce_logits()
        self._write_category_features()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_ce_logits(self):
        n = len(self.query_ids)
        r = self.n_reviews
        k = self.n_candidates
        np.savez(
            self.root / "ce.npz",
            query_ids=np.asarray(self.query_ids),
            rev_counts=np.full(n, r),
            orig_rev_idxs=np.tile(np.arange(r), n),
            cand_offsets=np.arange(n + 1) * k,
            cand_flat=np.tile(np.arange(k), n),
            logit_offsets=np.arange(n + 1) * r * k,
            logit_flat=np.arange(n * r * k, dtype=np.float32),
        )

    def _write_category_features(self, reverse_second_query=False):
        candidates = np.tile(
            np.asarray([item["item_id"] for item in self.items]),
            (len(self.query_ids), 1),
        )
        if reverse_second_query:
            candidates[1] = candidates[1, ::-1]
        np.savez(
            self.root / "category.npz",
            query_ids=np.asarray(self.query_ids),
            candidate_ids=candidates,
            features=np.zeros(
                (len(self.query_ids), self.n_candidates, 20), dtype=np.float32
            ),
        )

    def _write_model_bundle(self, variant):
        use_credibility = variant in ("credibility_only", "category_credibility")
        use_category = variant in ("category_only", "category_credibility")
        fold = {"tau": 1.0, "a_lse": 1.0, "a_mean": 0.1}
        if use_credibility:
            fold.update(
                {
                    "w_cred": [0.0] * 9,
                    "cred_mean": [0.0] * 3,
                    "cred_std": [1.0] * 3,
                    "cred_cont_cols": [1, 7, 8],
                }
            )
        if use_category:
            fold.update(
                {
                    "w_cat": [0.0] * 22,
                    "cat_mean": [0.0] * 22,
                    "cat_std": [1.0] * 22,
                }
            )

        model_dir = self.root / "models"
        model_dir.mkdir(exist_ok=True)
        bundle = {
            "schema_version": 1,
            "variant": variant,
            "use_credibility": use_credibility,
            "use_category": use_category,
            "clamp_mode": "none",
            "fold_models": [fold],
            "validation_metrics": {"r10": 0.5},
        }
        (model_dir / f"fold_models_{variant}.json").write_text(json.dumps(bundle))
        return model_dir

    def _run_builder(self, variant, model_dir, out_dir):
        return subprocess.run(
            [
                sys.executable,
                str(BUILDER),
                "--variant",
                variant,
                "--ce-npz",
                str(self.root / "ce.npz"),
                "--queries",
                str(self.root / "queries.json"),
                "--catalog",
                str(self.root / "catalog.json"),
                "--category-features",
                str(self.root / "category.npz"),
                "--models-dir",
                str(model_dir),
                "--out-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
        )

    def test_builds_distinct_ranked_top_ten_for_each_variant(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                out_dir = self.root / "out" / variant
                result = self._run_builder(
                    variant, self._write_model_bundle(variant), out_dir
                )
                self.assertEqual(result.returncode, 0, result.stderr)

                output_path = out_dir / f"2026952442_final_{variant}.csv"
                with output_path.open(newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([row["query_id"] for row in rows], self.query_ids)
                for row in rows:
                    predictions = [row[f"item_id_{i}"] for i in range(1, 11)]
                    self.assertEqual(len(set(predictions)), 10)
                    self.assertTrue(set(predictions) <= {item["item_id"] for item in self.items})
                    self.assertEqual(predictions[0], "I00011")

    def test_rejects_category_features_with_mismatched_candidate_order(self):
        self._write_category_features(reverse_second_query=True)
        variant = "category_credibility"
        model_dir = self._write_model_bundle(variant)
        result = self._run_builder(variant, model_dir, self.root / "out")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("candidate order mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
