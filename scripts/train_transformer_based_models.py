#!/usr/bin/env python3
"""Run one selected training stage from the transformer-model notebook."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "train_transformer_based_models.ipynb"
COMMON_CELLS = (4, 6, 8, 10, 12, 14)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        choices=("bi_encoder", "late_interaction_encoder", "cross_encoder"),
    )
    return parser


def execute_cell(notebook: dict[str, Any], index: int, namespace: dict[str, Any]) -> None:
    cell = notebook["cells"][index]
    if cell.get("cell_type") != "code":
        raise ValueError(f"Notebook cell {index} is not executable code")
    source = "".join(cell.get("source", []))
    exec(compile(source, f"{NOTEBOOK}:cell-{index}", "exec"), namespace)


def main() -> None:
    args = build_parser().parse_args()
    if not NOTEBOOK.is_file():
        raise FileNotFoundError(f"Training notebook not found: {NOTEBOOK}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.chdir(ROOT)

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for cell_index in COMMON_CELLS:
        execute_cell(notebook, cell_index, namespace)

    artifacts = ROOT / "checkpoints" / "artifacts"
    needs_bi_prerequisite = args.model == "cross_encoder" and not all(
        (artifacts / name).is_file()
        for name in ("stage1_val_candidates.json", "bi_train_hard_negs.json")
    )
    namespace["RUN_BI_ENCODER"] = args.model == "bi_encoder" or needs_bi_prerequisite
    namespace["RUN_LATE_INTERACTION"] = args.model == "late_interaction_encoder"
    namespace["RUN_CROSS_ENCODER"] = args.model == "cross_encoder"

    if args.model == "cross_encoder" and needs_bi_prerequisite:
        print("Training the Bi-Encoder first to create Cross-Encoder training artifacts.")
        selected_cells = (16, 20)
    else:
        selected_cells = {
            "bi_encoder": (16,),
            "late_interaction_encoder": (18,),
            "cross_encoder": (20,),
        }[args.model]
    for cell_index in selected_cells:
        execute_cell(notebook, cell_index, namespace)

    execute_cell(notebook, 22, namespace)


if __name__ == "__main__":
    main()
