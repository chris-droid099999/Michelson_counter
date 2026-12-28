#!/usr/bin/env python3
"""
One-command official evaluation script against dual-annotator Gold dataset.

Usage (once classmates return annotations_A.json & annotations_B.json):
  python src/reconcile_annotations.py --a annotations_A.json --b annotations_B.json
  python src/score_against_gold.py --gold data/gold_eval/gold_dataset.json
"""

import argparse
import csv
import glob
import json
import os
import sys
from typing import Dict, List

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_ranks = ranks[labels > 0.5].sum()
    return float((pos_ranks - len(pos) * (len(pos) + 1) * 0.5) / (len(pos) * len(neg)))


def score_model(name: str, rows_by_cid: Dict[str, Dict], gold_clips: List[Dict], net_key: str, q_key: str = "mean_q") -> Dict:
    errs, errs_unseen, dir_ok, dir_tot, within05 = [], [], 0, 0, 0
    q_scores, q_labels = [], []
    cat_errs: Dict[str, List[float]] = {}

    for g in gold_clips:
        cid = g["clip_id"]
        if cid not in rows_by_cid:
            continue
        r = rows_by_cid[cid]
        cat = g["category"]
        is_cnt = g["gold_status"] == "countable_consensus"
        q_labels.append(1.0 if is_cnt else 0.0)
        q_scores.append(float(r.get(q_key, 1.0)))

        if is_cnt and g["gold_net_count"] is not None:
            gt = float(g["gold_net_count"])
            pr = float(r.get(net_key, 0.0))
            err = abs(pr - gt)
            errs.append(err)
            cat_errs.setdefault(cat, []).append(err)
            if r.get("split") == "test_unseen":
                errs_unseen.append(err)
            if err <= 0.5:
                within05 += 1
            if abs(gt) >= 1.0:
                dir_tot += 1
                if pr * gt > 0:
                    dir_ok += 1

    out = {
        "model": name,
        "n_countable": len(errs),
        "net_mae": round(float(np.mean(errs)), 3) if errs else None,
        "unseen3_mae": round(float(np.mean(errs_unseen)), 3) if errs_unseen else None,
        "within_0_5_acc": round(within05 / len(errs), 3) if errs else None,
        "dir_acc": round(dir_ok / dir_tot, 3) if dir_tot else None,
        "uncountable_auroc": round(compute_auroc(np.array(q_scores), np.array(q_labels)), 3) if len(set(q_labels)) > 1 else None,
    }
    for c in ("main_count", "extreme_geom", "static_osc"):
        out[f"{c}_mae"] = round(float(np.mean(cat_errs[c])), 3) if c in cat_errs else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=os.path.join(ROOT_DIR, "data", "gold_eval", "gold_dataset.json"))
    ap.add_argument("--out-csv", default=os.path.join(RESULTS_DIR, "gold_leaderboard.csv"))
    args = ap.parse_args()

    if not os.path.isfile(args.gold):
        print(f"Gold file not found: {args.gold}")
        print("Run reconcile_annotations.py first once annotations_A.json & annotations_B.json arrive.")
        return 1

    with open(args.gold, "r", encoding="utf-8") as f:
        gold = json.load(f)["clips"]

    board = []
    # Baselines
    bm_path = os.path.join(RESULTS_DIR, "baselines_m1.json")
    if os.path.isfile(bm_path):
        with open(bm_path, "r", encoding="utf-8") as f:
            brows = {r["clip_id"]: r for r in json.load(f)}
        board.append(score_model("B-Center (unsigned)", brows, gold, "b_center_abs_rings", "b_center_visibility"))
        board.append(score_model("B-Flow (Farneback)", brows, gold, "b_flow_net_rings", "b_flow_valid_ratio"))

    # All neural evals
    for jp in sorted(glob.glob(os.path.join(RESULTS_DIR, "real_eval_*.json"))):
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)
        rmap = {r["clip_id"]: r for r in data["rows"]}
        board.append(score_model(data["tag"], rmap, gold, "net_rings", "mean_q"))

    if not board:
        print("No model outputs found in results/.")
        return 1

    print("\n=== Official Gold Leaderboard ===")
    cols = list(board[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(board)

    for row in board:
        print(
            f"  {row['model']:26s} | MAE={str(row['net_mae']):>6s} | Unseen3={str(row['unseen3_mae']):>6s} | "
            f"<=0.5={str(row['within_0_5_acc']):>5s} | Dir={str(row['dir_acc']):>5s} | AUROC={str(row['uncountable_auroc']):>5s}"
        )
    print(f"Saved: {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
