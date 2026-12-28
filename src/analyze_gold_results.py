#!/usr/bin/env python3
"""
Comprehensive multi-perspective scientific evaluation against dual-annotator blind labels.
Outputs:
  - results/gold_full_analysis.json
  - results/gold_33clip_comparison.csv
"""

import csv
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_A = os.path.join(ROOT, "data", "gold_eval", "raw_submissions", "annotations_A.json")
RAW_B = os.path.join(ROOT, "data", "gold_eval", "raw_submissions", "annotations_B.json")
MANIFEST = os.path.join(ROOT, "data", "annotation_pack", "clips_manifest.json")
RESULTS_DIR = os.path.join(ROOT, "results")

sys.path.insert(0, os.path.join(ROOT, "src"))
from reconcile_annotations import window_sum_events


def pearson_r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def metrics_against(preds, gts):
    p = np.asarray(preds, float)
    g = np.asarray(gts, float)
    diff = p - g
    ad = np.abs(diff)
    return {
        "n": int(len(g)),
        "mae": round(float(ad.mean()), 3),
        "signed_bias": round(float(diff.mean()), 3),
        "median_ae": round(float(np.median(ad)), 3),
        "rmse": round(float(np.sqrt((diff ** 2).mean())), 3),
        "within_0_5": round(float((ad <= 0.5).mean()), 3),
        "within_1_0": round(float((ad <= 1.0).mean()), 3),
        "within_2_0": round(float((ad <= 2.0).mean()), 3),
        "pearson_r": round(pearson_r(p, g), 5),
    }


def main():
    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    ann_a = json.load(open(RAW_A, encoding="utf-8-sig"))["clips"]
    ann_b = json.load(open(RAW_B, encoding="utf-8-sig"))["clips"]

    # Load baselines + key neural models
    models = {}
    bm_path = os.path.join(RESULTS_DIR, "baselines_m1.json")
    if os.path.isfile(bm_path):
        brows = {r["clip_id"]: r for r in json.load(open(bm_path, encoding="utf-8"))}
        models["B-Center (unsigned)"] = {k: float(v["b_center_abs_rings"]) for k, v in brows.items()}
        models["B-Flow (Farneback)"] = {k: float(v["b_flow_net_rings"]) for k, v in brows.items()}

    key_tags = [
        "R005_direct_15k",
        "R010_2frame",
        "R014_sim2real_best",
        "SOTA_v2_ENS_3het_pre_d4_4",
        "SOTA_v2_ENS_3het_s2r_d4_4",
    ]
    split_map = {}
    for tag in key_tags:
        jp = os.path.join(RESULTS_DIR, f"real_eval_{tag}.json")
        if os.path.isfile(jp):
            d = json.load(open(jp, encoding="utf-8"))
            models[tag] = {r["clip_id"]: float(r["net_rings"]) for r in d["rows"]}
            for r in d["rows"]:
                split_map[r["clip_id"]] = r.get("split", "")

    # Build 33-clip comparison table
    comp_rows = []
    for meta in manifest:
        cid = meta["clip_id"]
        ws, we = int(meta["count_start_local"]), int(meta["count_end_local"])
        ca, cb = ann_a[cid], ann_b[cid]
        raw_a, win_a, out_a = window_sum_events(ca, ws, we, True, 0)
        raw_b, win_b, out_b = window_sum_events(cb, ws, we, True, 0)
        ra, rb = ca["rating"], cb["rating"]
        both_cnt = (meta["category"] != "demo") and (ra in ("A", "B")) and (rb in ("A", "B"))
        mean_ab = 0.5 * (win_a + win_b) if both_cnt else None
        v1 = models["R014_sim2real_best"].get(cid)
        v2 = models["SOTA_v2_ENS_3het_s2r_d4_4"].get(cid)
        comp_rows.append({
            "clip_id": cid,
            "category": meta["category"],
            "split": split_map.get(cid, ""),
            "window": f"{ws}-{we}",
            "rating_a": ra,
            "rating_b": rb,
            "raw_a": raw_a,
            "raw_b": raw_b,
            "win_a": win_a,
            "win_b": win_b,
            "diff_ab": round(abs(win_a - win_b), 2),
            "mean_ab": round(mean_ab, 2) if mean_ab is not None else "",
            "v1_R014": round(v1, 2) if v1 is not None else "",
            "v2_SOTA": round(v2, 2) if v2 is not None else "",
            "err_v1": round(v1 - mean_ab, 2) if (mean_ab is not None and v1 is not None) else "",
            "err_v2": round(v2 - mean_ab, 2) if (mean_ab is not None and v2 is not None) else "",
            "wo_cnt_a": len(ca.get("washout_intervals", [])),
            "wo_cnt_b": len(cb.get("washout_intervals", [])),
            "remarks_a": ca.get("remarks", ""),
        })

    out_csv = os.path.join(RESULTS_DIR, "gold_33clip_comparison.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    eval_cnt = [r for r in comp_rows if r["category"] != "demo" and r["rating_a"] in ("A", "B") and r["rating_b"] in ("A", "B")]
    strict_05 = [r for r in eval_cnt if r["diff_ab"] <= 0.5]
    relaxed_15 = [r for r in eval_cnt if r["diff_ab"] <= 1.5]
    unseen_cnt = [r for r in eval_cnt if r["split"] == "test_unseen"]
    no_wo_human = [r for r in eval_cnt if r["wo_cnt_a"] == 0 and r["wo_cnt_b"] == 0]

    # Compute Human-vs-Human baseline
    hvh = {
        "all_29_both_countable": metrics_against([r["win_a"] for r in eval_cnt], [r["win_b"] for r in eval_cnt]),
        "strict_05_n14": metrics_against([r["win_a"] for r in strict_05], [r["win_b"] for r in strict_05]),
        "unseen_both_countable": metrics_against([r["win_a"] for r in unseen_cnt], [r["win_b"] for r in unseen_cnt]),
    }

    analysis = {"human_vs_human": hvh, "perspectives": {}}
    perspectives = [
        ("strict_05_n14", strict_05, "mean_ab"),
        ("relaxed_15", relaxed_15, "mean_ab"),
        ("all_29_mean_ab", eval_cnt, "mean_ab"),
        ("all_29_vs_A_win", eval_cnt, "win_a"),
        ("all_29_vs_B_win", eval_cnt, "win_b"),
        ("no_human_washout", no_wo_human, "mean_ab"),
        ("unseen_mean_ab", unseen_cnt, "mean_ab"),
    ]
    for pname, subset, gt_key in perspectives:
        res = {}
        for mname, mmap in models.items():
            ps = [mmap[r["clip_id"]] for r in subset]
            gs = [float(r[gt_key]) for r in subset]
            res[mname] = metrics_against(ps, gs)
        analysis["perspectives"][pname] = res

    # Per-category MAE for R014 vs SOTA v2 on all_29_mean_ab
    per_cat = {}
    for cat in ("main_count", "extreme_geom", "static_osc", "uncountable_alert"):
        sub = [r for r in eval_cnt if r["category"] == cat]
        if sub:
            per_cat[cat] = {
                "n": len(sub),
                "human_ab_mae": round(float(np.mean([r["diff_ab"] for r in sub])), 3),
                "v1_R014": metrics_against([models["R014_sim2real_best"][r["clip_id"]] for r in sub], [float(r["mean_ab"]) for r in sub]),
                "v2_SOTA_s2r": metrics_against([models["SOTA_v2_ENS_3het_s2r_d4_4"][r["clip_id"]] for r in sub], [float(r["mean_ab"]) for r in sub]),
            }
    analysis["per_category"] = per_cat

    out_j = os.path.join(RESULTS_DIR, "gold_full_analysis.json")
    with open(out_j, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    print("=== HUMAN vs HUMAN (Active Window tol=0f) ===")
    for k, v in hvh.items():
        print(f"  {k:24s}: n={v['n']:2d}  MAE={v['mae']:.3f}  bias(A-B)={v['signed_bias']:+.3f}  <=0.5={v['within_0_5']*100:.1f}%  <=1.0={v['within_1_0']*100:.1f}%  r={v['pearson_r']:.5f}")

    print("\n=== ALL PERSPECTIVES: MAE (signed_bias) / r ===")
    for pname in ("strict_05_n14", "all_29_mean_ab", "all_29_vs_A_win", "all_29_vs_B_win", "no_human_washout", "unseen_mean_ab"):
        print(f"\n[{pname}]")
        for mname, mv in analysis["perspectives"][pname].items():
            print(f"  {mname:26s}: n={mv['n']:2d}  MAE={mv['mae']:6.3f}  bias={mv['signed_bias']:+6.3f}  med={mv['median_ae']:5.3f}  <=1.0={mv['within_1_0']*100:5.1f}%  r={mv['pearson_r']:.5f}")

    print("\n=== PER CATEGORY (all_29_mean_ab) ===")
    for cat, cv in per_cat.items():
        print(f"  {cat:18s} (n={cv['n']:2d}): Human|A-B|={cv['human_ab_mae']:.3f} | v1 MAE={cv['v1_R014']['mae']:.3f} (bias={cv['v1_R014']['signed_bias']:+.2f}) | v2 MAE={cv['v2_SOTA_s2r']['mae']:.3f} (bias={cv['v2_SOTA_s2r']['signed_bias']:+.2f})")

    print("\n=== 33-CLIP TABLE (sorted by |err_v2| desc on both-countable) ===")
    for r in sorted(eval_cnt, key=lambda x: abs(x["err_v2"]), reverse=True)[:12]:
        print(
            f"  {r['clip_id']} ({r['category'][:6]:6s} {r['split'][:4]:4s}): "
            f"A={r['win_a']:6.1f} B={r['win_b']:6.1f} (|d|={r['diff_ab']:4.1f}) mean={r['mean_ab']:6.2f} | "
            f"v1={r['v1_R014']:6.2f} ({r['err_v1']:+6.2f}) | v2={r['v2_SOTA']:6.2f} ({r['err_v2']:+6.2f}) | woA={r['wo_cnt_a']}"
        )

    print("\n=== COUNTABILITY DISPUTES (A vs B) ===")
    for r in comp_rows:
        if r["category"] != "demo" and (r["rating_a"] in ("A", "B")) != (r["rating_b"] in ("A", "B")):
            print(f"  {r['clip_id']} ({r['category']}): A={r['rating_a']}({r['win_a']}, raw={r['raw_a']}, wo={r['wo_cnt_a']}, '{r['remarks_a']}') | B={r['rating_b']}({r['win_b']}, raw={r['raw_b']}) | v2={r['v2_SOTA']}")


if __name__ == "__main__":
    main()
