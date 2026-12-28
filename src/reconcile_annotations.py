#!/usr/bin/env python3
"""
Reconcile dual-annotator blind labeling exports (annotations_A.json, annotations_B.json)
against clips_manifest.json with optional active-window event alignment.

Produces:
  - gold_dataset.json / gold_dataset.csv  (consensus countable + consensus uncountable)
  - arbitration_queue.csv                 (disputed clips needing lead review)
"""

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from typing import Dict, List, Tuple


def intervals_iou(a_list: List[Dict], b_list: List[Dict], clip_bounds: Tuple[int, int] = None) -> float:
    set_a = set()
    set_b = set()
    for iv in a_list:
        s, e = int(iv["start_local_frame"]), int(iv["end_local_frame"])
        lo, hi = min(s, e), max(s, e)
        if clip_bounds is not None:
            lo = max(lo, clip_bounds[0])
            hi = min(hi, clip_bounds[1])
        if lo <= hi:
            set_a.update(range(lo, hi + 1))
    for iv in b_list:
        s, e = int(iv["start_local_frame"]), int(iv["end_local_frame"])
        lo, hi = min(s, e), max(s, e)
        if clip_bounds is not None:
            lo = max(lo, clip_bounds[0])
            hi = min(hi, clip_bounds[1])
        if lo <= hi:
            set_b.update(range(lo, hi + 1))
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 1.0


def window_sum_events(clip_obj: Dict, ws: int, we: int, window_filter: bool, boundary_tol: int) -> Tuple[float, float, int]:
    raw_net = float(clip_obj.get("net_count", 0.0))
    events = clip_obj.get("events", []) or []
    if not window_filter:
        return raw_net, raw_net, 0
    if not events:
        # Preserve synthetic unit-test clips where events are omitted but net_count is given
        return raw_net, raw_net, 0
    lo, hi = ws - boundary_tol, we + boundary_tol
    in_sum = 0.0
    out_cnt = 0
    for ev in events:
        lf = int(ev.get("local_frame", -1))
        d = float(ev.get("delta", 0.0))
        if lo <= lf <= hi:
            in_sum += d
        else:
            out_cnt += 1
    return raw_net, round(in_sum, 4), out_cnt


def pearson_r(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if (dx > 0 and dy > 0) else 0.0


def reconcile(
    manifest: List[Dict],
    ann_a: Dict,
    ann_b: Dict,
    out_dir: str,
    window_filter: bool = True,
    boundary_tol: int = 2,
    tol_diff: float = 0.5,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    clips_a = ann_a.get("clips", {})
    clips_b = ann_b.get("clips", {})

    gold_entries: List[Dict] = []
    arb_entries: List[Dict] = []

    countable_diffs: List[float] = []
    countable_na: List[float] = []
    countable_nb: List[float] = []
    raw_diffs: List[float] = []
    rating_agree = 0
    eval_total = 0
    washout_ious: List[float] = []
    total_out_a = 0
    total_out_b = 0

    for meta in manifest:
        cid = meta["clip_id"]
        if meta["category"] == "demo":
            continue
        eval_total += 1
        ca = clips_a.get(cid, {})
        cb = clips_b.get(cid, {})

        ws = int(meta["count_start_local"])
        we = int(meta["count_end_local"])
        ra = (ca.get("rating") or "").strip().upper()
        rb = (cb.get("rating") or "").strip().upper()

        raw_na, na, out_a = window_sum_events(ca, ws, we, window_filter, boundary_tol)
        raw_nb, nb, out_b = window_sum_events(cb, ws, we, window_filter, boundary_tol)
        total_out_a += out_a
        total_out_b += out_b

        wo_a = ca.get("washout_intervals", []) or []
        wo_b = cb.get("washout_intervals", []) or []
        bounds = (ws, we) if window_filter else None
        iou = intervals_iou(wo_a, wo_b, clip_bounds=bounds)

        if ra and rb and ra == rb:
            rating_agree += 1
        if wo_a or wo_b:
            washout_ious.append(iou)

        # Decision rules
        if not ra or not rb:
            arb_entries.append(_make_arb_row(meta, ra, rb, raw_na, raw_nb, na, nb, out_a, out_b, iou, "missing_rating", ca, cb))
            continue

        a_cnt = ra in ("A", "B")
        b_cnt = rb in ("A", "B")

        if not a_cnt and not b_cnt:
            gold_entries.append({
                "clip_id": cid,
                "category": meta["category"],
                "source_video": meta["source_video"],
                "count_start_local": ws,
                "count_end_local": we,
                "gold_status": "uncountable_consensus",
                "gold_net_count": None,
                "rating_a": ra,
                "rating_b": rb,
                "raw_net_a": raw_na,
                "raw_net_b": raw_nb,
                "net_a": na,
                "net_b": nb,
                "out_win_a": out_a,
                "out_win_b": out_b,
                "diff": None,
                "washout_iou": round(iou, 3),
                "washout_intervals_a": wo_a,
                "washout_intervals_b": wo_b,
            })
        elif a_cnt != b_cnt:
            arb_entries.append(_make_arb_row(meta, ra, rb, raw_na, raw_nb, na, nb, out_a, out_b, iou, "countability_conflict", ca, cb))
        else:
            diff = abs(na - nb)
            countable_diffs.append(diff)
            countable_na.append(na)
            countable_nb.append(nb)
            raw_diffs.append(abs(raw_na - raw_nb))
            sign_mismatch = (abs(na) >= 1.0 and abs(nb) >= 1.0 and (na * nb < 0))
            if diff <= tol_diff and not sign_mismatch:
                gold_entries.append({
                    "clip_id": cid,
                    "category": meta["category"],
                    "source_video": meta["source_video"],
                    "count_start_local": ws,
                    "count_end_local": we,
                    "gold_status": "countable_consensus",
                    "gold_net_count": round(0.5 * (na + nb), 2),
                    "rating_a": ra,
                    "rating_b": rb,
                    "raw_net_a": raw_na,
                    "raw_net_b": raw_nb,
                    "net_a": na,
                    "net_b": nb,
                    "out_win_a": out_a,
                    "out_win_b": out_b,
                    "diff": round(diff, 2),
                    "washout_iou": round(iou, 3),
                    "events_a": ca.get("events", []),
                    "events_b": cb.get("events", []),
                    "washout_intervals_a": wo_a,
                    "washout_intervals_b": wo_b,
                })
            else:
                reason = "sign_mismatch" if sign_mismatch else f"diff={diff:.2f}"
                arb_entries.append(_make_arb_row(meta, ra, rb, raw_na, raw_nb, na, nb, out_a, out_b, iou, reason, ca, cb))

    mae = sum(countable_diffs) / len(countable_diffs) if countable_diffs else 0.0
    raw_mae = sum(raw_diffs) / len(raw_diffs) if raw_diffs else 0.0
    agree_05 = sum(1 for d in countable_diffs if d <= 0.5) / len(countable_diffs) if countable_diffs else 0.0
    agree_10 = sum(1 for d in countable_diffs if d <= 1.0) / len(countable_diffs) if countable_diffs else 0.0
    r_val = pearson_r(countable_na, countable_nb)
    r_agree = rating_agree / eval_total if eval_total else 0.0
    mean_wo_iou = sum(washout_ious) / len(washout_ious) if washout_ious else 1.0

    summary = {
        "window_filter": window_filter,
        "boundary_tol": boundary_tol,
        "tol_diff": tol_diff,
        "total_eval_clips": eval_total,
        "n_both_countable": len(countable_diffs),
        "gold_count": len(gold_entries),
        "gold_countable": sum(1 for g in gold_entries if g["gold_status"] == "countable_consensus"),
        "gold_uncountable": sum(1 for g in gold_entries if g["gold_status"] == "uncountable_consensus"),
        "arbitration_count": len(arb_entries),
        "out_of_window_events_a": total_out_a,
        "out_of_window_events_b": total_out_b,
        "raw_countable_pair_mae": round(raw_mae, 3),
        "countable_pair_mae": round(mae, 3),
        "countable_pearson_r": round(r_val, 5),
        "countable_within_0_5_rate": round(agree_05, 3),
        "countable_within_1_0_rate": round(agree_10, 3),
        "exact_rating_agree_rate": round(r_agree, 3),
        "mean_washout_iou": round(mean_wo_iou, 3),
    }

    with open(os.path.join(out_dir, "gold_dataset.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "clips": gold_entries}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "gold_dataset.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id", "category", "source_video", "gold_status", "gold_net_count",
                "rating_a", "rating_b", "raw_net_a", "raw_net_b", "net_a", "net_b",
                "out_win_a", "out_win_b", "diff", "washout_iou",
            ],
        )
        w.writeheader()
        for g in gold_entries:
            w.writerow({k: g.get(k) for k in w.fieldnames})

    with open(os.path.join(out_dir, "arbitration_queue.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id", "category", "source_video", "reason", "rating_a", "rating_b",
                "raw_net_a", "raw_net_b", "net_a", "net_b", "out_win_a", "out_win_b",
                "washout_iou", "remarks_a", "remarks_b",
            ],
        )
        w.writeheader()
        w.writerows(arb_entries)

    return summary


def _make_arb_row(
    meta: Dict, ra: str, rb: str, raw_na: float, raw_nb: float,
    na: float, nb: float, out_a: int, out_b: int, iou: float,
    reason: str, ca: Dict, cb: Dict,
) -> Dict:
    return {
        "clip_id": meta["clip_id"],
        "category": meta["category"],
        "source_video": meta["source_video"],
        "reason": reason,
        "rating_a": ra,
        "rating_b": rb,
        "raw_net_a": raw_na,
        "raw_net_b": raw_nb,
        "net_a": na,
        "net_b": nb,
        "out_win_a": out_a,
        "out_win_b": out_b,
        "washout_iou": round(iou, 3),
        "remarks_a": ca.get("remarks", ""),
        "remarks_b": cb.get("remarks", ""),
    }


def run_self_test() -> int:
    manifest = [
        {"clip_id": "DEMO_00", "category": "demo", "source_video": "v0.mp4", "count_start_local": 30, "count_end_local": 270},
        {"clip_id": "C01", "category": "main_count", "source_video": "v1.mp4", "count_start_local": 30, "count_end_local": 240},
        {"clip_id": "C02", "category": "main_count", "source_video": "v1.mp4", "count_start_local": 30, "count_end_local": 240},
        {"clip_id": "C03", "category": "uncountable_alert", "source_video": "v2.mp4", "count_start_local": 30, "count_end_local": 240},
        {"clip_id": "C04", "category": "uncountable_alert", "source_video": "v3.mp4", "count_start_local": 30, "count_end_local": 240},
    ]
    ann_a = {"clips": {
        "C01": {"rating": "A", "net_count": 10.0, "events": [], "washout_intervals": []},
        "C02": {"rating": "A", "net_count": 12.0, "events": [], "washout_intervals": []},
        "C03": {"rating": "C", "net_count": 0.0, "events": [], "washout_intervals": [{"start_local_frame": 100, "end_local_frame": 120}]},
        "C04": {"rating": "B", "net_count": 4.0, "events": [], "washout_intervals": []},
    }}
    ann_b = {"clips": {
        "C01": {"rating": "A", "net_count": 10.5, "events": [], "washout_intervals": []},
        "C02": {"rating": "B", "net_count": 10.0, "events": [], "washout_intervals": []},
        "C03": {"rating": "C", "net_count": 0.0, "events": [], "washout_intervals": [{"start_local_frame": 105, "end_local_frame": 125}]},
        "C04": {"rating": "C", "net_count": 0.0, "events": [], "washout_intervals": []},
    }}
    with tempfile.TemporaryDirectory() as tmp:
        summary = reconcile(manifest, ann_a, ann_b, tmp)
        assert summary["gold_count"] == 2, summary
        assert summary["gold_countable"] == 1, summary
        assert summary["gold_uncountable"] == 1, summary
        assert summary["arbitration_count"] == 2, summary
        assert abs(summary["countable_within_0_5_rate"] - 0.5) < 1e-6, summary
        print("SELF-TEST PASSED:", json.dumps(summary, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reconcile dual-annotator Michelson fringe annotations.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit test")
    ap.add_argument("--manifest", default=os.path.join("data", "annotation_pack", "clips_manifest.json"))
    ap.add_argument("--a", help="Path to annotations_A.json")
    ap.add_argument("--b", help="Path to annotations_B.json")
    ap.add_argument("--out-dir", default=os.path.join("data", "gold_eval"))
    ap.add_argument("--no-window-filter", action="store_true", help="Disable active-window event filtering")
    ap.add_argument("--boundary-tol", type=int, default=2, help="Boundary reaction-lag tolerance in frames (default: 2)")
    ap.add_argument("--tol-diff", type=float, default=0.5, help="Max |A-B| ring diff for strict Gold consensus (default: 0.5)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.a or not args.b:
        ap.error("--a and --b are required unless --self-test is used.")

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(args.a, "r", encoding="utf-8-sig") as f:
        ann_a = json.load(f)
    with open(args.b, "r", encoding="utf-8-sig") as f:
        ann_b = json.load(f)

    summary = reconcile(
        manifest, ann_a, ann_b, args.out_dir,
        window_filter=not args.no_window_filter,
        boundary_tol=args.boundary_tol,
        tol_diff=args.tol_diff,
    )
    print("=== 双人盲标一致性汇总 ===")
    print(f"窗口对齐:             {'ON (tol=' + str(summary['boundary_tol']) + 'f)' if summary['window_filter'] else 'OFF (raw)'}")
    print(f"剔除窗口外缓冲事件:   A={summary['out_of_window_events_a']}, B={summary['out_of_window_events_b']}")
    print(f"评测切片总数:         {summary['total_eval_clips']} (双人皆标可数={summary['n_both_countable']})")
    print(f"Gold 一致入库总数:    {summary['gold_count']} (可数={summary['gold_countable']}, 不可数={summary['gold_uncountable']})")
    print(f"待仲裁分歧切片数:     {summary['arbitration_count']}")
    print(f"原始全片净环数 MAE:   {summary['raw_countable_pair_mae']} 环")
    print(f"对齐后净环数 MAE:     {summary['countable_pair_mae']} 环 (Pearson r={summary['countable_pearson_r']:.5f})")
    print(f"误差 <= 0.5 环比例:   {summary['countable_within_0_5_rate']*100:.1f}%")
    print(f"误差 <= 1.0 环比例:   {summary['countable_within_1_0_rate']*100:.1f}%")
    print(f"A/B/C 评级一致率:     {summary['exact_rating_agree_rate']*100:.1f}%")
    print(f"不可数区间平均 IoU:   {summary['mean_washout_iou']:.3f}")
    print(f"输出目录: {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
