import numpy as np
import pandas as pd

from .detect import above
from .config import HORIZONS
from .metrics import evaluate_window, match_frame, split_gt


def detection_f1(dets, gt, frames, conf, vis_thr, iou_thr):
    tp = fp = fn = 0
    ids = set(gt["id"].tolist())
    for f in frames:
        targets, _, ignore = split_gt(gt, f, ids, vis_thr)
        res = match_frame(above(dets[f], conf), targets, targets[:0], ignore, iou_thr)
        tp += len(res["found"])
        fn += len(res["lost"])
        fp += res["invented"]
    return tp, fp, fn, 2 * tp / max(2 * tp + fp + fn, 1)


def tune_det_conf(dets_by_seq, gt_by_seq, frames_by_seq, grid, vis_thr, iou_thr):
    rows = []
    for c in grid:
        tp = fp = fn = 0
        for seq, dets in dets_by_seq.items():
            a, b, d, _ = detection_f1(dets, gt_by_seq[seq], frames_by_seq[seq], c, vis_thr, iou_thr)
            tp, fp, fn = tp + a, fp + b, fn + d
        rows.append({"det_conf": round(float(c), 3), "tp": tp, "fp": fp, "fn": fn,
                     "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    table = pd.DataFrame(rows)
    best = float(table.loc[table["f1"].idxmax(), "det_conf"])
    return best, table


def default_grid():
    return np.round(np.arange(0.1, 0.71, 0.05), 2)


def tune_tracker(cases, gt_by_seq, settings, highs, keep_losts, width=1920, height=1080):
    from dataclasses import replace

    from .runner import kalman_baseline

    rows = []
    for hi in highs:
        for kl in keep_losts:
            s = replace(settings, track_high=float(hi), keep_lost=int(kl))
            tp = fp = fn = 0
            for window, dets in cases:
                preds = kalman_baseline(dets, window, s)["B"]
                r, f = evaluate_window(preds, gt_by_seq[window.seq], window, HORIZONS, s, width, height)
                found = sum(x["found"] for x in r)
                tp += found
                fn += len(r) - found
                fp += sum(x["invented"] for x in f)
            rows.append({"track_high": round(float(hi), 3), "keep_lost": int(kl), "tp": tp, "fp": fp, "fn": fn,
                         "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    table = pd.DataFrame(rows)
    best = table.loc[table["f1"].idxmax()]
    return float(best["track_high"]), int(best["keep_lost"]), table
