import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import IGNORE_CLASSES, PEDESTRIAN


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def clip_boxes(boxes, width, height):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, width)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, height)
    keep = (b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1)
    return b[keep]


def gt_boxes(rows):
    return np.stack([rows["x"], rows["y"], rows["x"] + rows["w"], rows["y"] + rows["h"]], 1).reshape(-1, 4)


def is_pedestrian(gt):
    return (gt["cls"] == PEDESTRIAN) & (gt["conf"] == 1)


def present_ids(gt, frame, vis_thr):
    r = gt[(gt["frame"] == frame) & is_pedestrian(gt) & (gt["vis"] >= vis_thr)]
    return set(r["id"].tolist())


def split_gt(gt, frame, initial_ids, vis_thr):
    r = gt[gt["frame"] == frame]
    ped = is_pedestrian(r)
    visible = ped & (r["vis"] >= vis_thr)
    known = np.isin(r["id"], list(initial_ids))
    ignore = np.isin(r["cls"], IGNORE_CLASSES) | (ped & ~visible) | ((r["cls"] == PEDESTRIAN) & (r["conf"] == 0))
    return r[visible & known], r[visible & ~known], r[ignore]


def motion_labels(gt, ids, f0, f1, move_thr):
    labels = {}
    for i in ids:
        r = gt[(gt["id"] == i) & (gt["frame"] >= f0) & (gt["frame"] <= f1)]
        r = r[np.argsort(r["frame"])]
        c = np.stack([r["x"] + r["w"] / 2, r["y"] + r["h"] / 2], 1)
        d = np.linalg.norm(c[-1] - c[0]) / max(float(np.mean(r["h"])), 1.0)
        labels[i] = "moving" if d >= move_thr else "static"
    return labels


def match_frame(pred, targets, newcomers, ignore, iou_thr):
    pred = np.asarray(pred, dtype=float).reshape(-1, 4)
    ref = np.concatenate([gt_boxes(targets), gt_boxes(newcomers)])
    n_t = len(targets)
    iou = iou_matrix(pred, ref)
    matched_pred = set()
    found = {}
    new_found = 0
    if iou.size:
        r, c = linear_sum_assignment(-iou)
        for pi, gi in zip(r, c):
            if iou[pi, gi] < iou_thr:
                continue
            matched_pred.add(pi)
            if gi < n_t:
                g = ref[gi]
                p = pred[pi]
                cp = (p[:2] + p[2:]) / 2
                cg = (g[:2] + g[2:]) / 2
                found[int(targets["id"][gi])] = float(np.linalg.norm(cp - cg) / (g[3] - g[1]))
            else:
                new_found += 1
    rest = [i for i in range(len(pred)) if i not in matched_pred]
    invented = 0
    if rest:
        ig = iou_matrix(pred[rest], gt_boxes(ignore))
        invented = int((ig.max(1, initial=0) < iou_thr).sum()) if ig.size else len(rest)
    return {
        "found": found,
        "lost": [int(i) for i in targets["id"] if int(i) not in found],
        "invented": invented,
        "newcomers": len(newcomers),
        "newcomers_found": new_found,
    }


def evaluate_window(preds, gt, window, horizons, settings, width, height):
    initial = present_ids(gt, window.last_visible, settings.vis_thr)
    labels = motion_labels(gt, initial, window.last_visible, window.end, settings.move_thr)
    rows, frames = [], []
    for h in horizons:
        f = window.eval_frame(h)
        targets, newcomers, ignore = split_gt(gt, f, initial, settings.vis_thr)
        res = match_frame(clip_boxes(preds[h], width, height), targets, newcomers, ignore, settings.iou_thr)
        for i in targets["id"]:
            i = int(i)
            rows.append({
                "horizon": h, "id": i, "motion": labels[i],
                "found": i in res["found"], "err": res["found"].get(i, np.nan),
            })
        frames.append({
            "horizon": h, "targets": len(targets), "invented": res["invented"],
            "newcomers": res["newcomers"], "newcomers_found": res["newcomers_found"],
            "n_pred": len(clip_boxes(preds[h], width, height)),
        })
    return rows, frames
