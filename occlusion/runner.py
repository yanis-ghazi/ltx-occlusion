import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import HORIZONS
from .data import assert_no_leak, conditioning_frames, ltx_num_frames
from .detect import above
from .metrics import evaluate_window, gt_boxes, is_pedestrian
from .tracking import ByteTracker, extrapolate
from .video import GREEN, RED, draw, label, side_by_side, write_mp4


def _dump(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _boxes(d):
    return {float(k): np.asarray(v, dtype=float).reshape(-1, 4) for k, v in d.items()}


def _lists(d):
    return {str(k): np.asarray(v).reshape(-1, 4).round(2).tolist() for k, v in d.items()}


def _free_cuda():
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_baselines(window, store, detector, settings):
    s = store.scale()
    dets = [d * np.r_[s, s, s, s, 1] for d in detector(store.load_many(window.visible_frames()))]
    last = above(dets[-1], settings.det_conf)
    b = kalman_baseline(dets, window, settings)
    return {"A": {h: last for h in HORIZONS}, **b}


def kalman_baseline(dets, window, settings):
    tracker = ByteTracker(high=settings.track_high, low=settings.track_low, new=settings.track_high,
                          match=settings.track_match, buffer=settings.track_buffer)
    for d in dets:
        tracker.update(d)
    steps = list(range(1, window.end - window.last_visible + 1))
    ext, ids = extrapolate(tracker, steps, settings.keep_lost)
    return {"B": {h: ext[window.kalman_steps(h)] for h in HORIZONS}, "B_steps": ext, "n_tracks": len(ids)}


def run_ltx(window, store, detector, pipe, embeds, settings, seed):
    from .generate import generate

    cond = conditioning_frames(window, store)
    assert_no_leak(window, store)
    frames, info = generate(pipe, cond, embeds, settings, seed, ltx_num_frames())
    s = store.scale()
    dets = [d * np.r_[s, s, s, s, 1] for d in detector(list(frames))]
    preds = {h: above(dets[window.ltx_index(h)], settings.det_conf) for h in HORIZONS}
    _free_cuda()
    return frames, dets, preds, info


def run_oracle(window, store, detector, pipe, settings):
    from .generate import vae_roundtrip

    s = store.scale()
    real = store.load_many([window.eval_frame(h) for h in HORIZONS])
    dets = detector(real)
    out = {"ceiling": {h: above(d, settings.det_conf) * s for h, d in zip(HORIZONS, dets)}}
    if pipe is not None:
        _free_cuda()
        recon = vae_roundtrip(pipe, store.load_many(window.ltx_frames()), settings)
        dets = detector([recon[window.ltx_index(h)] for h in HORIZONS])
        out["ceiling_vae"] = {h: above(d, settings.det_conf) * s for h, d in zip(HORIZONS, dets)}
    return out


def run_window(window, model_store, oracle_store, detector, pipe, embeds, settings, out_dir, seeds=None):
    out = Path(out_dir) / window.key
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    f = out / "baselines.json"
    if f.exists():
        d = json.loads(f.read_text())
        res["A"], res["B"] = _boxes(d["A"]), _boxes(d["B"])
    else:
        b = run_baselines(window, model_store, detector, settings)
        res["A"], res["B"] = b["A"], b["B"]
        _dump(f, {"A": _lists(b["A"]), "B": _lists(b["B"]), "B_steps": _lists(b["B_steps"]),
                  "n_tracks": b["n_tracks"]})

    timings = []
    for seed in seeds if seeds is not None else settings.seeds:
        f = out / f"ltx_seed{seed}.json"
        if f.exists():
            d = json.loads(f.read_text())
        else:
            frames, dets, preds, info = run_ltx(window, model_store, detector, pipe, embeds, settings, seed)
            write_mp4(out / f"ltx_seed{seed}.mp4", frames, 24)
            d = {"preds": _lists(preds), "info": info,
                 "dets": [np.asarray(x).round(2).tolist() for x in dets]}
            _dump(f, d)
        res[f"C_seed{seed}"] = _boxes(d["preds"])
        timings.append(d["info"])

    f = out / "oracle.json"
    if f.exists():
        res.update({k: _boxes(v) for k, v in json.loads(f.read_text()).items()})
    else:
        o = run_oracle(window, oracle_store, detector, pipe, settings)
        res.update(o)
        _dump(f, {k: _lists(v) for k, v in o.items()})

    assert_no_leak(window, model_store)
    return res, timings


def load_results(window, out_dir, seeds):
    out = Path(out_dir) / window.key
    d = json.loads((out / "baselines.json").read_text())
    res = {"A": _boxes(d["A"]), "B": _boxes(d["B"])}
    for seed in seeds:
        f = out / f"ltx_seed{seed}.json"
        if f.exists():
            res[f"C_seed{seed}"] = _boxes(json.loads(f.read_text())["preds"])
    res.update({k: _boxes(v) for k, v in json.loads((out / "oracle.json").read_text()).items()})
    return res


METHODS = {
    "A": "A_last_frame", "B": "B_kalman", "B_v1": "B_kalman_v1",
    "ceiling": "ceiling", "ceiling_vae": "ceiling_vae",
}


def evaluate(res, gt, window, settings, width, height):
    rows, frames = [], []
    for key, preds in res.items():
        if key.startswith("C_seed"):
            method, seed = "C_ltx", int(key[6:])
        else:
            method, seed = METHODS[key], -1
        r, fr = evaluate_window(preds, gt, window, HORIZONS, settings, width, height)
        tag = {"method": method, "seed": seed, "seq": window.seq, "window": window.index}
        rows += [{**tag, **x} for x in r]
        frames += [{**tag, **x} for x in fr]
    return pd.DataFrame(rows), pd.DataFrame(frames)


def comparison_video(path, window, oracle_store, gt, settings, seed, out_dir, panel_width=640):
    out = Path(out_dir) / window.key
    base = json.loads((out / "baselines.json").read_text())
    ltx = json.loads((out / f"ltx_seed{seed}.json").read_text())
    cap = cv2.VideoCapture(str(out / f"ltx_seed{seed}.mp4"))
    gen = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gen.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    s = oracle_store.scale()
    ped = gt[is_pedestrian(gt) & (gt["vis"] >= settings.vis_thr)]
    video = []
    for i, mot in enumerate(window.ltx_frames()):
        hidden = mot > window.last_visible
        real = oracle_store.load(mot)
        g = gt_boxes(ped[ped["frame"] == mot])
        p_real = draw(real, g, GREEN, s)
        p_kal = draw(real, g, GREEN, s)
        if hidden:
            p_kal = draw(p_kal, base["B_steps"][str(mot - window.last_visible)], RED, s)
        dets = np.asarray(ltx["dets"][i]).reshape(-1, 5)
        p_ltx = draw(draw(gen[i], g, GREEN, s), above(dets, settings.det_conf), RED, s)
        size = (panel_width, round(panel_width * p_real.shape[0] / p_real.shape[1] / 2) * 2)
        panels = [
            label(cv2.resize(p, size, interpolation=cv2.INTER_AREA), name, hidden)
            for p, name in ((p_real, "reel"), (p_kal, "Kalman"), (p_ltx, "LTX-Video"))
        ]
        video.append(side_by_side(panels))
    write_mp4(path, video, 24)
    return path


def summary(rows, frames, by=("method", "horizon")):
    by = list(by)
    keys = by + ["seed"]
    t = rows.groupby(keys).agg(
        targets=("found", "size"), found=("found", "sum"),
        err_median=("err", "median"), err_mean=("err", "mean"),
    )
    t["lost"] = t["targets"] - t["found"]
    t["recall"] = t["found"] / t["targets"]
    if "motion" not in by:
        t = t.join(frames.groupby(keys)[["invented", "newcomers", "newcomers_found"]].sum(), on=keys)
    agg = t.groupby(by).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    keep = [c for c in agg.columns if c.endswith("_mean") or c in ("recall_std", "err_median_std", "invented_std")]
    return agg[keep].rename(columns=lambda c: c.removesuffix("_mean"))
