import json

import numpy as np

from occlusion.config import Settings
from occlusion.data import Window
from occlusion.report import counts, curves, pick_examples, tables
from occlusion.runner import _dump, _lists, evaluate, load_results
from occlusion.tune import tune_det_conf
from tests.test_metrics import gt_rows


def scene():
    w = Window("MOT17-09", 1, 0)
    rows = []
    for f in range(w.start, w.end + 1):
        rows.append((f, 1, 100 + 2 * (f - 1), 100, 20, 80, 1, 1, 1.0))
        rows.append((f, 2, 500, 100, 20, 80, 1, 1, 1.0))
    return w, gt_rows(rows)


def truth(w, h):
    x = 100 + 2 * (w.eval_frame(h) - 1)
    return np.array([[x, 100, x + 20, 180], [500, 100, 520, 180]], float)


def test_tune_prefers_threshold_that_drops_false_positives():
    w, g = scene()
    frames = [w.eval_frame(h) for h in (0.5, 1.0)]
    dets = {}
    for f in frames:
        x = 100 + 2 * (f - 1)
        dets[f] = np.array([[x, 100, x + 20, 180, 0.9], [500, 100, 520, 180, 0.8], [900, 100, 920, 180, 0.3]])
    best, table = tune_det_conf({"S": dets}, {"S": g}, {"S": frames}, [0.2, 0.5, 0.85], 0.25, 0.3)
    assert best == 0.5
    assert table.set_index("det_conf").loc[0.5, "f1"] == 1.0


def test_load_results_and_report(tmp_path):
    w, g = scene()
    s = Settings()
    out = tmp_path / w.key
    out.mkdir()
    hs = (0.5, 1.0, 1.5, 2.0)
    still = {h: truth(w, 0.0) for h in hs}
    good = {h: truth(w, h) for h in hs}
    _dump(out / "baselines.json", {"A": _lists(still), "B": _lists(good), "B_steps": {}, "n_tracks": 2})
    for seed in (0, 1):
        _dump(out / f"ltx_seed{seed}.json", {"preds": _lists(good if seed else still), "info": {}, "dets": []})
    _dump(out / "oracle.json", {"ceiling": _lists(good)})
    res = load_results(w, tmp_path, (0, 1, 2))
    assert set(res) == {"A", "B", "C_seed0", "C_seed1", "ceiling"}
    rows, frames = evaluate(res, g, w, s, 1920, 1080)
    t = tables(rows, frames)
    assert t["overall"].loc[("C_ltx", 2.0), "recall"] == 0.75
    assert t["overall"].loc[("C_ltx", 2.0), "recall_std"] > 0
    by_scene, by_motion = counts(rows)
    assert by_scene.loc["MOT17-09", "targets"] == 2 and by_motion.to_dict() == {"moving": 1, "static": 1}
    assert pick_examples(rows)[0][0] == ("MOT17-09", 0)
    p = curves(rows, tmp_path / "c.png")
    assert p.stat().st_size > 10000
    json.dumps([str(x) for x in pick_examples(rows)])


def test_tune_tracker_low_scores_need_second_association():
    from occlusion.tune import tune_tracker

    w, g = scene()
    dets = []
    for i, f in enumerate(w.visible_frames()):
        x = 100 + 2 * (f - 1)
        score = 0.5 if i < 30 or i % 2 else 0.15
        dets.append(np.array([[x, 100, x + 20, 180, 0.9], [500, 100, 520, 180, score]]))
    hi, kl, table = tune_tracker([(w, dets)], {"MOT17-09": g}, Settings(), [0.1, 0.3], [0])
    t = table.set_index("track_high")
    assert hi == 0.3
    assert t.loc[0.3, "tp"] == 8 and t.loc[0.1, "tp"] == 4
