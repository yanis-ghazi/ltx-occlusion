import numpy as np

from occlusion.config import Settings
from occlusion.data import GT_DTYPE, Window
from occlusion.metrics import iou_matrix, match_frame, motion_labels, split_gt
from occlusion.runner import evaluate, summary


def gt_rows(rows):
    return np.array([tuple(r) for r in rows], dtype=GT_DTYPE)


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])


def test_match_perfect_shift_and_invented():
    t = gt_rows([(1, 1, 0, 0, 10, 40, 1, 1, 1.0), (1, 2, 100, 0, 10, 40, 1, 1, 1.0)])
    empty = t[:0]
    pred = np.array([[0, 4, 10, 44], [300, 0, 310, 40]])
    r = match_frame(pred, t, empty, empty, 0.3)
    assert r["found"] == {1: 0.1}
    assert r["lost"] == [2]
    assert r["invented"] == 1


def test_ignore_and_newcomers_not_invented():
    t = gt_rows([(1, 1, 0, 0, 10, 40, 1, 1, 1.0)])
    new = gt_rows([(1, 9, 50, 0, 10, 40, 1, 1, 1.0)])
    ign = gt_rows([(1, 5, 200, 0, 10, 40, 1, 7, 1.0)])
    pred = np.array([[0, 0, 10, 40], [50, 0, 60, 40], [200, 0, 210, 40]])
    r = match_frame(pred, t, new, ign, 0.3)
    assert r["invented"] == 0 and r["newcomers_found"] == 1 and r["found"] == {1: 0.0}


def test_one_to_one():
    t = gt_rows([(1, 1, 0, 0, 10, 40, 1, 1, 1.0)])
    pred = np.array([[0, 0, 10, 40], [0, 1, 10, 41]])
    r = match_frame(pred, t, t[:0], t[:0], 0.3)
    assert len(r["found"]) == 1 and r["invented"] == 1


def test_split_gt():
    g = gt_rows([
        (5, 1, 0, 0, 10, 40, 1, 1, 0.9),
        (5, 2, 0, 0, 10, 40, 1, 1, 0.1),
        (5, 3, 0, 0, 10, 40, 1, 1, 0.9),
        (5, 4, 0, 0, 10, 40, 0, 8, 1.0),
    ])
    t, n, i = split_gt(g, 5, {1, 2}, 0.25)
    assert t["id"].tolist() == [1] and n["id"].tolist() == [3]
    assert sorted(i["id"].tolist()) == [2, 4]


def test_motion_labels():
    g = gt_rows([(1, 1, 0, 0, 10, 40, 1, 1, 1), (61, 1, 40, 0, 10, 40, 1, 1, 1),
                 (1, 2, 0, 0, 10, 40, 1, 1, 1), (61, 2, 2, 0, 10, 40, 1, 1, 1)])
    assert motion_labels(g, [1, 2], 1, 61, 0.25) == {1: "moving", 2: "static"}


def test_evaluate_window_end_to_end():
    w = Window("S", 1, 0)
    s = Settings()
    rows = []
    for f in range(w.start, w.end + 1):
        rows.append((f, 1, 100 + 2 * (f - 1), 100, 20, 80, 1, 1, 1.0))
        rows.append((f, 2, 500, 100, 20, 80, 1, 1, 1.0))
    g = gt_rows(rows)
    still = np.array([[100 + 2 * 60, 100, 120 + 2 * 60, 180], [500, 100, 520, 180]], float)
    truth = {h: np.array([[100 + 2 * (w.eval_frame(h) - 1), 100, 120 + 2 * (w.eval_frame(h) - 1), 180],
                          [500, 100, 520, 180]], float) for h in (0.5, 1.0, 1.5, 2.0)}
    res = {"A": {h: still for h in truth}, "ceiling": truth}
    r, fr = evaluate(res, g, w, s, 1920, 1080)
    tab = summary(r, fr)
    assert tab.loc[("ceiling", 2.0), "recall"] == 1.0
    assert tab.loc[("ceiling", 2.0), "err_mean"] == 0.0
    assert tab.loc[("A_last_frame", 2.0), "recall"] < 1.0
    mot = summary(r, fr, by=("method", "horizon", "motion"))
    assert mot.loc[("A_last_frame", 2.0, "static"), "recall"] == 1.0
