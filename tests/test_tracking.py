import numpy as np

from occlusion.tracking import ByteTracker, KalmanXYAH, extrapolate, xyah_to_xyxy, xyxy_to_xyah


def box(cx, cy, w=20, h=60):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def test_conversion_roundtrip():
    b = np.array(box(50, 80))
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b)


def test_kalman_learns_velocity():
    kf = KalmanXYAH()
    m, c = kf.initiate(xyxy_to_xyah(np.array(box(0, 100))))
    for t in range(1, 61):
        m, c = kf.predict(m, c)
        m, c = kf.update(m, c, xyxy_to_xyah(np.array(box(3 * t, 100))))
    assert abs(m[4] - 3) < 0.2


def test_extrapolation_moving_and_static():
    tr = ByteTracker()
    for t in range(61):
        tr.update([box(100 + 3 * t, 200) + [0.9], box(400, 200) + [0.8]])
    ext, ids = extrapolate(tr, [15, 30, 60])
    assert len(ids) == 2
    centers = {s: (ext[s][:, 0] + ext[s][:, 2]) / 2 for s in ext}
    moving = int(np.argmax(centers[60] - centers[15]))
    assert abs(centers[60][moving] - (100 + 3 * 120)) < 15
    assert abs(centers[60][1 - moving] - 400) < 5


def test_ids_survive_crossing():
    tr = ByteTracker()
    history = {}
    for t in range(40):
        tr.update([box(100 + 5 * t, 200) + [0.9], box(300 - 5 * t, 200, 24, 70) + [0.9]])
        for trk in tr.active():
            history.setdefault(trk.id, []).append(trk.box[2] - trk.box[0])
    assert len(history) == 2
    widths = [np.mean(v) for v in history.values()]
    assert sorted(np.round(widths)) == [20, 24]


def test_low_score_detections_keep_track():
    tr = ByteTracker(high=0.5, low=0.1)
    for t in range(10):
        tr.update([box(100 + t, 200) + [0.9]])
    for t in range(10, 20):
        tr.update([box(100 + t, 200) + [0.2]])
    assert len(tr.active()) == 1


def test_keep_lost_extrapolates_recently_lost_tracks():
    tr = ByteTracker()
    for t in range(30):
        tr.update([box(100, 200) + [0.9], box(400, 200) + [0.9]])
    for t in range(3):
        tr.update([box(100, 200) + [0.9]])
    assert len(extrapolate(tr, [15])[1]) == 1
    assert len(extrapolate(tr, [15], keep_lost=5)[1]) == 2
