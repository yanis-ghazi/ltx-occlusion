import pytest

from occlusion.config import HORIZONS
from occlusion.data import Window, ltx_num_frames, make_windows


@pytest.mark.parametrize("length,expected", [(600, 4), (1050, 8), (525, 4)])
def test_window_counts(length, expected):
    ws = make_windows("S", length)
    assert len(ws) == expected
    assert all(w.end <= length for w in ws)


def test_windows_disjoint():
    ws = make_windows("S", 1050)
    for a, b in zip(ws, ws[1:]):
        assert a.end < b.start


def test_ltx_constraints():
    w = Window("S", 1, 0)
    vis = w.ltx_visible_frames()
    assert len(vis) % 8 == 1
    assert ltx_num_frames() % 8 == 1
    assert len(w.ltx_frames()) == ltx_num_frames()
    assert vis[0] == w.start and vis[-1] == w.last_visible
    assert vis == sorted(set(vis))


def test_time_alignment():
    w = Window("S", 101, 0)
    frames = w.ltx_frames()
    for h in HORIZONS:
        assert frames[w.ltx_index(h)] == w.eval_frame(h)
        assert w.last_visible + w.kalman_steps(h) == w.eval_frame(h)
    assert [w.ltx_index(h) for h in HORIZONS] == [60, 72, 84, 96]
    assert w.eval_frame(2.0) == w.end
