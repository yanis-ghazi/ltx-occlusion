import numpy as np
import pytest

from occlusion.data import FrameStore, SeqInfo, Window, assert_no_leak, conditioning_frames


class FakeStore(FrameStore):
    def __init__(self, length, hidden_noise=None, strict_window=None):
        super().__init__(SeqInfo("S", None, 30, length, 64, 32), 64, 32)
        self.hidden_noise = hidden_noise
        self.strict = strict_window

    def load(self, frame):
        if self.strict and frame > self.strict.last_visible:
            raise AssertionError(f"hidden frame {frame} requested")
        self.accessed.add(frame)
        rng = np.random.default_rng(frame if self.hidden_noise is None else self.hidden_noise + frame)
        return rng.integers(0, 255, (32, 64, 3), dtype=np.uint8)


def test_conditioning_never_reads_hidden():
    w = Window("S", 122, 1)
    store = FakeStore(600, strict_window=w)
    cond = conditioning_frames(w, store)
    assert len(cond) == 49
    assert max(store.accessed) == w.last_visible
    assert_no_leak(w, store)


def test_conditioning_invariant_to_hidden_content():
    w = Window("S", 1, 0)

    class Swapped(FakeStore):
        def load(self, frame):
            img = super().load(frame)
            return 255 - img if frame > w.last_visible else img

    a = conditioning_frames(w, FakeStore(600))
    b = conditioning_frames(w, Swapped(600))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_leak_detector_fires():
    w = Window("S", 1, 0)
    store = FakeStore(600)
    store.load(w.last_visible + 1)
    with pytest.raises(AssertionError):
        assert_no_leak(w, store)
