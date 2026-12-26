import configparser
import hashlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .config import HIDDEN_S, LTX_FPS, MOT_FPS, VISIBLE_S

GT_DTYPE = [
    ("frame", int), ("id", int), ("x", float), ("y", float), ("w", float), ("h", float),
    ("conf", int), ("cls", int), ("vis", float),
]


@dataclass(frozen=True)
class SeqInfo:
    name: str
    root: Path
    fps: int
    length: int
    width: int
    height: int
    im_dir: str = "img1"
    im_ext: str = ".jpg"

    def frame_path(self, frame):
        return self.root / self.im_dir / f"{frame:06d}{self.im_ext}"


def read_seqinfo(seq_dir):
    seq_dir = Path(seq_dir)
    cp = configparser.ConfigParser()
    cp.read(seq_dir / "seqinfo.ini")
    s = cp["Sequence"]
    return SeqInfo(
        name=s["name"], root=seq_dir, fps=int(s["frameRate"]), length=int(s["seqLength"]),
        width=int(s["imWidth"]), height=int(s["imHeight"]),
        im_dir=s.get("imDir", "img1"), im_ext=s.get("imExt", ".jpg"),
    )


def load_gt(path):
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    out = np.empty(len(raw), dtype=GT_DTYPE)
    for i, (name, _) in enumerate(GT_DTYPE):
        out[name] = raw[:, i]
    return out


def n_frames(seconds, fps):
    n = Fraction(seconds) * fps
    if n.denominator != 1:
        raise ValueError(f"{seconds}s at {fps} fps is not a whole number of frames")
    return int(n)


@dataclass(frozen=True)
class Window:
    seq: str
    start: int
    index: int

    @property
    def last_visible(self):
        return self.start + n_frames(VISIBLE_S, MOT_FPS)

    @property
    def end(self):
        return self.last_visible + n_frames(HIDDEN_S, MOT_FPS)

    @property
    def key(self):
        return f"{self.seq}_{self.start:04d}"

    def visible_frames(self):
        return list(range(self.start, self.last_visible + 1))

    def hidden_frames(self):
        return list(range(self.last_visible + 1, self.end + 1))

    def ltx_frames(self):
        n = n_frames(VISIBLE_S + HIDDEN_S, LTX_FPS) + 1
        return [self.start + int(Fraction(i * MOT_FPS, LTX_FPS) + Fraction(1, 2)) for i in range(n)]

    def ltx_visible_frames(self):
        return self.ltx_frames()[: n_frames(VISIBLE_S, LTX_FPS) + 1]

    def eval_frame(self, h):
        return self.last_visible + n_frames(h, MOT_FPS)

    @staticmethod
    def ltx_index(h):
        return n_frames(VISIBLE_S, LTX_FPS) + n_frames(h, LTX_FPS)

    @staticmethod
    def kalman_steps(h):
        return n_frames(h, MOT_FPS)


def ltx_num_frames():
    return n_frames(VISIBLE_S + HIDDEN_S, LTX_FPS) + 1


def make_windows(seq, length):
    span = n_frames(VISIBLE_S + HIDDEN_S, MOT_FPS) + 1
    return [Window(seq, s, i) for i, s in enumerate(range(1, length - span + 2, span))]


class FrameStore:
    def __init__(self, info, width, height):
        self.info = info
        self.size = (width, height)
        self.accessed = set()

    def scale(self):
        return self.info.width / self.size[0]

    def load(self, frame):
        self.accessed.add(frame)
        img = cv2.imread(str(self.info.frame_path(frame)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.info.frame_path(frame))
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def load_many(self, frames):
        return [self.load(f) for f in frames]


def conditioning_frames(window, store):
    frames = window.ltx_visible_frames()
    if max(frames) > window.last_visible:
        raise AssertionError("conditioning would include a hidden frame")
    return store.load_many(frames)


def assert_no_leak(window, store):
    leaked = sorted(f for f in store.accessed if window.last_visible < f <= window.end)
    if leaked:
        raise AssertionError(f"hidden frames read for {window.key}: {leaked[:5]}")


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def copies_identical(train_dir, seq, copies=("DPM", "FRCNN", "SDP"), probe=(1, 100, 300)):
    train_dir = Path(train_dir)
    report = {}
    for rel in [f"img1/{p:06d}.jpg" for p in probe] + ["gt/gt.txt"]:
        report[rel] = len({file_md5(train_dir / f"{seq}-{c}" / rel) for c in copies}) == 1
    return report


def camera_motion(info, frames, width=640):
    scale = width / info.width
    size = (width, round(info.height * scale))

    def gray(f):
        img = cv2.imread(str(info.frame_path(f)), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(3000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref = gray(frames[0])
    k0, d0 = orb.detectAndCompute(ref, None)
    shifts = []
    for f in frames[1:]:
        k1, d1 = orb.detectAndCompute(gray(f), None)
        m = matcher.match(d0, d1)
        p0 = np.float32([k0[x.queryIdx].pt for x in m])
        p1 = np.float32([k1[x.trainIdx].pt for x in m])
        a, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        corners = np.float32([[0, 0], [size[0], 0], [0, size[1]], [size[0], size[1]]])
        moved = corners @ a[:, :2].T + a[:, 2]
        shifts.append(float(np.abs(moved - corners).max() / scale))
    return np.array(shifts)
