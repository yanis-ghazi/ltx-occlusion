import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import iou_matrix


class KalmanXYAH:
    wp = 1 / 20
    wv = 1 / 160

    def __init__(self):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h,
               10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.wp * h, self.wp * h, 1e-2, self.wp * h,
               self.wv * h, self.wv * h, 1e-5, self.wv * h]
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + np.diag(np.square(std))
        return mean, cov

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self.wp * h, self.wp * h, 1e-1, self.wp * h]))
        s = self.H @ cov @ self.H.T + r
        k = np.linalg.solve(s, (cov @ self.H.T).T).T
        mean = mean + k @ (z - self.H @ mean)
        cov = cov - k @ s @ k.T
        return mean, cov


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / h, h])


def xyah_to_xyxy(m):
    w = m[2] * m[3]
    return np.array([m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2])


class Track:
    TRACKED, LOST = 0, 1

    def __init__(self, tid, box, score, kf, frame):
        self.id = tid
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(box))
        self.score = score
        self.state = Track.TRACKED
        self.confirmed = False
        self.last_frame = frame

    @property
    def box(self):
        return xyah_to_xyxy(self.mean)

    def predict(self):
        m = self.mean.copy()
        if self.state != Track.TRACKED:
            m[7] = 0
        self.mean, self.cov = self.kf.predict(m, self.cov)

    def update(self, box, score, frame):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xyah(box))
        self.score = score
        self.state = Track.TRACKED
        self.confirmed = True
        self.last_frame = frame


def _assign(tracks, dets, scores, max_cost, fuse):
    if not tracks or len(dets) == 0:
        return [], list(range(len(tracks))), list(range(len(dets)))
    iou = iou_matrix(np.array([t.box for t in tracks]), dets)
    if fuse:
        iou = iou * scores[None, :]
    cost = 1 - iou
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] <= max_cost
    matches = list(zip(r[ok], c[ok]))
    ut = sorted(set(range(len(tracks))) - set(r[ok]))
    ud = sorted(set(range(len(dets))) - set(c[ok]))
    return matches, ut, ud


class ByteTracker:
    def __init__(self, high=0.3, low=0.1, new=0.3, match=0.8, buffer=30):
        self.high, self.low, self.new, self.match, self.buffer = high, low, new, match, buffer
        self.kf = KalmanXYAH()
        self.tracks = []
        self.frame = 0
        self._next = 1

    def update(self, dets):
        self.frame += 1
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        hi = dets[dets[:, 4] >= self.high]
        lo = dets[(dets[:, 4] >= self.low) & (dets[:, 4] < self.high)]

        for t in self.tracks:
            t.predict()
        confirmed = [t for t in self.tracks if t.confirmed]
        unconfirmed = [t for t in self.tracks if not t.confirmed]

        m, ut, ud = _assign(confirmed, hi[:, :4], hi[:, 4], self.match, True)
        for ti, di in m:
            confirmed[ti].update(hi[di, :4], hi[di, 4], self.frame)

        remain = [confirmed[i] for i in ut if confirmed[i].state == Track.TRACKED]
        m2, ut2, _ = _assign(remain, lo[:, :4], lo[:, 4], 0.5, False)
        for ti, di in m2:
            remain[ti].update(lo[di, :4], lo[di, 4], self.frame)
        for i in ut2:
            remain[i].state = Track.LOST

        hi_left = hi[ud]
        m3, ut3, ud3 = _assign(unconfirmed, hi_left[:, :4], hi_left[:, 4], 0.7, True)
        for ti, di in m3:
            unconfirmed[ti].update(hi_left[di, :4], hi_left[di, 4], self.frame)
        dead = {id(unconfirmed[i]) for i in ut3}

        for di in ud3:
            if hi_left[di, 4] >= self.new:
                t = Track(self._next, hi_left[di, :4], hi_left[di, 4], self.kf, self.frame)
                t.confirmed = self.frame == 1
                self._next += 1
                self.tracks.append(t)

        self.tracks = [
            t for t in self.tracks
            if id(t) not in dead and self.frame - t.last_frame <= self.buffer
        ]

    def active(self, keep_lost=0):
        return [
            t for t in self.tracks
            if t.confirmed and (t.state == Track.TRACKED or self.frame - t.last_frame <= keep_lost)
        ]


def extrapolate(tracker, steps, keep_lost=0):
    steps = sorted(steps)
    states = [(t.id, t.mean.copy(), t.cov.copy()) for t in tracker.active(keep_lost)]
    out = {}
    done = 0
    for s in steps:
        for _ in range(s - done):
            states = [(i, *tracker.kf.predict(m, c)) for i, m, c in states]
        done = s
        out[s] = np.array([xyah_to_xyxy(m) for _, m, _ in states]).reshape(-1, 4)
    return out, [i for i, _, _ in states]
