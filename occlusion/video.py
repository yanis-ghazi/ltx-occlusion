import subprocess

import cv2
import numpy as np

GREEN = (60, 200, 80)
RED = (230, 60, 50)


def write_mp4(path, frames, fps):
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(path),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


def draw(frame, boxes, color, scale=1.0, thickness=2):
    out = frame.copy()
    for b in np.asarray(boxes).reshape(-1, 4) / scale:
        x1, y1, x2, y2 = np.round(b).astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    return out


def label(frame, text, hidden):
    out = frame.copy()
    if hidden:
        cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), RED, 6)
    cv2.putText(out, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def side_by_side(panels, gap=8):
    h = panels[0].shape[0]
    sep = np.zeros((h, gap, 3), np.uint8)
    row = [panels[0]]
    for p in panels[1:]:
        row += [sep, p]
    return np.concatenate(row, 1)
