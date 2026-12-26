import cv2
import numpy as np

from occlusion.data import FrameStore, camera_motion, copies_identical, load_gt, read_seqinfo


def make_seq(root, name, shifts, size=(960, 540)):
    d = root / name
    (d / "img1").mkdir(parents=True)
    (d / "gt").mkdir()
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (size[1] + 80, size[0] + 80, 3), dtype=np.uint8), (5, 5), 0)
    for i, s in enumerate(shifts, 1):
        img = base[40:40 + size[1], 40 + s:40 + s + size[0]]
        cv2.imwrite(str(d / "img1" / f"{i:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (d / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={len(shifts)}\n"
        f"imWidth={size[0]}\nimHeight={size[1]}\nimExt=.jpg\n"
    )
    (d / "gt" / "gt.txt").write_text("1,1,10,20,30,90,1,1,1.0\n2,1,12,20,30,90,1,1,0.8\n")
    return d


def test_seqinfo_gt_and_store(tmp_path):
    d = make_seq(tmp_path, "X-FRCNN", [0, 0, 0])
    info = read_seqinfo(d)
    assert (info.fps, info.length, info.width) == (30, 3, 960)
    gt = load_gt(d / "gt" / "gt.txt")
    assert gt["id"].tolist() == [1, 1] and gt["vis"][1] == 0.8
    store = FrameStore(info, 480, 270)
    img = store.load(2)
    assert img.shape == (270, 480, 3) and store.accessed == {2} and store.scale() == 2.0


def test_camera_motion(tmp_path):
    static = read_seqinfo(make_seq(tmp_path, "S", [0, 0, 0]))
    moving = read_seqinfo(make_seq(tmp_path, "M", [0, 10, 25]))
    assert camera_motion(static, [1, 2, 3]).max() < 1.5
    shift = camera_motion(moving, [1, 2, 3])
    assert abs(shift[-1] - 25) < 3


def test_copies_identical(tmp_path):
    for c in ("DPM", "FRCNN", "SDP"):
        make_seq(tmp_path, f"MOT17-09-{c}", [0, 0, 0])
    rep = copies_identical(tmp_path, "MOT17-09", probe=(1, 2))
    assert all(rep.values())
