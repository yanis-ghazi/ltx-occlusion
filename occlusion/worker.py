import argparse
import json
import time
from pathlib import Path

from .config import DETECTOR_COPY, Settings
from .data import FrameStore, Window, read_seqinfo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--windows", required=True)
    a = p.parse_args()

    import torch

    from .detect import PersonDetector
    from .generate import load_embeds, load_pipeline
    from .runner import run_window

    s = json.loads(Path(a.settings).read_text())
    s["seeds"] = tuple(s["seeds"])
    S = Settings(**s)
    pipe = load_pipeline(S.model_id, device="cuda:0")
    emb = load_embeds(a.emb, S.prompt, S.negative_prompt, "cuda:0", torch.float16)
    det = PersonDetector(S.detector, imgsz=S.width, min_conf=S.det_min_conf, device=0, batch=8)

    for seq, start, idx in json.loads(Path(a.windows).read_text()):
        info = read_seqinfo(Path(a.train) / f"{seq}-{DETECTOR_COPY}")
        w = Window(seq, start, idx)
        t0 = time.time()
        _, timings = run_window(
            w, FrameStore(info, S.width, S.height), FrameStore(info, S.width, S.height),
            det, pipe, emb, S, a.out,
        )
        print(json.dumps({
            "window": w.key, "seconds": round(time.time() - t0),
            "gen_s": [round(t["seconds"]) for t in timings],
            "nan_steps": [t["nan_steps"] for t in timings],
            "black_frames": [t["black_frames"] for t in timings],
        }), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
