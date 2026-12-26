import numpy as np


class PersonDetector:
    def __init__(self, weights, imgsz, min_conf, device=0, batch=16):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.min_conf = min_conf
        self.device = device
        self.batch = batch

    def __call__(self, frames_rgb):
        out = []
        for i in range(0, len(frames_rgb), self.batch):
            chunk = [np.ascontiguousarray(f[..., ::-1]) for f in frames_rgb[i:i + self.batch]]
            res = self.model.predict(
                chunk, imgsz=self.imgsz, conf=self.min_conf, classes=[0],
                device=self.device, verbose=False, half=True,
            )
            for r in res:
                b = r.boxes
                out.append(np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()].reshape(-1, 5))
        return out


def above(dets, conf):
    return dets[dets[:, 4] >= conf, :4]
