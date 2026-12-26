from dataclasses import dataclass, field

MOT_FPS = 30
LTX_FPS = 24
VISIBLE_S = 2.0
HIDDEN_S = 2.0
HORIZONS = (0.5, 1.0, 1.5, 2.0)
SEQUENCES = ("MOT17-02", "MOT17-04", "MOT17-09")
DETECTOR_COPY = "FRCNN"

PEDESTRIAN = 1
IGNORE_CLASSES = (2, 7, 8, 12)


@dataclass(frozen=True)
class Settings:
    width: int = 1024
    height: int = 576
    model_id: str = "Lightricks/LTX-Video-0.9.5"
    steps: int = 30
    guidance: float = 3.0
    decode_timestep: float = 0.05
    decode_noise_scale: float = 0.025
    image_cond_noise_scale: float = 0.025
    seeds: tuple = (0, 1, 2)
    prompt: str = (
        "Footage from a fixed surveillance camera overlooking an outdoor pedestrian area. "
        "The camera does not move. Realistic, continuous video."
    )
    negative_prompt: str = (
        "camera motion, zoom, pan, cut, scene change, blurry, distorted, low quality, artifacts"
    )
    detector: str = "yolo11x.pt"
    det_min_conf: float = 0.1
    det_conf: float = 0.3
    iou_thr: float = 0.3
    vis_thr: float = 0.25
    move_thr: float = 0.25
    track_buffer: int = 30
    track_high: float = 0.25
    track_low: float = 0.1
    track_match: float = 0.8
    keep_lost: int = 0
    extra: dict = field(default_factory=dict)
