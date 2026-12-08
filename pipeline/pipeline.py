"""Оркестратор: детекция -> маска -> инпейнт -> фирменный фон -> проверка сходства."""
import time
from dataclasses import dataclass, field

import numpy as np

from . import imaging, masks
from .config import PipelineConfig
from .faces import FaceAnalyzer
from .generation import SuitInpainter
from .segmentation import PersonSegmenter


@dataclass
class AvatarResult:
    image: np.ndarray
    similarity: float
    metrics: dict = field(default_factory=dict)
    debug: dict = field(default_factory=dict)


class AvatarPipeline:
    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or PipelineConfig()
        self.faces = FaceAnalyzer(self.cfg.device, self.cfg.det_size)
        self.segmenter = PersonSegmenter(self.cfg.seg_model)
        self.inpainter = SuitInpainter(self.cfg)

    def run(self, photo: bytes) -> AvatarResult:
        cfg = self.cfg
        t, step_ms = time.perf_counter(), {}

        def mark(name):
            nonlocal t
            step_ms[name] = round((time.perf_counter() - t) * 1000)
            t = time.perf_counter()

        src = imaging.load_normalized(photo, cfg.work_size)
        face = self.faces.analyze_source(src, cfg)
        mark("detect")

        alpha = self.segmenter.alpha(src)
        person = masks.person_binary(alpha)
        mark("segment")

        # Сохраняем оригинальную высоту до увеличения
        h_orig = src.shape[0]
        h_orig = src.shape[0]
        src, alpha, person, extra = masks.ensure_torso(
            src, alpha, person, face.bbox, cfg.torso_ratio
        )
        # Корректируем bbox лица на добавленные пиксели
        need = src.shape[0] - h_orig
        face_bbox_adjusted = face.bbox.copy()
        face_bbox_adjusted[1] += need  # y1
        face_bbox_adjusted[3] += need  # y2
        protect = masks.head_protect_mask(src.shape, face_bbox_adjusted)
        clothing = masks.clothing_mask(np.maximum(person, extra), protect)
        inpaint_mask = masks.feather(masks.dilate(clothing, 7), 5)
        mark("masks")

        seed = (cfg.seed if cfg.seed is not None
                else int(np.random.default_rng().integers(0, 2**31 - 1)))
        generated = self.inpainter.run(src, inpaint_mask, seed)
        mark("inpaint")

        restored = imaging.paste_original(src, generated, masks.feather(protect, 9))
        silhouette = masks.feather(np.maximum(alpha, extra), 2)
        bg = imaging.vertical_gradient(src.shape[0], src.shape[1], cfg.bg_top, cfg.bg_bottom)
        composed = imaging.blend(restored, silhouette, bg)
        mark("compose")

        avatar = imaging.square_crop(composed, face.bbox, cfg.out_size)
        similarity = self.faces.verify(avatar, face.embedding, cfg)
        mark("verify")

        metrics = {
            "similarity": round(similarity, 4),
            "det_score": round(face.det_score, 3),
            "sharpness": round(face.sharpness, 1),
            "turn": round(face.turn, 3),
            "face_width_px": round(face.width),
            "seed": seed,
            "steps_ms": step_ms,
            "models": {"seg": cfg.seg_model, "inpaint": cfg.inpaint_model},
        }
        debug = {"source": src, "person_alpha": alpha, "protect": protect,
                 "inpaint_mask": inpaint_mask, "generated": generated, "composed": composed}
        return AvatarResult(image=avatar, similarity=similarity, metrics=metrics, debug=debug)