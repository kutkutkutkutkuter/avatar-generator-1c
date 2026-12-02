"""Детекция, контроль качества и верификация лица (InsightFace buffalo_l: SCRFD + ArcFace).

ВНИМАНИЕ: предобученные веса InsightFace разрешены только для некоммерческих
исследований; для промышленной эксплуатации нужна коммерческая лицензия.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import PipelineConfig
from .errors import PipelineError


@dataclass
class FaceInfo:
    bbox: np.ndarray        # x1, y1, x2, y2
    embedding: np.ndarray   # 512-мерный L2-нормированный ArcFace-эмбеддинг
    det_score: float
    sharpness: float
    turn: float

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # Эмбеддинги InsightFace уже L2-нормированы: dot == cosine similarity.
    return float(np.dot(a, b))


class FaceAnalyzer:
    def __init__(self, device: str = "cuda", det_size: int = 640):
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        # Автовыбор провайдеров: GPU если доступен, иначе CPU
        available = ort.get_available_providers()
        providers = [
            p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        self.app = FaceAnalysis(name="buffalo_l", providers=providers)
        ctx = 0 if "CUDAExecutionProvider" in providers else -1
        self.app.prepare(ctx_id=ctx, det_size=(det_size, det_size))

    def detect(self, rgb: np.ndarray) -> list:
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        return self.app.get(bgr)

    @staticmethod
    def _largest(faces: list):
        return max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

    def analyze_source(self, rgb: np.ndarray, cfg: PipelineConfig) -> FaceInfo:
        """Шаг 1-2: ровно одно лицо + проверки качества + эталонный эмбеддинг."""
        faces = self.detect(rgb)
        if not faces:
            raise PipelineError(
                "NO_FACE", "На фото не найдено лицо. Загрузите портрет анфас."
            )
        if len(faces) > 1:
            raise PipelineError(
                "MULTIPLE_FACES",
                "На фото несколько лиц — нужен индивидуальный портрет.",
            )
        f = faces[0]
        if float(f.det_score) < cfg.min_det_score:
            raise PipelineError(
                "LOW_QUALITY",
                "Лицо распознаётся неуверенно — замените фото.",
            )

        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in f.bbox)
        if (x2 - x1) < cfg.min_face_px:
            raise PipelineError(
                "FACE_TOO_SMALL",
                f"Лицо слишком мелкое ({x2 - x1}px) — нужно крупнее.",
            )
        crop = rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else 0.0
        if sharpness < cfg.min_sharpness:
            raise PipelineError(
                "LOW_QUALITY", "Фото размыто — загрузите более резкий портрет."
            )

        kps = f.kps  # 5 точек: глаза, нос, уголки рта
        eye_mid = (kps[0] + kps[1]) / 2.0
        eye_dist = float(np.linalg.norm(kps[1] - kps[0])) + 1e-6
        turn = abs(float(kps[2][0] - eye_mid[0])) / eye_dist
        if turn > cfg.max_turn:
            raise PipelineError(
                "POSE_NOT_FRONTAL", "Голова повёрнута — нужен портрет анфас."
            )

        return FaceInfo(
            bbox=f.bbox.astype(np.float32),
            embedding=f.normed_embedding,
            det_score=float(f.det_score),
            sharpness=sharpness,
            turn=turn,
        )

    def verify(self, avatar_rgb: np.ndarray, ref_embedding: np.ndarray,
               cfg: PipelineConfig) -> float:
        """Шаг 7: лицо на результате должно совпадать с исходным (cosine >= порога)."""
        faces = self.detect(avatar_rgb)
        if not faces:
            raise PipelineError(
                "VERIFY_NO_FACE", "На результате не детектируется лицо."
            )
        sim = cosine_similarity(ref_embedding, self._largest(faces).normed_embedding)
        if sim < cfg.sim_threshold:
            raise PipelineError(
                "LOW_SIMILARITY",
                f"Лицо изменилось: сходство {sim:.2f} < {cfg.sim_threshold:.2f}.",
            )
        return sim