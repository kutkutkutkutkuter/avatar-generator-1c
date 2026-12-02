"""Чистые операции с изображением: загрузка, градиент, композитинг, кроп (numpy + PIL)."""
import io

import numpy as np
from PIL import Image, ImageOps


def load_normalized(data: bytes, work_size: int) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    scale = work_size / max(img.size)
    size = (
        max(8, int(img.width * scale) // 8 * 8),
        max(8, int(img.height * scale) // 8 * 8),
    )
    return np.asarray(img.resize(size, Image.LANCZOS), dtype=np.uint8)


def _hex(color: str) -> np.ndarray:
    c = color.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def vertical_gradient(h: int, w: int, top: str, bottom: str) -> np.ndarray:
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    grad = _hex(top)[None, None, :] * (1.0 - t) + _hex(bottom)[None, None, :] * t
    return np.repeat(grad, w, axis=1).astype(np.uint8)


def blend(rgb: np.ndarray, alpha: np.ndarray, bg: np.ndarray) -> np.ndarray:
    a = alpha.astype(np.float32)[..., None] / 255.0
    return (
        rgb.astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    ).astype(np.uint8)


def paste_original(original: np.ndarray, generated: np.ndarray,
                   soft_mask: np.ndarray) -> np.ndarray:
    """Гарантия сохранения лица: пиксели лица/волос берём ИЗ ОРИГИНАЛА."""
    return blend(original, soft_mask, generated)


def square_crop(rgb: np.ndarray, bbox, out_size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    fh = y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0 + 0.35 * fh
    side = int(min(w, h, max(3.0 * fh, 320)))
    x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    y0 = int(np.clip(round(cy - side / 2), 0, h - side))
    crop = Image.fromarray(rgb[y0:y0 + side, x0:x0 + side])
    return np.asarray(crop.resize((out_size, out_size), Image.LANCZOS), dtype=np.uint8)