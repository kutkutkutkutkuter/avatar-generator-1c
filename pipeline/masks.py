"""Геометрия масок: защита лица/волос, маска одежды, расширение холста под пиджак."""
import math

import cv2
import numpy as np


def feather(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return cv2.GaussianBlur(mask, (k, k), 0)


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, kernel)


def person_binary(alpha: np.ndarray) -> np.ndarray:
    binm = (alpha > 127).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binm = cv2.morphologyEx(binm, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binm)
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    if n <= 1:
        return filled
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == idx) * 255).astype(np.uint8)


def head_protect_mask(shape, bbox) -> np.ndarray:
    """Эллипс защиты: лицо + волосы (до 0.8 высоты лица вверх) + шея (0.3 вниз)."""
    h, w = shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    fw, fh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    center = (int(round(cx)), int(round(cy - 0.25 * fh)))
    axes = (int(round(0.75 * fw)), int(round(1.05 * fh)))
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, thickness=-1)
    return mask


def clothing_mask(person_bin: np.ndarray, protect: np.ndarray) -> np.ndarray:
    return cv2.bitwise_and(person_bin, cv2.bitwise_not(protect))


def ensure_torso(rgb: np.ndarray, alpha: np.ndarray, person: np.ndarray,
                 bbox, ratio: float):
    h, w = alpha.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    fw, fh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2.0
    need = ((int(math.ceil(y2 + ratio * fh)) - h) + 7) // 8 * 8
    extra = np.zeros_like(alpha)
    if need <= 0:
        return rgb, alpha, person, extra

    rgb = cv2.copyMakeBorder(rgb, 0, need, 0, 0, cv2.BORDER_REPLICATE)
    alpha = cv2.copyMakeBorder(alpha, 0, need, 0, 0, cv2.BORDER_CONSTANT, value=0)
    person = cv2.copyMakeBorder(person, 0, need, 0, 0, cv2.BORDER_CONSTANT, value=0)
    extra = cv2.copyMakeBorder(extra, 0, need, 0, 0, cv2.BORDER_CONSTANT, value=0)
    hn = h + need

    xs = np.flatnonzero(alpha[h - 1] > 127)
    if xs.size >= 2:
        xl, xr = float(xs[0]), float(xs[-1])
    else:
        xl, xr = cx - 0.8 * fw, cx + 0.8 * fw
    mid, span = (xl + xr) / 2.0, max(xr - xl, 1.6 * fw)
    pts = np.array([
        [int(xl), h - 1], [int(xr), h - 1],
        [int(mid + 0.75 * span), hn - 1], [int(mid - 0.75 * span), hn - 1],
    ], dtype=np.int32)
    cv2.fillPoly(extra, [pts], 255)
    return rgb, alpha, person, extra