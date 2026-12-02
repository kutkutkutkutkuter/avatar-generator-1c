"""Сегментация человека (rembg). Код rembg — MIT; лицензия зависит от выбранных весов."""
import numpy as np
from PIL import Image

from .errors import PipelineError


class PersonSegmenter:
    def __init__(self, model_name: str = "isnet-general-use"):
        from rembg import new_session
        self.session = new_session(model_name)

    def alpha(self, rgb: np.ndarray) -> np.ndarray:
        from rembg import remove
        mask = remove(Image.fromarray(rgb), session=self.session, only_mask=True)
        a = np.asarray(mask, dtype=np.uint8)
        if a.shape != rgb.shape[:2]:
            a = np.asarray(
                mask.resize((rgb.shape[1], rgb.shape[0]), Image.LANCZOS),
                dtype=np.uint8,
            )
        if float((a > 127).mean()) < 0.01:
            raise PipelineError(
                "SEGMENTATION_FAILED", "Не удалось выделить человека на фото."
            )
        return a