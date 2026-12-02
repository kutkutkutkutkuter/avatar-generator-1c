"""Smoke-тест: детекция лица + сегментация + маски (без тяжёлой генерации)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.config import PipelineConfig
from pipeline.faces import FaceAnalyzer
from pipeline.segmentation import PersonSegmenter
from pipeline import masks, imaging


def main():
    if len(sys.argv) < 2:
        print("Использование: python smoke_test.py <photo.jpg> [cpu|cuda]")
        sys.exit(1)
    
    photo_path = Path(sys.argv[1])
    device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    
    if not photo_path.exists():
        print(f"Файл не найден: {photo_path}")
        sys.exit(1)
    
    print(f"Загрузка фото: {photo_path}")
    rgb = imaging.load_normalized(photo_path.read_bytes(), work_size=768)
    print(f"Размер: {rgb.shape}")
    
    cfg = PipelineConfig(device=device, low_vram=(device == "cuda"))
    
    print("Детекция лица...")
    faces = FaceAnalyzer(device, det_size=640)
    face = faces.analyze_source(rgb, cfg)
    print(f"Лицо OK: bbox={face.bbox}, det_score={face.det_score:.3f}, "
          f"sharpness={face.sharpness:.1f}, turn={face.turn:.3f}")
    
    print("Сегментация человека...")
    seg = PersonSegmenter(cfg.seg_model)
    alpha = seg.alpha(rgb)
    person = masks.person_binary(alpha)
    print(f"Маска человека: {float((person > 127).mean()) * 100:.1f}% пикселей")
    
    print("Генерация масок...")
    protect = masks.head_protect_mask(rgb.shape, face.bbox)
    clothing = masks.clothing_mask(person, protect)
    
    print("Сохранение результатов...")
    Image.fromarray(rgb).save("smoke_person.png")
    Image.fromarray(protect).save("smoke_protect.png")
    Image.fromarray(clothing).save("smoke_clothing.png")
    
    print(" Smoke-тест прошёл успешно!")
    print("Открой файлы: smoke_person.png, smoke_protect.png, smoke_clothing.png")


if __name__ == "__main__":
    main()