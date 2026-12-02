"""Локальный прогон: python -m pipeline photo.jpg -o avatar.png --debug-dir debug/"""
import argparse
import json
from pathlib import Path

from PIL import Image

from .config import PipelineConfig
from .errors import PipelineError
from .pipeline import AvatarPipeline


def main():
    p = argparse.ArgumentParser(description="Генератор корпоративного аватара (MVP)")
    p.add_argument("input")
    p.add_argument("-o", "--output", default="avatar.png")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--work-size", type=int, default=1024)
    p.add_argument("--sim-threshold", type=float, default=0.6)
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--bg-top", default="#F5F7FA")
    p.add_argument("--bg-bottom", default="#D9E2EC")
    p.add_argument("--debug-dir", default=None, help="сохранить промежуточные маски/кадры")
    a = p.parse_args()

    cfg = PipelineConfig(
        device=a.device,
        seed=a.seed,
        num_steps=a.steps,
        work_size=a.work_size,
        sim_threshold=a.sim_threshold,
        low_vram=a.low_vram,
        bg_top=a.bg_top,
        bg_bottom=a.bg_bottom,
    )
    pipe = AvatarPipeline(cfg)
    try:
        result = pipe.run(Path(a.input).read_bytes())
    except PipelineError as e:
        print(
            json.dumps(
                {"status": "failed", "code": e.code, "message": str(e)},
                ensure_ascii=False,
            )
        )
        raise SystemExit(2)

    Image.fromarray(result.image).save(a.output)
    if a.debug_dir:
        d = Path(a.debug_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in result.debug.items():
            Image.fromarray(arr).save(d / f"{name}.png")
    print(
        json.dumps(
            {"status": "done", "output": a.output, **result.metrics},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()