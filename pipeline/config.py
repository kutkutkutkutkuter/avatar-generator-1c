"""Конфигурация пайплайна (значения переопределяются через .env / параметры CLI)."""
import os
from dataclasses import dataclass
from pathlib import Path

# Загрузка .env, если он есть (значения по умолчанию работают и без него)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


@dataclass(frozen=True)
class PipelineConfig:
    device: str = os.getenv("DEVICE", "cuda")
    work_size: int = int(os.getenv("WORK_SIZE", "1024"))
    out_size: int = int(os.getenv("OUT_SIZE", "1024"))
    det_size: int = int(os.getenv("DET_SIZE", "640"))
    min_face_px: int = int(os.getenv("MIN_FACE_PX", "120"))
    min_det_score: float = float(os.getenv("MIN_DET_SCORE", "0.50"))
    min_sharpness: float = float(os.getenv("MIN_SHARPNESS", "40.0"))
    max_turn: float = float(os.getenv("MAX_TURN", "0.45"))
    sim_threshold: float = float(os.getenv("SIM_THRESHOLD", "0.60"))
    torso_ratio: float = float(os.getenv("TORSO_RATIO", "1.2"))
    seg_model: str = os.getenv("SEG_MODEL", "isnet-general-use")
    inpaint_model: str = os.getenv(
        "INPAINT_MODEL", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    )
    num_steps: int = int(os.getenv("NUM_STEPS", "30"))
    guidance: float = float(os.getenv("GUIDANCE", "7.5"))
    strength: float = float(os.getenv("STRENGTH", "0.99"))
    low_vram: bool = os.getenv("LOW_VRAM", "false").lower() == "true"
    seed: int | None = (
        int(os.getenv("SEED"))
        if os.getenv("SEED") not in (None, "", "null")
        else None
    )
    bg_top: str = os.getenv("BG_TOP", "#F5F7FA")
    bg_bottom: str = os.getenv("BG_BOTTOM", "#D9E2EC")
    prompt: str = os.getenv(
        "PROMPT",
        "professional corporate studio portrait, dark navy business suit, "
        "white shirt, neat tie, soft studio lighting, photorealistic, high quality",
    )
    negative_prompt: str = os.getenv(
        "NEGATIVE_PROMPT",
        "cartoon, anime, deformed, bad anatomy, extra limbs, blurry, low quality, "
        "text, watermark, logo, casual clothes, t-shirt, hoodie",
    )