"""Инпейнтинг одежды: SDXL-inpainting (OpenRAIL++-M — коммерческое использование разрешено)."""
import numpy as np
from PIL import Image

from .config import PipelineConfig


class SuitInpainter:
    def __init__(self, cfg: PipelineConfig):
        import torch
        from diffusers import StableDiffusionXLInpaintPipeline

        self.cfg = cfg
        self.torch = torch
        cuda = cfg.device == "cuda"
        self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            cfg.inpaint_model,
            torch_dtype=torch.float16 if cuda else torch.float32,
            variant="fp16" if cuda else None,
            use_safetensors=True,
            requires_safety_checker=False,
        )
        if cuda and cfg.low_vram:
            # Для 4 ГБ: sequential offload (пик ~2–3 ГБ VRAM)
            self.pipe.enable_sequential_cpu_offload()
            self.pipe.enable_vae_tiling()
            self.pipe.enable_attention_slicing()
        else:
            self.pipe.to(cfg.device)
# self.pipe.enable_vae_slicing()  # удалено в новых diffusers
        self.pipe.set_progress_bar_config(disable=True)

    def run(self, rgb: np.ndarray, mask: np.ndarray, seed: int) -> np.ndarray:
        h, w = rgb.shape[:2]
        # Привести маску к размеру изображения (фикс broadcast error)
        mask_img = Image.fromarray(mask).resize((w, h), Image.NEAREST)
        mask = np.asarray(mask_img)
        
        generator = self.torch.Generator(device="cpu").manual_seed(seed)
        out = self.pipe(
            prompt=self.cfg.prompt,
            negative_prompt=self.cfg.negative_prompt,
            image=Image.fromarray(rgb),
            mask_image=Image.fromarray(mask),
            height=h, width=w,
            strength=self.cfg.strength,
            guidance_scale=self.cfg.guidance,
            num_inference_steps=self.cfg.num_steps,
            generator=generator,
        ).images[0]
        return np.asarray(out.convert("RGB"), dtype=np.uint8)