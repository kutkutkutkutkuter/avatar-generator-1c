"""Синглтон пайплайна: модели грузятся один раз."""
from functools import lru_cache

from pipeline import AvatarPipeline, PipelineConfig


@lru_cache(maxsize=1)
def get_pipeline() -> AvatarPipeline:
    cfg = PipelineConfig()
    return AvatarPipeline(cfg)