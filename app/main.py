from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.db.base import Base
from app.db.session import engine
from app.db import models  # noqa: F401  регистрирует таблицы

settings = get_settings()
app = FastAPI(title="Avatar Generator", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(api_router, prefix="/api/v1")
Path(settings.storage_dir).mkdir(parents=True, exist_ok=True)
app.mount("/avatars", StaticFiles(directory=settings.storage_dir), name="avatars")


@app.on_event("startup")
def on_startup():
    Base.metadata.create_all(bind=engine)


@app.get("/health")
def health():
    return {"status": "ok"}