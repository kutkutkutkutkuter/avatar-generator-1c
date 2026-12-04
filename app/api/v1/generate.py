"""POST /api/v1/generate — принять фото, создать Job, запустить пайплайн синхронно."""
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_api_key
from app.core.config import get_settings
from app.db.models.job import Job
from app.schemas.job import JobAccepted
from app.services.pipeline_service import get_pipeline
from pipeline.errors import PipelineError

router = APIRouter(dependencies=[Depends(require_api_key)])
settings = get_settings()

MAX_SIZE = 10 * 1024 * 1024  # 10 МБ


@router.post("/generate", response_model=JobAccepted, status_code=202)
def generate(
    file: UploadFile = File(...),
    employee_id: str = Form(...),
    db: Session = Depends(get_db),
):
    data = file.file.read()
    if len(data) > MAX_SIZE:
        raise HTTPException(413, "Файл слишком большой (>10 МБ)")

    job = Job(employee_id=employee_id, status="pending")
    db.add(job)
    db.commit()
    db.refresh(job)

    try:
        job.status = "running"
        db.commit()

        result = get_pipeline().run(data)

        Path(settings.storage_dir).mkdir(parents=True, exist_ok=True)
        fname = f"{job.id}.png"
        (Path(settings.storage_dir) / fname).write_bytes(_png_bytes(result.image))

        job.status = "done"
        job.similarity = result.similarity
        job.avatar_path = fname
        db.commit()
    except PipelineError as e:
        job.status = "failed"
        job.error_code = e.code
        job.error_message = str(e)
        db.commit()
    except Exception as e:
        job.status = "failed"
        job.error_code = "INTERNAL"
        job.error_message = str(e)
        db.commit()

    return JobAccepted(job_id=job.id, status=job.status)


def _png_bytes(arr) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()