"""GET /api/v1/status/{job_id} — текущий статус генерации."""
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_api_key
from app.db.models.job import Job
from app.schemas.job import JobStatus

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/status/{job_id}", response_model=JobStatus)
def get_status(job_id: uuid.UUID, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    out = JobStatus.model_validate(job)
    if job.avatar_path:
        out.avatar_url = f"/avatars/{job.avatar_path}"
    return out