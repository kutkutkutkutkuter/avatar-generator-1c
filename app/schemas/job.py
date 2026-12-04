"""Pydantic-схемы запросов и ответов API."""
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class JobAccepted(BaseModel):
    job_id: uuid.UUID
    status: str


class JobStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    employee_id: str
    status: str
    similarity: float | None = None
    error_code: str | None = None
    avatar_url: str | None = None
    created_at: datetime
    updated_at: datetime