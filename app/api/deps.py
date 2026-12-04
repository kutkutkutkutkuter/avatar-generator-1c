from fastapi import Header, HTTPException
from app.core.config import get_settings
from app.db.session import get_db


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if x_api_key != get_settings().api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


__all__ = ["require_api_key", "get_db"]