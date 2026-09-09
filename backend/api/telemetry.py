import json

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from backend.services import render_telemetry

router = APIRouter(prefix="/api/render-telemetry", tags=["Rendering diagnostics"])


@router.post("", status_code=201)
async def record_telemetry(request: Request):
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > render_telemetry.MAX_BODY_BYTES:
            raise HTTPException(413, "Telemetry body is limited to 16 KiB")
    try:
        record = json.loads(content)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise HTTPException(422, "Invalid telemetry JSON") from exc
    return await run_in_threadpool(render_telemetry.append_record, record)


@router.get("/{session_id}")
def get_telemetry(session_id: str, limit: int = Query(100, ge=1, le=render_telemetry.MAX_RECORDS)):
    return render_telemetry.session_records(session_id, limit)
