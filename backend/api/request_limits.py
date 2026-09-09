"""Bound HTTP work before multipart parsing and keep upload spools in bounded memory."""
import threading

from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartParser
from starlette.responses import JSONResponse

UPLOAD_BODY_LIMIT = 41 * 1024 * 1024
DEFAULT_BODY_LIMIT = 64 * 1024
# Both files together are capped before parsing. This avoids unbounded/default
# filesystem spools while at most two upload bodies are admitted concurrently.
MultiPartParser.spool_max_size = UPLOAD_BODY_LIMIT


class RequestLimitsMiddleware:
    def __init__(self, app):
        self.app = app
        self.upload_slots = threading.BoundedSemaphore(2)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        is_upload = scope["path"] == "/api/upload"
        limit = UPLOAD_BODY_LIMIT if is_upload else (16 * 1024 if scope["path"] == "/api/render-telemetry" else DEFAULT_BODY_LIMIT)
        headers = dict(scope.get("headers", []))
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError()
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
        if length > limit:
            return await JSONResponse({"detail": "Request body is too large"}, status_code=413)(scope, receive, send)
        if is_upload and not self.upload_slots.acquire(blocking=False):
            return await JSONResponse({"detail": "Upload preparation is busy; retry shortly"}, status_code=503,
                                      headers={"Retry-After": "2"})(scope, receive, send)
        count = 0

        async def limited_receive():
            nonlocal count
            message = await receive()
            if message["type"] == "http.request":
                count += len(message.get("body", b""))
                if count > limit:
                    raise HTTPException(413, "Request body is too large")
            return message

        try:
            await self.app(scope, limited_receive, send)
        finally:
            if is_upload:
                self.upload_slots.release()
