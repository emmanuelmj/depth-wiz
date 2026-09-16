import sys
import asyncio
from pathlib import Path
import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Windows socket abort protection
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from backend.api.routes import router
from backend.api.streaming import router as streaming_router
from backend.api.telemetry import router as telemetry_router
from backend.api.request_limits import RequestLimitsMiddleware


class PublicDataFiles(StaticFiles):
    async def get_response(self, path, scope):
        if Path(os.path.normpath(path)).parts[:1] == ("render-telemetry",):
            from starlette.exceptions import HTTPException
            raise HTTPException(404)
        return await super().get_response(path, scope)

app = FastAPI(
    title="DepthWizard Geospatial Engine",
    description="ISRO PS-26175: Single-View Height Estimation and 3D Flythrough",
    version="1.0.0"
)

# CORS configuration for Vite Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5180",
        "http://127.0.0.1:5180",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLimitsMiddleware)

# Static directory mounting
BASE_DIR = Path(__file__).resolve().parent
if getattr(sys, "frozen", False):
    EXE_DIR = Path(sys.executable).resolve().parent
    MEI_DIR = Path(getattr(sys, "_MEIPASS", EXE_DIR))
    DATA_DIR = EXE_DIR / "data" if (EXE_DIR / "data").exists() else MEI_DIR / "data"
    STATIC_DIR = MEI_DIR / "backend" / "static" if (MEI_DIR / "backend" / "static").exists() else BASE_DIR / "static"
    FRONTEND_DIST = MEI_DIR / "frontend" / "dist" if (MEI_DIR / "frontend" / "dist").is_dir() else EXE_DIR / "frontend" / "dist"
else:
    APP_ROOT = BASE_DIR.parent
    STATIC_DIR = BASE_DIR / "static"
    DATA_DIR = APP_ROOT / "data"
    FRONTEND_DIST = APP_ROOT / "frontend" / "dist"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/data", PublicDataFiles(directory=str(DATA_DIR)), name="data")

# Register API Router
app.include_router(router)
app.include_router(streaming_router)
app.include_router(telemetry_router)

# Mount production frontend if built
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8010, reload=True)

