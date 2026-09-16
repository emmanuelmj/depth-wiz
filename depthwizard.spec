# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

ROOT = Path.cwd()

datas = [
    (str(ROOT / "frontend" / "dist"), "frontend/dist"),
    (str(ROOT / "backend" / "static"), "backend/static"),
    (str(ROOT / "backend" / "models"), "backend/models"),
]

hiddenimports = [
    "uvicorn",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "uvicorn.logging",
    "fastapi",
    "fastapi.staticfiles",
    "fastapi.middleware.cors",
    "starlette",
    "starlette.staticfiles",
    "starlette.exceptions",
    "starlette.routing",
    "pydantic",
    "webview",
    "webview.platforms.winforms",
    "webview.platforms.edgechromium",
    "torch",
    "torchvision",
    "scipy",
    "scipy.ndimage",
    "numpy",
    "PIL",
    "PIL.Image",
    "backend.api.routes",
    "backend.api.streaming",
    "backend.api.telemetry",
    "backend.services.mesh_exporter",
    "backend.services.height_model",
    "backend.services.semantic_model",
    "backend.services.joint_semantics",
    "backend.services.semantic_unet",
    "backend.services.reconstruction",
    "backend.services.scene_source",
    "backend.services.scene_stream",
]

a = Analysis(
    ["desktop_app.py"],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "notebook", "pytest"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DepthWizard",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # Keeps console open for diagnostic logs during review/evaluation
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DepthWizard",
)
