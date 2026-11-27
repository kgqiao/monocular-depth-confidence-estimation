"""The HTTP and WebSocket API of the engine, and the built frontend.

    GET  /api/state                 the status, and every option the UI offers
    POST /api/source                {"kind": "camera", "index": 0} or {"kind": "video", "name": "clip.mp4"}
    POST /api/source/stop
    POST /api/pause                 {"paused": true}
    POST /api/settings              any of checkpoint, precision, short_side, calibrated, pacing
    GET  /api/luts                  each lookup table as base64 of 256 RGB triples
    GET  /api/checkpoints/remote    the runs of the Hugging Face repository
    POST /api/checkpoints/fetch     {"run": "m1-no-temporal"}
    WS   /ws                        status as JSON text, frames as binary (see engine.py)

A socket gets the newest frame only: a frame that the browser has no time for
is replaced by the next one.
"""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import assets, luts
from .engine import SHORT_SIDES, Engine
from .model import PRECISIONS, describe
from .paths import FRONTEND_DIST, LUT_DIR
from .sources import PACINGS, SourceError, list_cameras, list_videos, video_path


class SourceRequest(BaseModel):
    kind: str
    index: int = 0
    name: str = ""


class PauseRequest(BaseModel):
    paused: bool


class SettingsRequest(BaseModel):
    checkpoint: str | None = None
    precision: str | None = None
    short_side: int | None = None
    calibrated: bool | None = None
    pacing: str | None = None


class FetchRequest(BaseModel):
    run: str
    revision: str | None = None


class Client:
    """One socket: the newest status and the newest frame that it has not sent yet."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self._event = asyncio.Event()
        self._status: dict | None = None
        self._frame: bytes | None = None

    def push(self, message: dict | bytes) -> None:
        """Called from the engine thread."""
        self._loop.call_soon_threadsafe(self._set, message)

    def _set(self, message: dict | bytes) -> None:
        if isinstance(message, bytes):
            self._frame = message
        else:
            self._status = message
        self._event.set()

    async def send_all(self, ws: WebSocket) -> None:
        while True:
            await self._event.wait()
            self._event.clear()
            status, frame, self._status, self._frame = self._status, self._frame, None, None
            if status is not None:
                await ws.send_text(json.dumps(status))
            if frame is not None:
                await ws.send_bytes(frame)


def options() -> dict:
    return {
        "checkpoints": [describe(run).to_dict() for run in assets.local_runs()],
        "cameras": list_cameras(),
        "videos": [asdict(v) for v in list_videos()],
        "short_sides": list(SHORT_SIDES),
        "precisions": list(PRECISIONS),
        "pacings": list(PACINGS),
    }


def create_app(engine: Engine | None = None) -> FastAPI:
    engine = engine or Engine()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start()
        yield
        engine.shutdown()

    app = FastAPI(title="use-confhead", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/api/state")
    async def state() -> dict:
        return {"status": engine.status(), "options": await run_in_threadpool(options)}

    @app.post("/api/source")
    async def start_source(request: SourceRequest) -> dict:
        if request.kind == "video":
            try:
                video_path(request.name)
            except SourceError as e:
                raise HTTPException(404, str(e)) from None
            engine.set_source({"kind": "video", "name": request.name})
        elif request.kind == "camera":
            engine.set_source({"kind": "camera", "index": request.index})
        else:
            raise HTTPException(422, f"source kind {request.kind!r}: use camera or video")
        return {"ok": True}

    @app.post("/api/source/stop")
    async def stop_source() -> dict:
        engine.set_source(None)
        return {"ok": True}

    @app.post("/api/pause")
    async def pause(request: PauseRequest) -> dict:
        engine.set_paused(request.paused)
        return {"ok": True}

    @app.post("/api/settings")
    async def settings(request: SettingsRequest) -> dict:
        changes = {k: v for k, v in request.model_dump().items() if v is not None}
        try:
            return asdict(engine.update_settings(**changes))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/api/luts")
    async def lut_tables() -> list[dict]:
        return [{"name": name, "rgb": base64.b64encode(table.tobytes()).decode()}
                for name, table in luts.all_tables(LUT_DIR).items()]

    @app.get("/api/checkpoints/remote")
    async def remote_checkpoints() -> dict:
        try:
            return {"repo": assets.REPO_ID, "runs": await run_in_threadpool(assets.remote_runs)}
        except Exception as e:
            raise HTTPException(502, f"Hugging Face did not list {assets.REPO_ID}: {e}") from None

    @app.post("/api/checkpoints/fetch")
    async def fetch_checkpoint(request: FetchRequest) -> dict:
        try:
            path = await run_in_threadpool(assets.fetch_head, request.run, assets.REPO_ID, request.revision)
        except Exception as e:
            raise HTTPException(502, f"Hugging Face did not give {request.run}: {e}") from None
        return {"run": request.run, "path": str(path)}

    @app.websocket("/ws")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        client = Client(asyncio.get_running_loop())
        client.push(engine.status())
        engine.subscribe(client.push)
        sender = asyncio.create_task(client.send_all(ws))
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            engine.unsubscribe(client.push)
            sender.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await sender

    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    else:
        @app.get("/")
        async def no_frontend() -> PlainTextResponse:
            return PlainTextResponse(f"The API is up, but {FRONTEND_DIST} does not exist.\n"
                                     "Build the frontend: cd use-confhead/frontend && npm install && npm run build\n")

    return app
