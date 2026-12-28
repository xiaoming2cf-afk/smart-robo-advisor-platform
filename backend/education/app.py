"""Single-origin production entry point for the classroom and its built React UI."""

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import accounts, classroom, cutover, trading
from .database import connect, hash_password, initialize

DIST = Path(__file__).resolve().parents[2] / "dist"
PREFIX = "/api/education"
TITLE = "智能投顾虚拟仿真实验平台"


def create_app() -> FastAPI:
    hosted = bool(os.getenv("RENDER"))
    research = not hosted and os.getenv("LAB_RESEARCH") == "1"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        legacy = os.getenv("DATABASE_URL")
        external = os.getenv("LAB_DATABASE_URL") if hosted else None
        db = connect(external if external is not None else legacy, hosted)
        try:
            application.state.legacy = hosted and external is None
            if application.state.legacy:
                cutover.prepare_legacy(db)
            elif external and legacy:
                cutover.migrate(db, legacy)
            initialize(db, hosted)
            application.state.db = db
            application.state.storage = "external-postgres" if external else db.dialect.name
            application.state.dummy_hash = hash_password(secrets.token_urlsafe(24))
            yield
        finally:
            db.dispose()

    app = FastAPI(title=TITLE, lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None)
    app.state.secure = hosted or os.getenv("LAB_SECURE_COOKIES") == "1"
    app.state.research = research
    app.state.throttle = accounts.Throttle()
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def guards(request: Request, call_next):
        path = request.url.path
        # No CORS grants. A foreign page cannot attach this header without preflight.
        if (path.startswith(PREFIX) and request.method not in ("GET", "HEAD")
                and (request.headers.get("x-lab-request") != "1"
                     or request.headers.get("sec-fetch-site") == "cross-site")):
            return JSONResponse({"detail": "请从实验平台页面提交操作。"}, 403)
        response = await call_next(request)
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; font-src 'self' data:; worker-src 'self' blob:; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        # FastAPI defaults echo the rejected input, which may contain a password.
        field = exc.errors()[0]["loc"][-1]
        detail = {
            "username": "账号为 3 至 40 位字母、数字、点、下划线或短横线。",
            "password": "请检查密码长度，注册密码需要 8 至 128 位。",
            "newPassword": "新密码需要 8 至 128 位。",
            "quantity": "请输入 1 至 10000000 之间的整数份额。",
            "name": "名称需为 1 至 48 个字符。",
        }.get(field, "请求参数不正确，请检查输入。")
        return JSONResponse({"detail": detail}, 422)

    @app.get(PREFIX + "/health")
    def health(request: Request):
        # Startup verified the database. Frequent probes must not keep idle compute awake.
        return {"status": "ok", "service": TITLE, "storage": request.app.state.storage}

    for module in (accounts, classroom, trading):
        app.include_router(module.router, prefix=PREFIX)

    if research:
        # Legacy demo ledgers are shared, so only the owner may open the research workspace.
        from backend.main import app as research_app
        app.include_router(research_app.router, dependencies=[Depends(accounts.owner)])

    @app.get("/")
    def home():
        index = DIST / "index.html"
        if not index.is_file():
            return JSONResponse({"detail": "请先构建前端，开发时从 Vite 打开平台。"}, 503)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    app.mount("/assets", StaticFiles(directory=DIST / "assets", check_dir=False), name="assets")
    return app


app = create_app()
