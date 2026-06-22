from __future__ import annotations

import asyncio
import logging
import signal
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from routers import blacklist, moderate, stats
from services.blacklist_service import BlacklistService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("moderation-api")


def _build_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = BlacklistService()
        try:
            service.semantic.initialize()
        except Exception as e:
            logger.warning(
                "Semantic filter init failed (model download may be pending): %s",
                e,
            )

        app.state.blacklist_service = service
        app.state._service_stop = threading.Event()

        def _start_init_thread():
            try:
                service.semantic.initialize()
                logger.info(
                    "Semantic filter ready (words=%d)", service.semantic.size
                )
            except Exception as e:
                logger.error("Semantic filter init error: %s", e)

        init_thread = threading.Thread(
            target=_start_init_thread, name="semantic-init", daemon=True
        )
        init_thread.start()

        service.start_background_watcher()
        logger.info(
            "Blacklist watcher started (version=%d, trie=%d, ac=%d)",
            service.version,
            service.trie.size,
            service.ac.size,
        )

        yield

        logger.info("Shutting down watcher...")
        service.stop_background_watcher()
        app.state._service_stop.set()

    app = FastAPI(
        title="UGC Moderation API",
        description=(
            "内容审核三层管道服务：\n"
            "1. Trie树前缀匹配（O(n)基础词表）\n"
            "2. AC自动机+拼音预处理（谐音/拆字）\n"
            "3. sentence-transformers语义向量检索（隐喻/句式变换）"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_process_time_header(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            dt_ms = (time.perf_counter() - start) * 1000
            logger.exception("Unhandled error after %.2fms", dt_ms)
            if isinstance(exc, (ValidationError, ValueError)):
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": str(exc)},
                )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "internal server error"},
            )
        dt_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Processing-Time-Ms"] = f"{dt_ms:.3f}"
        if dt_ms > 100.0 and request.url.path.endswith("/moderate"):
            logger.warning(
                "SLOW moderate request: %.2fms path=%s", dt_ms, request.url.path
            )
        return response

    @app.get("/health", tags=["system"])
    async def health(request: Request) -> dict:
        service: BlacklistService = request.app.state.blacklist_service
        return {
            "status": "ok",
            "version": service.version,
            "trie_size": service.trie.size,
            "ac_size": service.ac.size,
            "semantic_size": service.semantic.size,
            "semantic_ready": service.semantic.is_ready(),
        }

    @app.get("/", tags=["system"])
    async def root() -> dict:
        return {
            "name": "UGC Moderation API",
            "version": "1.0.0",
            "docs": "/docs",
        }

    app.include_router(moderate.router)
    app.include_router(blacklist.router)
    app.include_router(stats.router)

    return app


app = _build_app()


def _install_signal_handlers() -> None:
    if sys.platform == "win32":
        return

    def _handler(sig, frame):
        logger.info("Received signal %s, shutting down gracefully...", sig)
        try:
            svc: BlacklistService = app.state.blacklist_service
            svc.stop_background_watcher()
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


_install_signal_handlers()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
        loop="uvloop" if sys.platform != "win32" else "auto",
        log_level="info",
    )
