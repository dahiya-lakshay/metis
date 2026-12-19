"""
METIS Enterprise Knowledge Intelligence API
Main FastAPI application entry point.
"""
import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.database import init_db
from app.core.logging import logger
from app.api.v1.router import api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle: startup and shutdown."""
    logger.info("METIS API starting up...")

    # Initialize database
    await init_db()

    # Load both models before serving, so the first upload and the first
    # question do not pay for it. get_reranker() handles its own failures.
    try:
        from app.services.ingestion import get_embedding_model
        await asyncio.to_thread(get_embedding_model)
        logger.info("Embedding model warmed up")
    except Exception as e:
        logger.warning(f"Embedding model warmup failed: {e}")

    from app.services.retrieval import get_reranker
    await asyncio.to_thread(get_reranker)

    logger.info("METIS API ready", extra={"port": settings.api_port})
    yield

    logger.info("METIS API shutting down")


app = FastAPI(
    title="METIS Enterprise Knowledge Intelligence API",
    description=(
        "Enterprise GenAI Knowledge Assistant with RAG pipeline, "
        "hybrid retrieval, citation grounding, evaluation, guardrails, and observability."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request timing middleware
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = round((time.time() - start) * 1000, 2)
    response.headers["X-Response-Time"] = f"{elapsed}ms"
    return response


# Global error handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."},
    )


# Include all routes
app.include_router(api_router)


@app.get("/")
async def root():
    return {
        "service": "METIS Enterprise Knowledge Intelligence API",
        "version": "1.0.0",
        "docs": "/api/docs",
        "health": "/api/v1/health",
    }
