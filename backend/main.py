"""
AI Travel Concierge – FastAPI Application Entry Point
Configures the app, middleware, routes, and lifecycle hooks.
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import get_settings
from database import init_db
from monitoring.logger import setup_logging, get_logger
from monitoring.metrics import get_metrics_store
from routes.chat import router as chat_router
from routes.documents import router as documents_router

# Initialize logging first
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    logger.info("🚀 AI Travel Concierge starting up...")
    await init_db()
    logger.info("✅ Database initialized")
    logger.info("✅ Application ready")
    yield
    logger.info("👋 AI Travel Concierge shutting down...")


# ─── Application Factory ───

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="AI Travel Concierge",
        description=(
            "An advanced AI-powered travel assistant with tool-calling capabilities, "
            "RAG document retrieval, and real-time travel information."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ─── CORS Middleware ───
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Request Logging Middleware ───
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        duration = time.time() - start

        # Skip logging for health checks and static assets
        path = request.url.path
        if path not in ("/health", "/favicon.ico"):
            logger.info(
                f"{request.method} {path} → {response.status_code} ({duration:.3f}s)"
            )
        return response

    # ─── Routes ───
    app.include_router(chat_router)
    app.include_router(documents_router)

    @app.get("/health", tags=["System"])
    async def health_check():
        """Health check endpoint for monitoring and deployment."""
        return {
            "status": "healthy",
            "service": "AI Travel Concierge",
            "version": "1.0.0",
        }

    @app.get("/api/metrics", tags=["System"])
    async def get_metrics():
        """Get application performance metrics."""
        metrics = get_metrics_store()
        return metrics.get_metrics()

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Global exception handler for unhandled errors."""
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An internal error occurred. Please try again.",
                "type": type(exc).__name__,
            },
        )

    return app


# Create the app instance
app = create_app()

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
        log_level="info",
    )
