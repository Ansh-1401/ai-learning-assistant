import os
import sys

# Windows environment workaround: add local package directory to path if it exists
local_package_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "package"))
if os.path.exists(local_package_dir):
    sys.path.insert(0, local_package_dir)

import logging
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from app.core.config import settings
from app.core.database import engine, Base
from app.routers import roadmap, project, chat

# 1. Setup Logging
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 2. Initialize Database Tables
try:
    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized successfully.")
except Exception as e:
    logger.critical(f"Database initialization failed: {e}")

# 3. Initialize FastAPI App
app = FastAPI(
    title="AI Learning Assistant API",
    description="A FastAPI backend to generate personalized roadmaps, recommend projects, and answer follow-up questions via RAG.",
    version="1.0.0"
)

# 4. Register API Routers
app.include_router(roadmap.router)
app.include_router(project.router)
app.include_router(chat.router)

# 5. Global Exception Handlers
@app.exception_handler(RequestValidationError)
def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handles Pydantic validation errors and returns a readable response."""
    logger.warning(f"Request validation failed for path {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "details": exc.errors()
        }
    )

@app.exception_handler(Exception)
def generic_exception_handler(request: Request, exc: Exception):
    """Catch-all for unhandled exceptions to prevent server crash leak details."""
    logger.error(f"Unhandled server error on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please check server logs for details."
        }
    )

# 6. Status Endpoint
@app.get("/", tags=["Health"])
def health_check():
    """Service status checking endpoint."""
    llm_status = "configured" if (settings.GEMINI_API_KEY or settings.OPENAI_API_KEY) else "missing_keys"
    return {
        "status": "healthy",
        "service": "AI Learning Assistant API",
        "llm_provider": settings.LLM_PROVIDER,
        "llm_status": llm_status
    }
