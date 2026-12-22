"""
FastAPI entry point for the AI-Based Interactive 3D Bone Visualization demo.

Run locally from the backend/ directory on Windows:
    .\\venv\\Scripts\\python.exe -m uvicorn app.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.ai.classifier import mura_classifier
from app.api.routes import router
from app.config import APP_TITLE, APP_VERSION, OUTPUTS_DIR, UPLOADS_DIR

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the pretrained MURA DenseNet-169 model once at backend startup."""
    loaded = mura_classifier.load()
    if loaded:
        logger.info(
            "Loaded MURA classifier: %s on %s",
            mura_classifier.model_name,
            mura_classifier.device,
        )
    else:
        logger.warning("MURA classifier not loaded: %s", mura_classifier.load_error)
    yield


app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=(
        "Demo proof-of-concept converting 2D hand X-rays into approximate 2.5D "
        "bone visualizations with AI-based abnormality classification. "
        "Not intended for clinical diagnosis."
    ),
    lifespan=lifespan,
)

# Allow local frontend development servers to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve saved uploads and generated outputs via simple file-based storage
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

app.include_router(router)
