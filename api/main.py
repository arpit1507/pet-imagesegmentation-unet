from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import (
    APP_NAME,
    APP_VERSION,
    MODEL_PATH,
    CONFIG_PATH,
    ALLOWED_ORIGINS
)

from fastapi.middleware.cors import CORSMiddleware

from api.services.inference import InferenceService

from api.routes import health, prediction


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.inference_service = InferenceService(
        model_path=MODEL_PATH,
        config_path=CONFIG_PATH
    )

    try:

        yield

    finally:

        del app.state.inference_service


app = FastAPI(

    title=APP_NAME,

    description=(
        "Pet image segmentation using "
        "U-Net and ONNX Runtime"
    ),

    version=APP_VERSION,

    lifespan=lifespan
)

app.add_middleware(

    CORSMiddleware,

    allow_origins=ALLOWED_ORIGINS,

    allow_credentials=False,

    allow_methods=[
        "GET",
        "POST"
    ],

    allow_headers=[
        "Content-Type"
    ],

    expose_headers=[
        "X-Inference-Ms",
        "X-Threshold"
    ]
)

app.include_router(health.router)

app.include_router(prediction.router)


@app.get("/", tags=["System"])
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "documentation": "/docs",
        "health": "/health"
    }