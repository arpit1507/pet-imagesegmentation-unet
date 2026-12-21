from fastapi import APIRouter, Depends

from api.config import API_PREFIX

from api.dependencies import get_inference_service

from api.services.inference import InferenceService

from api.schemas.response import (
    HealthResponse,
    ModelInfoResponse
)


router = APIRouter(
    tags=["System"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health(

    service: InferenceService = Depends(
        get_inference_service
    )

):

    return {
        "status": "ready",
        "model": service.config["model_name"]
    }


@router.get(
    f"{API_PREFIX}/model/info",
    response_model=ModelInfoResponse
)
def model_info(

    service: InferenceService = Depends(
        get_inference_service
    )

):

    return service.config