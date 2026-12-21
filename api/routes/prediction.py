from io import BytesIO

from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    UploadFile,
    Form,
    Response
)

from api.config import API_PREFIX

from api.dependencies import get_inference_service

from api.services.inference import InferenceService

from api.utils.image import read_image

from src.pet_imagesegmentation_unet.inference.postprocess import (
    create_overlay,
    mask_to_image,
    remove_background
)


router = APIRouter(
    prefix=API_PREFIX,
    tags=["Predictions"]
)


@router.post(
    "/predict",
    response_class=Response,
    responses={
        200: {
            "content": {
                "image/png": {}
            },
            "description": "Generated segmentation image"
        },
        413: {
            "description": "Image too large"
        },
        415: {
            "description": "Unsupported image format"
        }
    }
)
def predict(

    file: UploadFile,

    threshold: float | None = Form(
        None,
        ge=0,
        le=1
    ),

    output_type: Literal[
        "remove_background",
        "mask",
        "overlay"
    ] = Form("remove_background"),

    service: InferenceService = Depends(
        get_inference_service
    )

):

    # Validate uploaded image

    image = read_image(file)


    # Perform inference

    prediction = service.predict(
        image=image,
        threshold=threshold
    )

    mask = prediction["mask"]


    # Generate requested output

    if output_type == "mask":

        result = mask_to_image(mask)

    elif output_type == "overlay":

        result = create_overlay(image, mask)

    else:

        result = remove_background(image, mask)


    # Convert image to PNG bytes

    buffer = BytesIO()

    result.save(
        buffer,
        format="PNG"
    )


    # Return HTTP response

    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers={
            "X-Inference-Ms": (
                f"{prediction['inference_time_ms']:.2f}"
            ),
            "X-Threshold": str(
                prediction["threshold"]
            ),
            "Cache-Control": "no-store"
        }
    )