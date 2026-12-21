from pydantic import BaseModel


class HealthResponse(BaseModel):

    status: str

    model: str


class ModelInfoResponse(BaseModel):

    model_name: str

    model_version: str

    image_size: int

    threshold: float

    input_name: str

    output_name: str

    input_channels: int

    output_channels: int

    input_layout: str

    input_dtype: str

    pixel_scale: float

    activation: str