import pytest

from io import BytesIO

from PIL import Image

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def sample_image():

    image = Image.new(
        "RGB",
        (256, 192),
        color="green"
    )

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ready"


def test_model_info(client):

    response = client.get(
        "/api/v1/model/info"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["image_size"] == 128

    assert data["threshold"] == 0.45


@pytest.mark.parametrize(
    "output_type, expected_mode",
    [
        ("mask", "L"),
        ("overlay", "RGB"),
        ("remove_background", "RGBA")
    ]
)
def test_prediction(
    client,
    sample_image,
    output_type,
    expected_mode
):

    response = client.post(

        "/api/v1/predict",

        files={
            "file": (
                "sample.png",
                sample_image,
                "image/png"
            )
        },

        data={
            "output_type": output_type
        }
    )

    assert response.status_code == 200

    assert response.headers["content-type"] == "image/png"

    image = Image.open(
        BytesIO(response.content)
    )

    assert image.mode == expected_mode

    assert image.size == (256, 192)

    assert "X-Inference-Ms" in response.headers


def test_invalid_image(client):

    response = client.post(

        "/api/v1/predict",

        files={
            "file": (
                "invalid.jpg",
                b"invalid image data",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 415


@pytest.mark.parametrize(
    "threshold",
    [-0.5, 1.5]
)
def test_invalid_threshold(
    client,
    sample_image,
    threshold
):

    response = client.post(

        "/api/v1/predict",

        files={
            "file": (
                "sample.png",
                sample_image,
                "image/png"
            )
        },

        data={
            "threshold": threshold
        }
    )

    assert response.status_code == 422


def test_missing_image(client):

    response = client.post(
        "/api/v1/predict"
    )

    assert response.status_code == 422


def test_invalid_output_type(
    client,
    sample_image
):

    response = client.post(

        "/api/v1/predict",

        files={
            "file": (
                "sample.png",
                sample_image,
                "image/png"
            )
        },

        data={
            "output_type": "invalid"
        }
    )

    assert response.status_code == 422