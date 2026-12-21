from fastapi import HTTPException, UploadFile

from PIL import Image, ImageOps

from api.config import (
    MAX_FILE_SIZE,
    MAX_IMAGE_PIXELS,
    SUPPORTED_FORMATS
)


def read_image(file: UploadFile) -> Image.Image:

    if (
        file.size is not None
        and file.size > MAX_FILE_SIZE
    ):

        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MiB."
        )

    try:

        with Image.open(
            file.file,
            formats=SUPPORTED_FORMATS
        ) as img:

            if img.width * img.height > MAX_IMAGE_PIXELS:

                raise HTTPException(
                    status_code=413,
                    detail="Maximum image size is 16 megapixels."
                )

            return ImageOps.exif_transpose(
                img
            ).convert("RGB")

    except Image.DecompressionBombError:

        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large."
        )

    except (OSError, ValueError, SyntaxError):

        raise HTTPException(
            status_code=415,
            detail="Expected a valid JPEG, PNG or WebP image."
        )