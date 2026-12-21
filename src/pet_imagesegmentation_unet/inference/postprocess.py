import numpy as np

from PIL import Image

def create_overlay(
    image,
    mask,
    color=(255, 0, 0),
    alpha=0.4
):

    image_array = np.array(
        image.convert("RGB")
    ).astype(np.float32)

    overlay = image_array.copy()

    color = np.array(
        color,
        dtype=np.float32
    )

    foreground = mask == 1

    overlay[foreground] = (
        (1 - alpha) * image_array[foreground]
        + alpha * color
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(overlay)

def remove_background(image, mask):

    image = image.convert("RGBA")

    alpha_channel = (
        mask * 255
    ).astype(np.uint8)

    alpha_channel = Image.fromarray(
        alpha_channel
    )

    image.putalpha(alpha_channel)

    return image

def mask_to_image(mask):

    mask = (mask * 255).astype(np.uint8)

    return Image.fromarray(mask)