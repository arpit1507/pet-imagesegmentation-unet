import json

import numpy as np
import onnxruntime as ort

from pathlib import Path
from time import perf_counter
from PIL import Image


class InferenceService:

    def __init__(
        self,
        model_path: Path,
        config_path: Path
    ):

        self.model_path = model_path

        self.config_path = config_path

        self.config = self._load_config()

        self.session = self._load_model()

        self.image_size = self.config["image_size"]

        self.threshold = self.config["threshold"]


    def _load_config(self):

        with open(self.config_path, "r") as file:

            return json.load(file)


    def _load_model(self):

        return ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"]
        )


    def preprocess(self, image: Image.Image):

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR
        )

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = image_array / np.float32(
            self.config["pixel_scale"]
        )

        image_array = image_array.transpose(
            2, 0, 1
        )

        image_array = image_array[None]

        return np.ascontiguousarray(image_array)


    def predict_proba(self, input_tensor):

        start = perf_counter()

        logits = self.session.run(
            [self.config["output_name"]],
            {
                self.config["input_name"]: input_tensor
            }
        )[0]

        inference_time = (
            perf_counter() - start
        ) * 1000

        probabilities = 1 / (
            1 + np.exp(
                -np.clip(logits[0, 0], -80, 80)
            )
        )

        return probabilities, inference_time


    def predict(
        self,
        image: Image.Image,
        threshold: float | None = None
    ):

        if threshold is None:
            threshold = self.threshold

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        image = image.convert("RGB")

        original_size = image.size

        input_tensor = self.preprocess(image)

        probabilities, inference_time = (
            self.predict_proba(input_tensor)
        )

        binary_mask = (
            probabilities >= threshold
        ).astype(np.uint8)

        mask = Image.fromarray(binary_mask)

        mask = mask.resize(
            original_size,
            Image.Resampling.NEAREST
        )

        return {
            "mask": np.asarray(mask),
            "threshold": threshold,
            "inference_time_ms": inference_time
        }