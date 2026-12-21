import json
import torch
import numpy as np
import yaml

from pathlib import Path
from PIL import Image, ImageOps
from torchvision.transforms import v2

from ..models.unet import UNet


class PetSegmenter:

    def __init__(
        self,
        checkpoint_path,
        config_path,
        threshold_path,
        device=None
    ):

        self.checkpoint_path = Path(checkpoint_path)

        self.config_path = Path(config_path)

        self.threshold_path = Path(threshold_path)

        self.device = (
            torch.device(device)
            if device is not None
            else self._get_device()
        )

        self.config = self._load_config()

        self.image_size = self.config["data"]["image_size"]

        self.threshold = self._load_threshold()

        self.model = self._load_model()

        self.transform = self._get_transform()

    
    @staticmethod
    def _get_device():

        if torch.cuda.is_available():
            return torch.device("cuda")

        elif torch.backends.mps.is_available():
            return torch.device("mps")

        else:
            return torch.device("cpu")

    def _load_config(self):
        with open(self.config_path, "r") as file:

            config = yaml.safe_load(file)

        return config

    
    def _load_threshold(self):

        with open(self.threshold_path, "r") as file:

            threshold_config = json.load(file)

        threshold = float(
            threshold_config["optimal_threshold"]
        )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        if threshold_config["experiment"] != self.checkpoint_path.parent.name:

            raise ValueError(
                "Threshold and checkpoint belong to different experiments."
            )

        return threshold
    
    def _load_model(self):

        model = UNet()

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model"]
        )

        model = model.to(self.device)

        model.eval()

        return model
    

    def _get_transform(self):

        return v2.Compose([

            v2.ToImage(),

            v2.Resize(
                size=(self.image_size, self.image_size),
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True
            ),

            v2.ToDtype(
                torch.float32,
                scale=True
            )

        ])

    def preprocess(self, image):

        if isinstance(image, (str, Path)):

            with Image.open(image) as img:

                image = ImageOps.exif_transpose(img).convert("RGB")

        elif isinstance(image, Image.Image):

            image = ImageOps.exif_transpose(image).convert("RGB")

        else:

            raise TypeError(
                "Input must be an image path or PIL Image."
            )

        original_size = image.size

        tensor = self.transform(image)

        tensor = tensor.unsqueeze(0)

        tensor = tensor.to(self.device)

        return image, tensor, original_size

    
    @torch.inference_mode()
    def predict_proba(self, tensor):

        logits = self.model(tensor)

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities[0, 0]

        return probabilities.cpu().numpy()
    

    def predict(self, image, threshold=None):

        original_image, tensor, original_size = (
            self.preprocess(image)
        )

        probabilities = self.predict_proba(tensor)

        if threshold is None:
            threshold = self.threshold

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        binary_mask = (
            probabilities >= threshold
        ).astype(np.uint8)

        mask = Image.fromarray(binary_mask)

        mask = mask.resize(
            original_size,
            resample=Image.Resampling.NEAREST
        )

        mask = np.array(mask)

        return {
            "image": original_image,
            "probabilities": probabilities,
            "mask": mask,
            "threshold": threshold,
            "original_size": original_size
        }