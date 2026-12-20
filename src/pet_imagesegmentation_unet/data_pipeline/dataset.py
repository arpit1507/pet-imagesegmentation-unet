from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from ..data_pipeline.transforms import Transformations
from pathlib import Path
from PIL import Image
import numpy as np


class PetDataset(Dataset):

    def __init__(self, dataframe, transforms=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transforms = transforms

    def __len__(self):

        return len(self.dataframe)

    @staticmethod
    def convert_binary_mask(mask):

        return (mask == 1).astype(np.uint8)

    def __getitem__(self, idx):

        # Retrieve sample
        row = self.dataframe.iloc[idx]

        # Load RGB image
        with Image.open(row["image_path"]) as img:
            image = v2.ToImage()(img.convert("RGB"))

        # Load segmentation mask
        with Image.open(row["mask_path"]) as msk:
            mask = np.array(msk)

        # Convert trimap into binary mask
        mask = self.convert_binary_mask(mask)

        # Identify tensor as segmentation mask
        mask = tv_tensors.Mask(mask)

        # Apply synchronized transformations
        if self.transforms is not None:

            image, mask = self.transforms(image, mask)

        # Prepare mask for BCEWithLogitsLoss
        mask = mask.unsqueeze(0).float()

        return image, mask

if __name__ == "__main__":
    
    import pandas as pd
    transformations = Transformations("config/config.yaml")

    DATA_DIR = Path("data/raw/oxford-iiit-pet")

    IMAGE_DIR = DATA_DIR / "images"
    MASK_DIR = DATA_DIR / "annotations" / "trimaps"

    columns = ["image_id", "class_id", "species", "breed_id"]

    dataframe = pd.read_csv(
        DATA_DIR / "annotations" / "trainval.txt",
        sep=r"\s+",
        names=columns
    )

    dataframe["image_path"] = dataframe["image_id"].apply(
        lambda x: IMAGE_DIR / f"{x}.jpg"
    )

    dataframe["mask_path"] = dataframe["image_id"].apply(
        lambda x: MASK_DIR / f"{x}.png"
    )
    dataset = PetDataset(
        dataframe,
        transforms=transformations.get_transformations(train=True)
    )

    image, mask = dataset[0]

    print(image.shape)
    print(mask.shape)