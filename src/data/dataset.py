from torchvision.datasets import OxfordIIITPet
import numpy as np
from pathlib import Path
import os

class PetDataset():
    def __init__(self, root, split="trainval"):
        self.root = root
        self.split = split

    def dataset(self):
        if "oxford-iiit-pet" not in os.listdir(self.root):
            print("Downloading Oxford-IIIT Pet dataset...")
            dataset = OxfordIIITPet(
                root=Path(self.root),
                split="trainval",
                target_types="segmentation",
                download=True
            )
        else:
            print("Oxford-IIIT Pet dataset already downloaded.")
            dataset = OxfordIIITPet(
                root=Path(self.root),
                split="trainval",
                target_types="segmentation",
                download=False
            )
        return dataset

if __name__ == "__main__":
    dataset = PetDataset(root="data/raw", split="trainval")
    dataset=dataset.dataset()
    print(f"Dataset length: {len(dataset)}")