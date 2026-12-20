from torchvision.datasets import OxfordIIITPet
import numpy as np
from pathlib import Path
import os

class PetDataset(OxfordIIITPet):
    def __init__(self, root, split="trainval", transforms=None, target_transforms=None):
        super().__init__(root=root,split=split,target_types="segmentation",transforms=transforms,target_transforms=target_transforms,download=True)

if __name__ == "__main__":
    dataset = PetDataset(root="../data/raw", split="trainval")
    print(f"Number of samples in the dataset: {len(dataset)}")