from sklearn.model_selection import train_test_split
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader as TorchDataLoader
from ..data_pipeline.dataset import PetDataset
from ..data_pipeline.transforms import Transformations
import yaml

class DataLoader:
    
    def __init__(self, annotations_dir, test_size=0.2, random_state=42):

        self.annotations_dir = Path(annotations_dir)
        self.test_size = test_size
        self.random_state = random_state

    def load_data(self):
        trainval_df, test_df = pd.read_csv(self.annotations_dir / "trainval.txt", sep=" ",header=None), pd.read_csv(self.annotations_dir / "test.txt", sep=" ",header=None)
        print(f"Trainval DataFrame shape: {trainval_df.shape}")
        print(f"Test DataFrame shape: {test_df.shape}")
        trainval_df.columns = ["image_id", "class_id", "species", "breed_id"]
        test_df.columns = ["image_id", "class_id", "species", "breed_id"]

        IMAGE_DIR = Path("data/raw/oxford-iiit-pet/images")
        MASK_DIR = Path("data/raw/oxford-iiit-pet/annotations/trimaps")

        for df in [trainval_df, test_df]:

            df["image_path"] = df["image_id"].apply(
                lambda x: IMAGE_DIR / f"{x}.jpg"
            )

            df["mask_path"] = df["image_id"].apply(
                lambda x: MASK_DIR / f"{x}.png"
            )

        trainval_df.drop(columns=["image_id", "class_id", "species", "breed_id"], inplace=True, axis=0)
        test_df.drop(columns=["image_id", "class_id", "species", "breed_id"], inplace=True, axis=0)


        # Split the dataset into training and testing sets
        train_df, val_df = train_test_split(
            trainval_df,
            test_size=self.test_size,
            random_state=self.random_state
        )

        return train_df.reset_index(drop=True), test_df.reset_index(drop=True), val_df.reset_index(drop=True)

    def data_loader(self, Dataset, batch_size=16, shuffle=True, num_workers=4):

        dataloader = TorchDataLoader(
            Dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )

        return dataloader

if __name__ == "__main__":
    
    data_loader = DataLoader("data/raw/oxford-iiit-pet/annotations")
    train_df, test_df, val_df = data_loader.load_data()
    transformations = Transformations("config/config.yaml")
    train_dataset = PetDataset(train_df, transformations.get_transformations(train=True))
    test_dataset = PetDataset(test_df, transformations.get_transformations(train=False))
    val_dataset = PetDataset(val_df, transformations.get_transformations(train=False))
    train_dataloader = data_loader.data_loader(train_dataset)
    test_dataloader = data_loader.data_loader(test_dataset)
    val_dataloader = data_loader.data_loader(val_dataset)
    print(f"Train DataLoader length: {len(train_dataloader)}")
    print(f"Test DataLoader length: {len(test_dataloader)}")
    print(f"Validation DataLoader length: {len(val_dataloader)}")
    print("---------------------------------")
    print(f"first batch of train DataLoader: {next(iter(train_dataloader))}")
    print("---------------------------------")
    print(f"first batch of test DataLoader: {next(iter(test_dataloader))}")
    print("---------------------------------")
    print(f"first batch of validation DataLoader: {next(iter(val_dataloader))}")

