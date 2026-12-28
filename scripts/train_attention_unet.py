"""Run an opt-in attention U-Net experiment without changing baseline training.

From repository root:
    python -m scripts.train_attention_unet
    python -m scripts.train_attention_unet --config config/attention_unet_experiment.yaml

Never choose a threshold using test samples; use validation-only tuning.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from pet_imagesegmentation_unet.data_pipeline.dataloader import DataLoader
from pet_imagesegmentation_unet.data_pipeline.dataset import PetDataset
from pet_imagesegmentation_unet.data_pipeline.transforms import Transformations
from pet_imagesegmentation_unet.models.attention_unet import AttentionUNet
from pet_imagesegmentation_unet.training.losses import CombinedLoss
from pet_imagesegmentation_unet.training.metrics import SegmentationMetrics
from pet_imagesegmentation_unet.training.train import Trainer


def run(config_path: Path) -> None:
    with config_path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    seed = cfg["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Experiment device: {device}")

    model = AttentionUNet(
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        base_channels=cfg["model"]["base_channels"],
        dropout=cfg["model"]["dropout"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=cfg["scheduler"]["mode"],
        factor=cfg["scheduler"]["factor"],
        patience=cfg["scheduler"]["patience"],
        min_lr=cfg["scheduler"]["min_lr"],
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=CombinedLoss(alpha=cfg["training"]["alpha"]),
        metrics=SegmentationMetrics(threshold=cfg["inference"]["threshold"]),
        scheduler=scheduler,
        device=device,
    )
    loader_factory = DataLoader(
        annotations_dir="data/raw/oxford-iiit-pet/annotations",
        random_state=seed,
    )
    train_df, _, val_df = loader_factory.load_data()
    transforms = Transformations(config_path)
    train_ds = PetDataset(train_df, transforms=transforms.get_transformations(train=True))
    val_ds = PetDataset(val_df, transforms=transforms.get_transformations(train=False))
    train_loader = loader_factory.data_loader(
        train_ds, batch_size=cfg["data"]["batch_size"],
        shuffle=True, num_workers=cfg["data"]["num_workers"]
    )
    val_loader = loader_factory.data_loader(
        val_ds, batch_size=cfg["data"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"]
    )
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {count:,}; train: {len(train_ds)}; val: {len(val_ds)}")
    trainer.fit(train_loader, val_loader, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train optional attention U-Net")
    parser.add_argument("--config", type=Path,
                        default=Path("config/attention_unet_experiment.yaml"))
    args = parser.parse_args()
    run(args.config)
