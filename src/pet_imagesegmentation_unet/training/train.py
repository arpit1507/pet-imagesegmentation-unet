import torch
import yaml
import random
import numpy as np
from pathlib import Path
from ..models.unet import UNet
from ..data_pipeline.dataloader import DataLoader
from ..data_pipeline.transforms import Transformations
from ..data_pipeline.dataset import PetDataset
from .losses import CombinedLoss
from .metrics import SegmentationMetrics
import matplotlib.pyplot as plt
import json
import math
from tqdm.auto import tqdm


class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        loss_fn,
        metrics,
        scheduler,
        device
    ):

        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metrics = metrics
        self.scheduler = scheduler
        self.device = device
    
    @staticmethod
    def initialize_metrics():

        return {
            "loss": 0.0,
            "dice": 0.0,
            "iou": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0
        }

    def train_one_epoch(self, train_loader):

        self.model.train()

        epoch_metrics = self.initialize_metrics()

        total_samples = 0

        progress_bar = tqdm(
            train_loader,
            desc="Training",
            leave=False
        )

        for images, masks in progress_bar:

            # Move data to device
            images = images.to(self.device)
            masks = masks.to(self.device)

            batch_size = images.size(0)

            # Clear previous gradients
            self.optimizer.zero_grad(set_to_none=True)

            # Forward propagation
            logits = self.model(images)

            # Calculate loss
            loss = self.loss_fn(logits, masks)

            # Backpropagation
            loss.backward()

            # Update model weights
            self.optimizer.step()

            # Calculate evaluation metrics
            batch_metrics = self.metrics.calculate_metrics(
                logits, masks
            )

            # Accumulate loss
            epoch_metrics["loss"] += loss.item() * batch_size

            # Accumulate individual image metrics
            for name, value in batch_metrics.items():

                epoch_metrics[name] += value.sum().item()

            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Training DataLoader is empty.")

        # Calculate epoch averages
        for name in epoch_metrics:

            epoch_metrics[name] /= total_samples

        return epoch_metrics  

    @torch.no_grad()
    def validate_one_epoch(self, val_loader):

        self.model.eval()

        epoch_metrics = self.initialize_metrics()

        total_samples = 0

        progress_bar = tqdm(
            val_loader,
            desc="Validation",
            leave=False
        )

        for images, masks in progress_bar:

            images = images.to(self.device)
            masks = masks.to(self.device)

            batch_size = images.size(0)

            # Forward propagation
            logits = self.model(images)

            # Calculate validation loss
            loss = self.loss_fn(logits, masks)

            # Calculate evaluation metrics
            batch_metrics = self.metrics.calculate_metrics(
                logits, masks
            )

            # Accumulate loss
            epoch_metrics["loss"] += loss.item() * batch_size

            # Accumulate metrics
            for name, value in batch_metrics.items():

                epoch_metrics[name] += value.sum().item()

            total_samples += batch_size
            progress_bar.set_postfix(
                loss=f"{epoch_metrics['loss'] / total_samples:.4f}",
                dice=f"{epoch_metrics['dice'] / total_samples:.4f}",
                iou=f"{epoch_metrics['iou'] / total_samples:.4f}"
            )

        if total_samples == 0:
            raise ValueError("Validation DataLoader is empty.")

        # Calculate epoch averages
        for name in epoch_metrics:

            epoch_metrics[name] /= total_samples

        return epoch_metrics  

    def fit(self, train_loader, val_loader, config):

        epochs = config["training"]["epochs"]

        patience = config["early_stopping"]["patience"]
        min_delta = config["early_stopping"]["min_delta"]

        checkpoint_path = Path(
            config["checkpoint"]["save_path"]
        )

        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        best_dice = -math.inf
        reference_dice = -math.inf

        patience_counter = 0

        history = []

        for epoch in range(1, epochs + 1):

            # Current learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Training
            train_metrics = self.train_one_epoch(train_loader)

            # Validation
            val_metrics = self.validate_one_epoch(val_loader)

            # Check numerical stability
            if not all(map(math.isfinite, [
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["dice"]
            ])):
                raise ValueError(f"Non-finite result at epoch {epoch}")

            # Update learning rate
            self.scheduler.step(val_metrics["loss"])

            # Store training history
            history.append({
                "epoch": epoch,
                "lr": current_lr,
                "train": train_metrics,
                "val": val_metrics
            })

            # Save history after every epoch
            history_path = checkpoint_path.with_suffix(".json")

            history_path.write_text(
                json.dumps(history, indent=2)
            )

            # Print epoch results
            print(f"\nEpoch [{epoch}/{epochs}]")
            print("-" * 60)

            print(
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Dice: {train_metrics['dice']:.4f} | "
                f"IoU: {train_metrics['iou']:.4f}"
            )

            print(
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Dice: {val_metrics['dice']:.4f} | "
                f"IoU: {val_metrics['iou']:.4f}"
            )

            print(f"Learning Rate: {current_lr:.6f}")

            # Save best model
            if val_metrics["dice"] > best_dice:

                best_dice = val_metrics["dice"]

                torch.save({
                    "epoch": epoch,
                    "dice": best_dice,
                    "model": self.model.state_dict()
                }, checkpoint_path)

                print("Best model saved.")

            # Early stopping
            if val_metrics["dice"] > reference_dice + min_delta:

                reference_dice = val_metrics["dice"]

                patience_counter = 0

            else:

                patience_counter += 1

                print(
                    f"Early stopping counter: "
                    f"{patience_counter}/{patience}"
                )

                if patience_counter >= patience:

                    print("Early stopping triggered.")
                    break

        # Restore best model
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model"]
        )

        self.model.eval()

        print("\nTraining completed.")

        print(f"Best epoch: {checkpoint['epoch']}")

        print(f"Best validation Dice: {checkpoint['dice']:.4f}")

        return history

if __name__ == "__main__":

    # Load configuration
    config_path = Path("config/config.yaml")

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Reproducibility
    seed = config["training"]["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")

    elif torch.backends.mps.is_available():
        device = torch.device("mps")

    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # Initialize model
    model = UNet(
        in_channels=config["model"]["in_channels"],
        out_channels=config["model"]["out_channels"]
    ).to(device)

    # Initialize loss function
    criterion = CombinedLoss(
        alpha=config["training"]["alpha"]
    )

    # Initialize evaluation metrics
    metrics = SegmentationMetrics(
        threshold=config["inference"]["threshold"]
    )

    # Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )

    # Initialize scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=config["scheduler"]["mode"],
        factor=config["scheduler"]["factor"],
        patience=config["scheduler"]["patience"],
        min_lr=config["scheduler"]["min_lr"]
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=criterion,
        metrics=metrics,
        scheduler=scheduler,
        device=device
    )

    # Load dataset
    data_loader = DataLoader(
        annotations_dir="data/raw/oxford-iiit-pet/annotations",
        random_state=seed
    )

    train_df, test_df, val_df = data_loader.load_data()

    # Initialize transformations
    transformations = Transformations(config_path)

    train_transform = transformations.get_transformations(
        train=True
    )

    eval_transform = transformations.get_transformations(
        train=False
    )

    # Initialize datasets
    train_dataset = PetDataset(
        train_df,
        transforms=train_transform
    )

    val_dataset = PetDataset(
        val_df,
        transforms=eval_transform
    )

    # Initialize DataLoaders
    train_dataloader = data_loader.data_loader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"]
    )

    val_dataloader = data_loader.data_loader(
        val_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"]
    )

    # Dataset information
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    print(f"Training batches: {len(train_dataloader)}")
    print(f"Validation batches: {len(val_dataloader)}")

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    # Start full training
    history = trainer.fit(
        train_loader=train_dataloader,
        val_loader=val_dataloader,
        config=config
    )