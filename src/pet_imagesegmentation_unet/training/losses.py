import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()

        self.smooth = smooth

    def forward(self, logits, targets):

        logits = torch.sigmoid(logits)
        logits_flat = logits.flatten(start_dim=1)
        targets_flat = targets.flatten(start_dim=1)
        intersection = (logits_flat * targets_flat).sum(dim=1)

        # Step 4: Calculate denominator
        denominator = logits_flat.sum(dim=1) + targets_flat.sum(dim=1)

        # Step 5: Calculate Dice coefficient
        dice = (2. * intersection + self.smooth) / (denominator + self.smooth)

        # Step 6: Return mean Dice loss
        return 1 - dice.mean()

class CombinedLoss(nn.Module):

    def __init__(self, alpha=0.5):
        super().__init__()

        # Initialize alpha
        self.alpha = alpha

        # Initialize BCEWithLogitsLoss
        self.bce_loss = nn.BCEWithLogitsLoss()

        # Initialize DiceLoss
        self.dice_loss = DiceLoss()

    def forward(self, logits, targets):

        # Calculate BCE loss
        bce_loss = self.bce_loss(logits, targets)

        # Calculate Dice loss
        dice_loss = self.dice_loss(logits, targets)

        # Calculate weighted combined loss
        combined_loss = self.alpha * bce_loss + (1 - self.alpha) * dice_loss

        # Return total loss
        return combined_loss


if __name__ == "__main__":

    logits = torch.randn(
        16, 1, 128, 128,
        requires_grad=True
    )

    targets = torch.randint(
        0, 2, (16, 1, 128, 128)
    ).float()

    criterion = CombinedLoss()

    loss = criterion(logits, targets)

    print("BCE Dice Loss:", loss.item())

    loss.backward()

    print("Gradient available:", logits.grad is not None)