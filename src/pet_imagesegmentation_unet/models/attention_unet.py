"""Optional residual attention U-Net for binary pet segmentation.

The default UNet class is intentionally unchanged so old checkpoints and
the deployed ONNX inference path remain compatible.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.activation(self.layers(x) + self.shortcut(x)))


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int):
        super().__init__()
        intermediate = max(1, skip_channels // 2)
        self.gate_projection = nn.Conv2d(gate_channels, intermediate, 1, bias=False)
        self.skip_projection = nn.Conv2d(skip_channels, intermediate, 1, bias=False)
        self.attention = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(intermediate, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(
                gate, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        weights = self.attention(
            self.gate_projection(gate) + self.skip_projection(skip)
        )
        return skip * weights


class AttentionDecoder(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, skip_channels, 2, stride=2)
        self.gate = AttentionGate(skip_channels, skip_channels)
        self.conv = ResidualConvBlock(2 * skip_channels, skip_channels, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((x, self.gate(x, skip)), dim=1))


class AttentionUNet(nn.Module):
    """Residual U-Net with attention-gated skip connections; outputs logits."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1,
                 base_channels: int = 16, dropout: float = 0.1):
        super().__init__()
        if base_channels < 2:
            raise ValueError("base_channels must be >= 2")
        c = base_channels
        self.enc1 = ResidualConvBlock(in_channels, c)
        self.enc2 = ResidualConvBlock(c, 2 * c)
        self.enc3 = ResidualConvBlock(2 * c, 4 * c)
        self.enc4 = ResidualConvBlock(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.bridge = ResidualConvBlock(8 * c, 16 * c, dropout)
        self.dec4 = AttentionDecoder(16 * c, 8 * c, dropout)
        self.dec3 = AttentionDecoder(8 * c, 4 * c)
        self.dec2 = AttentionDecoder(4 * c, 2 * c)
        self.dec1 = AttentionDecoder(2 * c, c)
        self.output = nn.Conv2d(c, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_size = x.shape[-2:]
        # For odd image sizes, pad symmetrically to ensure four pooling levels work.
        pad_h = (-original_size[0]) % 16
        pad_w = (-original_size[1]) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        b = self.bridge(self.pool(s4))
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.output(d1)[..., :original_size[0], :original_size[1]]
