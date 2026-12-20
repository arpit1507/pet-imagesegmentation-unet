import torch
import torch.nn as nn

from ..models.blocks import ConvBlock, EncoderBlock, DecoderBlock


class UNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        # Encoder
        self.encoder1 = EncoderBlock(in_channels, 16)
        self.encoder2 = EncoderBlock(16, 32)
        self.encoder3 = EncoderBlock(32, 64)
        self.encoder4 = EncoderBlock(64,128)

        # Bottleneck
        self.bottleneck = conv_block = ConvBlock(128, 256)

        # Decoder
        self.decoder4 = DecoderBlock(256, 128)
        self.decoder3 = DecoderBlock(128, 64)
        self.decoder2 = DecoderBlock(64, 32)
        self.decoder1 = DecoderBlock(32, 16)

        # Output layer
        self.output = nn.Conv2d(
            16, out_channels, kernel_size=1
        )

    def forward(self, x):

        # Encoder
        s1, p1 = self.encoder1(x)
        s2, p2 = self.encoder2(p1)
        s3, p3 = self.encoder3(p2)
        s4, p4 = self.encoder4(p3)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder
        d4 = self.decoder4(b, s4)
        d3 = self.decoder3(d4, s3)
        d2 = self.decoder2(d3, s2)
        d1 = self.decoder1(d2, s1)

        # Output
        return self.output(d1)
    
if __name__ == "__main__":
    model = UNet()

    x = torch.randn(4, 3, 128, 128)

    output = model(x)

    print("Input:", x.shape)
    print("Output:", output.shape)

    assert output.shape == (4, 1, 128, 128)
    