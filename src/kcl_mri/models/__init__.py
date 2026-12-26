"""Single-channel 256² pix2pix networks. All public image tensors are in [0, 1]."""

import torch
from torch import nn


class UNet(nn.Module):
    """Eight down/up stages, with one 4×4 stride-2 convolution per stage."""

    def __init__(self):
        super().__init__()
        channels = [1, 64, 128, 256, 512, 512, 512, 512, 512]
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for i in range(8):
            layers = [] if i == 0 else [nn.LeakyReLU(0.2)]
            layers.append(nn.Conv2d(channels[i], channels[i+1], 4, 2, 1, bias=i in (0, 7)))
            if i not in (0, 7):
                layers.append(nn.BatchNorm2d(channels[i+1]))
            self.down.append(nn.Sequential(*layers))
        for i in reversed(range(8)):
            incoming = channels[i+1] * (1 if i == 7 else 2)
            layers = [nn.ReLU(), nn.ConvTranspose2d(incoming, channels[i], 4, 2, 1, bias=i == 0)]
            layers.append(nn.BatchNorm2d(channels[i]) if i else nn.Sigmoid())
            if 4 <= i <= 6:
                layers.append(nn.Dropout(0.5))
            self.up.append(nn.Sequential(*layers))

    def forward(self, x):
        features = []
        x = x * 2 - 1
        for down in self.down:
            x = down(x)
            features.append(x)
        x = self.up[0](features.pop())
        for i in range(1, 8):
            x = self.up[i](torch.cat((x, features.pop()), dim=1))
        return x


class PatchGAN(nn.Module):
    """Conditional discriminator with 70×70 receptive fields and a 30×30 logit map."""

    def __init__(self):
        super().__init__()
        channels = [2, 64, 128, 256, 512, 1]
        layers = []
        for i in range(5):
            layers.append(nn.Conv2d(channels[i], channels[i+1], 4, 2 if i < 3 else 1,
                                    1, bias=i in (0, 4)))
            if 0 < i < 4:
                layers.append(nn.BatchNorm2d(channels[i+1]))
            if i < 4:
                layers.append(nn.LeakyReLU(0.2))
        self.net = nn.Sequential(*layers)

    def forward(self, low, high):
        return self.net(torch.cat((low, high), dim=1) * 2 - 1)
