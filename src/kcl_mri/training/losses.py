"""Differentiable losses. For reporting, use the shared masked subject metrics."""

from pathlib import Path
import os

import torch
from torch import nn
from torch.nn import functional as F


class StructuralLoss(nn.Module):
    def __init__(self):
        super().__init__()
        t = torch.arange(-5, 6, dtype=torch.float32)
        g = torch.softmax(-0.5 * (t / 1.5).square(), dim=0)
        self.register_buffer("kernel", torch.outer(g, g)[None, None])

    def forward(self, x, y, mask):
        # Valid Gaussian windows, in FP32. Exclude the ROI boundary from the loss.
        x, y = x.float(), y.float()
        inputs = torch.cat((x, y, x.square(), y.square(), x * y), dim=0)
        mx, my, ex2, ey2, exy = F.conv2d(inputs, self.kernel).chunk(5)
        vx, vy = (ex2 - mx.square()).clamp_min(0), (ey2 - my.square()).clamp_min(0)
        similarity = ((2 * mx * my + 0.01**2) * (2 * (exy - mx * my) + 0.03**2)
                      / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2)))
        valid = 1 - F.max_pool2d(1 - mask.float(), 11, 1)
        return ((1 - similarity) * valid).sum() / valid.sum().clamp_min(1)


class PerceptualLoss(nn.Module):
    """Frozen ImageNet VGG16 features through relu3_3. No random fallback."""

    def __init__(self):
        super().__init__()
        path = Path(os.getenv("KCL_VGG16", str(
            Path(torch.hub.get_dir()) / "checkpoints" / "vgg16-397923af.pth")))
        if path.is_file():
            state = torch.load(path, map_location="cpu", weights_only=True)
        else:
            from torchvision.models import VGG16_Weights
            state = VGG16_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
        blocks, incoming = [], 3
        for width in (64, 64, None, 128, 128, None, 256, 256, 256):
            if width is None:
                blocks.append(nn.MaxPool2d(2))
            else:
                blocks.extend([nn.Conv2d(incoming, width, 3, padding=1), nn.ReLU(inplace=True)])
                incoming = width
        self.features = nn.Sequential(*blocks)
        self.features.load_state_dict({k: state["features." + k] for k in self.features.state_dict()})
        self.features.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x, y):
        # Broadcasting the grayscale input to RGB avoids allocating a repeated copy.
        with torch.no_grad():
            ref = self.features((y - self.mean) / self.std)
        return F.l1_loss(self.features((x - self.mean) / self.std), ref)
