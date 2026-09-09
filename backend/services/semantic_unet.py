"""Independent standard U-Net adapter for the reviewed OpenEarthMap weights.

The weights, output map and preprocessing identity are pinned in
checkpoints/semantic/semantic_config.json. No upstream Python is imported.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

OUTPUT_LABELS = {
    "0": "background", "1": "bareland", "2": "rangeland",
    "3": "developed_space", "4": "road", "5": "tree", "6": "water",
    "7": "agriculture_land", "8": "building",
}
CLASS_MAP = {
    "0": "unknown", "1": "ground", "2": "vegetation", "3": "ground",
    "4": "road", "5": "tree", "6": "water", "7": "vegetation", "8": "building",
}
LEGACY_CLASS_MAP = {**CLASS_MAP, "5": "vegetation"}
MODEL_REVISION = "8a27bd0d493177a96df1254570150cef9dfeaa9d"
SOURCE_SHA256 = "bdee2361b15a46d6098cd63f830f1cab793fabf3d3c6f213ec5a019afe217187"
INPUT_SIZE = 1024


class DoubleConvolution(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
        )

    def forward(self, image):
        return self.conv_block(image)


class OpenEarthMapUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        channels = [3, 32, 64, 128, 256]
        for index in range(1, 5):
            setattr(self, f"encoder{index}", DoubleConvolution(channels[index - 1], channels[index]))
        self.bottleneck = DoubleConvolution(256, 512)
        channels = [512, 256, 128, 64, 32]
        for index in range(1, 5):
            setattr(self, f"up{index}", nn.ConvTranspose2d(channels[index - 1], channels[index], 2, stride=2))
            setattr(self, f"decoder{index}", DoubleConvolution(channels[index] * 2, channels[index]))
        self.final_conv = nn.Conv2d(32, 9, 1)

    def forward(self, image):
        skips = []
        for index in range(1, 5):
            image = getattr(self, f"encoder{index}")(image)
            skips.append(image)
            image = self.pool(image)
        image = self.bottleneck(image)
        for index, skip in enumerate(reversed(skips), start=1):
            image = getattr(self, f"up{index}")(image)
            image = getattr(self, f"decoder{index}")(torch.cat((image, skip), dim=1))
        return self.final_conv(image)


def prepare_image(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    import cv2

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Semantic input must be a uint8 RGB image")
    height, width = rgb.shape[:2]
    ratio = INPUT_SIZE / max(height, width)
    resized_width = max(1, int(width * ratio))
    resized_height = max(1, int(height * ratio))
    resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LANCZOS4)
    left = (INPUT_SIZE - resized_width) // 2
    top = (INPUT_SIZE - resized_height) // 2
    padded = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.uint8)
    padded[top:top + resized_height, left:left + resized_width] = resized
    return padded, {
        "width": width, "height": height, "resized_width": resized_width,
        "resized_height": resized_height, "left": left, "top": top,
    }


def predict(model: OpenEarthMapUNet, rgb: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, dict]:
    import cv2

    padded, transform = prepare_image(rgb)
    pixels = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    with torch.inference_mode():
        logits = model(pixels)
        if tuple(logits.shape) != (1, 9, INPUT_SIZE, INPUT_SIZE) or not torch.isfinite(logits).all():
            raise ValueError("Semantic model returned an incompatible class raster")
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, labels = probabilities.max(dim=0)
        labels = labels.to(torch.uint8).cpu().numpy()
        confidence = confidence.cpu().numpy()
    top, left = transform["top"], transform["left"]
    height, width = transform["resized_height"], transform["resized_width"]
    labels = labels[top:top + height, left:left + width]
    confidence = confidence[top:top + height, left:left + width]
    output_size = (transform["width"], transform["height"])
    # Nearest-neighbor remapping keeps class confidence attached to its label;
    # interpolation must not create high-confidence labels at class boundaries.
    labels = cv2.resize(labels, output_size, interpolation=cv2.INTER_NEAREST_EXACT)
    confidence = cv2.resize(confidence, output_size, interpolation=cv2.INTER_NEAREST_EXACT)
    return labels, np.asarray(confidence, dtype=np.float32), transform
