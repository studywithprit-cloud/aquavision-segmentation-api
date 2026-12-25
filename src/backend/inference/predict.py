from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


class ModelNotConfiguredError(RuntimeError):
    """Raised when no trained AquaVision weights are available."""


@lru_cache(maxsize=1)
def _load_model() -> tuple[UNet, torch.device]:
    weights_path = Path(os.getenv("AQUAVISION_MODEL_PATH", "models/unet.pth")).expanduser()
    if not weights_path.is_file():
        raise ModelNotConfiguredError(
            "No trained segmentation weights found. Set AQUAVISION_MODEL_PATH to a validated checkpoint."
        )

    import torch
    from src.backend.models.unet import UNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model = UNet(n_channels=3, n_classes=1)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, device


def predict_from_file(file_path: str) -> dict[str, object]:
    """Create a segmentation mask using configured, trained UNet weights."""
    model, device = _load_model()
    import torch
    with Image.open(file_path) as source:
        image = source.convert("RGB")
        original_size = image.size
        resized = image.resize((256, 256), Image.Resampling.BILINEAR)

    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    binary_mask = (probabilities >= 0.5).astype(np.uint8) * 255
    mask = Image.fromarray(binary_mask, mode="L").resize(original_size, Image.Resampling.NEAREST)
    return {
        "mask": np.asarray(mask, dtype=np.uint8),
        "score": float(probabilities.mean()),
    }
