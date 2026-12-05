"""CPU inference with aspect-preserving resize and model-compatible padding."""

import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from models import Model

ROOT = Path(__file__).resolve().parent
CHECKPOINT = Path(os.getenv("MODEL_PATH", str(ROOT / "checkpoints/uw_epoch_26.pth")))
MAX_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "512"))
if MAX_SIDE not in (256, 512):
    raise ValueError("MAX_IMAGE_SIDE must be 256 or 512.")
Image.MAX_IMAGE_PIXELS = 20_000_000
torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "4"))))


@lru_cache(maxsize=1)
def get_model():
    """Load the packaged checkpoint once. No GPU or runtime download is needed."""
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    weights = checkpoint.get("state_dict", checkpoint)
    weights = {key.removeprefix("module."): value for key, value in weights.items()}
    model = Model().cpu().eval()
    model.load_state_dict(weights, strict=True)
    return model


def read_image(path):
    try:
        with Image.open(path) as image:
            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Please choose a JPG or PNG image.")
            if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError("Please choose an image smaller than 20 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Unable to read this image. Please choose another JPG or PNG.") from error


def enhance_image(path, max_side=MAX_SIDE):
    """Return processed input, enhanced PIL image, and measured request metadata."""
    if int(max_side) not in (256, 512):
        raise ValueError("Processing size must be 256 or 512 pixels.")
    started = time.perf_counter()
    original = read_image(path)
    processed = original.copy()
    processed.thumbnail((int(max_side), int(max_side)), Image.Resampling.LANCZOS)
    width, height = processed.size
    array = np.asarray(processed, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)

    # Two downsampling levels and the deepest SPP require at least 128 px,
    # with dimensions divisible by 4. Padding avoids stretching small images.
    padded_w = max(128, (width + 3) // 4 * 4)
    padded_h = max(128, (height + 3) // 4 * 4)
    tensor = F.pad(tensor, (0, padded_w - width, 0, padded_h - height), mode="replicate")
    with torch.inference_mode():
        result = get_model()(tensor)[0, :, :height, :width]
    if not torch.isfinite(result).all():
        raise RuntimeError("The model returned an invalid image. Please try another image.")
    result = result.clamp(0, 1).permute(1, 2, 0).numpy()
    enhanced = Image.fromarray(np.rint(result * 255).astype(np.uint8))
    return processed, enhanced, {
        "original_size": original.size,
        "processed_size": processed.size,
        "seconds": time.perf_counter() - started,
    }
