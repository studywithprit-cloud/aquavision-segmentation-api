from __future__ import annotations

import os
import re
import tempfile
import uuid
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from starlette.concurrency import run_in_threadpool
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.backend.inference.predict import ModelNotConfiguredError, predict_from_file

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8_000
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(os.getenv("AQUAVISION_OUTPUT_DIR", str(PROJECT_ROOT / "tmp_outputs"))).resolve()
MASK_NAME = re.compile(r"^[0-9a-f]{32}_mask\.png$")

app = FastAPI(title="AquaVision AI API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    model_path = Path(os.getenv("AQUAVISION_MODEL_PATH", "models/unet.pth")).expanduser()
    return {
        "status": "ok",
        "model": "checkpoint present" if model_path.is_file() else "not configured",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if not content:
        raise HTTPException(status_code=400, detail="Choose an image to analyze.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        with Image.open(BytesIO(content)) as image:
            if getattr(image, "is_animated", False):
                raise HTTPException(status_code=415, detail="Choose a single still image, not an animation.")
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(status_code=415, detail="Use a JPEG, PNG, or WebP image.")
            if max(image.size) > MAX_IMAGE_DIMENSION or image.width * image.height > 16000000:
                raise HTTPException(status_code=413, detail="Image dimensions are too large.")
            size = (image.height, image.width)
            image.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from error

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".image", delete=False) as temp_file:
            temp_path = temp_file.name
            temp_file.write(content)
        result = await run_in_threadpool(predict_from_file, temp_path)
    except ImportError as error:
        raise HTTPException(status_code=503, detail="Install the inference dependencies.") from error
    except ModelNotConfiguredError as error:
        raise HTTPException(status_code=503, detail="No compatible model is configured.") from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="The image could not be analyzed.") from error
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)

    return save_mask(result, size)


@app.get("/demo")
def demo():
    """Generate a geometric test pattern without running a trained model."""
    y, x = np.ogrid[:128, :128]
    circle = (x - 64)**2 + (y - 64)**2 <= 36**2
    from fastapi.responses import Response
    ok, encoded = cv2.imencode(".png", circle.astype(np.uint8) * 255)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not create demo.")
    return Response(encoded.tobytes(), media_type="image/png", headers={"X-Mask-Source": "synthetic"})


def save_mask(result, size):
    mask = np.asarray(result.get("mask"))
    score = result.get("score")
    if mask.shape != size or not np.isin(mask, [0, 255]).all():
        raise HTTPException(status_code=500, detail="The model returned an invalid segmentation mask.")
    if not isinstance(score, (int, float)) or not np.isfinite(score) or not 0 <= score <= 1:
        raise HTTPException(status_code=500, detail="The model returned an invalid score.")

    mask_image = np.clip(mask, 0, 255).astype(np.uint8)
    mask_filename = f"{uuid.uuid4().hex}_mask.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mask_path = OUTPUT_DIR / mask_filename
    if not cv2.imwrite(str(mask_path), mask_image):
        raise HTTPException(status_code=500, detail="The segmentation mask could not be saved.")

    return {"status": "success", "score": float(score), "mask_url": f"/mask/{mask_filename}"}


@app.get("/mask/{mask_file}")
def get_mask(mask_file: str) -> FileResponse:
    if not MASK_NAME.fullmatch(mask_file):
        raise HTTPException(status_code=404, detail="Mask not found.")
    path = OUTPUT_DIR / mask_file
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Mask not found.")
    return FileResponse(path, media_type="image/png")
