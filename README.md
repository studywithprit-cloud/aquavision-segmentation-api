# AquaVision Segmentation API

Serve a U-Net image segmentation model over HTTP and retrieve the resulting mask separately.

**Python · FastAPI · U-Net**

## How it works

The API exposes a health endpoint, prediction endpoint and mask retrieval route. A compatible state dictionary is required for inference.

## Run locally

Set `AQUAVISION_MODEL_PATH` to a trusted checkpoint for the bundled architecture. Use `AQUAVISION_OUTPUT_DIR` to isolate generated masks.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn src.backend.main:app --reload
```

## What to check

Check `GET /health` before trying `POST /predict`. Request the resulting file using `GET /mask/{mask_file}`.

## Scope and limitations

The training script is incomplete and no trained checkpoint is included. The repository name refers to an earlier full-stack design. This copy contains the API.

## Check the API without weights

Run python -m pip install fastapi uvicorn httpx python-multipart numpy pillow opencv-python-headless in a virtual environment. Run python -m unittest -v and python -m uvicorn src.backend.main:app from the repository root.

GET /demo renders a synthetic circle mask in memory. It uses no model or uploaded image. GET /health reports checkpoint presence only. POST /predict returns 503 until dependencies and trained weights are configured. The upload limit is 10 MiB and 16 million pixels. Generated prediction files remain on disk. Keep this demo local and use synthetic images only.

## Require single-frame images for mask generation

One mask requires one still image. Animated uploads return HTTP 415 before inference.
