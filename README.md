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
