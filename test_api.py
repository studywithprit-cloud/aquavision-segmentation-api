from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
from src.backend import main


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        buf = BytesIO()
        Image.new("RGB", (12, 12)).save(buf, format="PNG")
        self.png = buf.getvalue()

    def send(self, data):
        return self.client.post("/predict", files={"file": ("demo.png", data, "image/png")})

    def test_demo(self):
        res = self.client.get("/demo")
        self.assertEqual(res.headers["X-Mask-Source"], "synthetic")
        with Image.open(BytesIO(res.content)) as image:
            self.assertEqual(image.size, (128,128))
            self.assertEqual(image.getextrema(), (0,255))

    def test_errors(self):
        self.assertEqual(self.send(b"invalid").status_code, 400)
        with patch.dict("os.environ", {"AQUAVISION_MODEL_PATH":"absent-file.pth"}):
            self.assertEqual(self.send(self.png).status_code, 503)
        self.assertEqual(self.client.get("/mask/other.png").status_code, 404)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(main, "OUTPUT_DIR", Path(folder)), patch.object(main, "predict_from_file") as model:
            model.return_value = {"mask":np.zeros((12,12)), "score":0.0}
            result = self.send(self.png)
            self.assertEqual(result.status_code, 200)
            self.assertFalse(Path(model.call_args.args[0]).exists())
            self.assertEqual(self.client.get(result.json()["mask_url"]).headers["content-type"], "image/png")

    def test_reject_multiple_frames(self):
        buf = BytesIO()
        Image.new("RGB", (12, 12), "red").save(
            buf, format="PNG", save_all=True,
            append_images=[Image.new("RGB", (12, 12), "blue")])
        self.assertEqual(self.send(buf.getvalue()).status_code, 415)

    def test_reject_wrong_dimensions_and_nonbinary_output(self):
        with patch.object(main, "predict_from_file") as model:
            for mask in [np.zeros((1,1)), np.full((12,12), 128)]:
                model.return_value = {"mask":mask, "score":0.5}
                self.assertEqual(self.send(self.png).status_code, 500)
