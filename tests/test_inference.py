"""Checkpoint and preprocessing regression checks, using only unittest."""

import tempfile
import base64
import io
import re
import unittest
from pathlib import Path

from PIL import Image

from app import build_demo, reset_result, run_enhancement
from inference import enhance_image, get_model, read_image


class InferenceTests(unittest.TestCase):
    def test_checkpoint_is_cached_and_on_cpu(self):
        model = get_model()
        self.assertIs(model, get_model())
        self.assertFalse(model.training)
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_odd_small_and_thin_images_keep_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            for size in [(257, 173), (31, 47), (1, 129)]:
                with self.subTest(size=size):
                    path = Path(folder) / "input.png"
                    Image.new("RGB", size, (35, 99, 120)).save(path)
                    before, after, info = enhance_image(path, 256)
                    expected = Image.new("RGB", size)
                    expected.thumbnail((256, 256))
                    self.assertEqual(before.size, expected.size)
                    self.assertEqual(after.size, expected.size)
                    self.assertEqual(info["original_size"], size)
                    self.assertEqual(after.mode, "RGB")

    def test_exif_rotation_and_grayscale(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rotated.jpg"
            image = Image.new("L", (90, 140), 100)
            exif = image.getexif()
            exif[274] = 6
            image.save(path, exif=exif)
            self.assertEqual(read_image(path).size, (140, 90))
            self.assertEqual(read_image(path).mode, "RGB")

    def test_invalid_image_and_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.png"
            path.write_text("not an image")
            with self.assertRaises(ValueError):
                enhance_image(path, 256)
            with self.assertRaises(ValueError):
                enhance_image(path, 1024)
            self.assertIn("error", reset_result(str(path))[3])

    def test_ui_stream_and_download(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            Image.new("RGB", (191, 129), (40, 100, 110)).save(path)
            updates = list(run_enhancement(str(path), 256))
            self.assertEqual(len(updates), 2)
            self.assertIn("processing", updates[0][3])
            self.assertIn("success", updates[-1][3])
            before_preview = updates[-1][4]
            after_preview = updates[-1][0]
            self.assertEqual(before_preview.size, after_preview.size)
            expected = Image.open(path).convert("RGB")
            self.assertEqual(before_preview.tobytes(), expected.tobytes())
            layers = re.findall(r'src="data:image/png;base64,([^"]+)"', updates[-1][1])
            self.assertEqual(len(layers), 2)
            for encoded, preview in zip(layers, (before_preview, after_preview)):
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as layer:
                    self.assertEqual(layer.size, preview.size)
                    self.assertEqual(layer.tobytes(), preview.tobytes())
            output_path = Path(updates[-1][2]["value"])
            try:
                with Image.open(output_path) as result:
                    self.assertEqual(result.size, (191, 129))
                    self.assertEqual(result.format, "PNG")
            finally:
                output_path.unlink(missing_ok=True)

    def test_gradio_app_builds(self):
        demo = build_demo()
        self.assertEqual(demo.title, "HybSens | Underwater Image Enhancement")


if __name__ == "__main__":
    unittest.main()
