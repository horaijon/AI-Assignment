import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).with_name("app.py")


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(APP, default_timeout=15).run()
        self.addCleanup(lambda: self.assertFalse(self.app.exception))

    def test_controls_and_preview(self):
        self.assertEqual(len(self.app.image), 1)
        self.assertEqual(len(self.app.selectbox[1].options), 4)
        self.assertEqual([slider.value for slider in self.app.slider], [8])

        self.app.selectbox[2].select("PGD").run()
        self.assertEqual([slider.value for slider in self.app.slider], [8, 2])
        self.assertEqual(self.app.number_input[0].value, 10)

        self.app.selectbox[2].select("FGSM").run()
        self.assertEqual(len(self.app.slider), 1)
        self.assertFalse(self.app.number_input)

    def test_upload_validation(self):
        self.app.radio[0].set_value("Upload image").run()
        self.app.button[0].click().run()
        self.assertIn("Choose an image", self.app.warning[0].value)

        uploader = self.app.file_uploader[0]
        uploader.upload("broken.png", b"invalid image", "image/png").run()
        self.assertIn("Could not read", self.app.error[0].value)

        for image_format, suffix in [("PNG", "png"), ("JPEG", "jpg"), ("JPEG", "jpeg")]:
            with self.subTest(suffix=suffix):
                buffer = BytesIO()
                Image.new("RGB", (32, 32), "#154477").save(buffer, format=image_format)
                mime_type = "image/png" if image_format == "PNG" else "image/jpeg"
                self.app.file_uploader[0].upload(f"sample.{suffix}", buffer.getvalue(), mime_type).run()
                self.assertFalse(self.app.error)
                self.assertEqual(len(self.app.image), 1)

    def test_demo_results_keep_submitted_settings(self):
        self.assertFalse(self.app.metric)
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.image), 3)
        self.assertEqual([item.value for item in self.app.metric], ["Airplane", "Bird"])
        self.assertIn("84.0% confidence", [item.value for item in self.app.caption])
        self.assertTrue(any("FGSM · Epsilon 8/255" in item.value for item in self.app.caption))
        self.app.selectbox[2].select("PGD").run()
        self.app.slider[0].set_value(12).run()
        self.assertTrue(any("FGSM · Epsilon 8/255" in item.value for item in self.app.caption))
        self.app.button[0].click().run()
        self.assertTrue(any("PGD · Epsilon 12/255 · Alpha 2/255 · 10 iterations" in item.value
                            for item in self.app.caption))
        self.assertEqual(len(self.app.table), 1)

        self.app.radio[0].set_value("Upload image").run()
        self.app.button[0].click().run()
        self.assertIn("Choose an image", self.app.warning[0].value)
        self.assertEqual(len(self.app.image), 3)
