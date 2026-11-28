import os
import sys
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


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
        self.assertTrue(any("FGSM · Epsilon 8/255" in item.value for item in self.app.text))
        self.app.selectbox[2].select("PGD").run()
        self.app.slider[0].set_value(12).run()
        self.assertTrue(any("FGSM · Epsilon 8/255" in item.value for item in self.app.text))
        self.app.button[0].click().run()
        self.assertTrue(any("PGD · Epsilon 12/255 · Alpha 2/255 · 10 iterations" in item.value
                            for item in self.app.text))
        self.assertEqual(len(self.app.table), 1)

        self.app.radio[0].set_value("Upload image").run()
        self.app.button[0].click().run()
        self.assertIn("Choose an image", self.app.warning[0].value)
        self.assertEqual(len(self.app.image), 3)

    def test_live_boundary_and_error_retains_previous_result(self):
        image = Image.new("RGB", (32, 32), "#154477")
        response = {
            "original_image": image,
            "adversarial_image": Image.new("RGB", (32, 32), "#555555"),
            "perturbation_image": Image.new("RGB", (32, 32), "#777777"),
            "original_label": "airplane",
            "original_confidence": 0.93,
            "adversarial_label": "bird",
            "adversarial_confidence": 0.54,
            "true_label": "airplane",
        }
        backend = SimpleNamespace(
            list_samples=lambda: [{"id": "test-sample", "preview": image, "true_label": "airplane"}],
            run_experiment=Mock(return_value=response),
        )
        with patch.dict(os.environ, {"CIFAR10_BACKEND": "assignment_test_backend"}), \
                patch.dict(sys.modules, {"assignment_test_backend": backend}):
            self.app.run()
            self.assertIn(":blue-badge[Live model]", [item.value for item in self.app.markdown])
            for model in ("clean", "fgsm", "pgd10", "pgd15"):
                self.app.selectbox[1].select(model).run()
                self.app.button[0].click().run()
                submitted = backend.run_experiment.call_args.kwargs
                self.assertEqual(submitted["model_id"], model)
                self.assertEqual(submitted["attack"], "fgsm")
                self.assertEqual(submitted["epsilon"], 8 / 255)
                self.assertIsNone(submitted["alpha"])
                self.assertIsNone(submitted["iterations"])
                self.assertEqual(submitted["image"].tobytes(), image.tobytes())
            self.assertEqual([item.value for item in self.app.metric], ["Airplane", "Bird"])
            self.assertIn("93.0% confidence", [item.value for item in self.app.caption])
            self.assertIn("The attack changed", self.app.warning[0].value)

            backend.run_experiment.return_value = {**response, "original_label": "cat"}
            self.app.selectbox[2].select("PGD").run()
            self.app.slider[0].set_value(0).run()
            self.app.slider[1].set_value(3).run()
            self.app.number_input[0].set_value(15).run()
            self.app.button[0].click().run()
            submitted = backend.run_experiment.call_args.kwargs
            self.assertEqual(submitted["attack"], "pgd")
            self.assertEqual(submitted["epsilon"], 0)
            self.assertEqual(submitted["alpha"], 3 / 255)
            self.assertEqual(submitted["iterations"], 15)
            self.assertIn("already misclassified", self.app.info[0].value)

            backend.run_experiment.side_effect = RuntimeError("Checkpoint unavailable")
            self.app.selectbox[2].select("FGSM").run()
            self.app.button[0].click().run()
            self.assertIn("The experiment could not run", self.app.error[0].value)
            self.assertIn("RuntimeError: Checkpoint unavailable", [item.value for item in self.app.text])
            self.assertTrue(any("PGD · Epsilon 0/255" in item.value for item in self.app.text))
            self.assertEqual(self.app.metric[0].value, "Cat")

            backend.run_experiment.side_effect = None
            self.app.radio[0].set_value("Upload image").run()
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            self.app.file_uploader[0].upload("unlabeled.png", buffer.getvalue(), "image/png").run()
            self.app.button[0].click().run()
            self.assertTrue(any("Ground-truth class** · Unknown" in item.value
                                for item in self.app.markdown))
            self.assertIn("The predicted class changed.", [item.value for item in self.app.markdown])
            self.assertFalse(self.app.warning)

    def test_configured_backend_import_failure_stays_live(self):
        with patch.dict(os.environ, {"CIFAR10_BACKEND": "assignment_backend_missing"}):
            self.app.run()
        self.assertIn("The live model could not be loaded", self.app.error[0].value)
        self.assertIn("assignment_backend_missing", self.app.text[0].value)
        self.assertFalse(any("Demo mode" in item.value for item in self.app.markdown))
        self.assertFalse(self.app.button)
