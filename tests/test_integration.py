import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from backend import experiment, service
from frontend import adapter


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        (root / 'models').mkdir()
        torch.manual_seed(1)
        model = service.AugCNNModel_1(3, 64, 10)
        torch.save(model.state_dict(), root / 'models' / 'best_model.pth')
        cls.root_patch = patch.object(service, 'ROOT', root)
        cls.root_patch.start()
        cls.addClassCleanup(cls.root_patch.stop)
        cls.image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8))

    def test_sample_contract(self):
        class Dataset:
            targets = list(range(10))*3
            def __getitem__(self, index):
                return Image.new('RGB', (32, 32)), self.targets[index]
        with patch.object(experiment, 'CIFAR10', return_value=Dataset()) as factory:
            samples = adapter.list_samples(experiment)
        self.assertEqual(len(samples), 20)
        self.assertEqual({s['true_label'] for s in samples.values()}, set(service.CLASS_NAMES))
        self.assertFalse(factory.call_args.kwargs['train'])

    def test_fgsm_contract_and_true_label(self):
        result = adapter.run_experiment(experiment, self.image, 'clean', 'FGSM', 8, None, None, true_label='cat')
        self.assertEqual(result['true_label'], 'cat')
        self.assertEqual(result['attack_label'], 'cat')
        self.assertGreater(result['linf'], 0)
        self.assertLessEqual(result['linf'], 8/255 + 1e-5)
        self.assertEqual(result['original_image'].tobytes(), self.image.tobytes())
        delta = np.asarray(result['adversarial_image'], dtype=int)-np.asarray(result['original_image'], dtype=int)
        self.assertLessEqual(np.abs(delta).max(), 8)

    def test_pgd_contract_and_upload_label(self):
        result = adapter.run_experiment(experiment, self.image, 'clean', 'PGD', 8, 2, 10)
        self.assertIsNone(result['true_label'])
        self.assertEqual(result['attack_label'], result['original_label'])
        self.assertGreater(result['linf'], 0)
        self.assertLessEqual(result['linf'], 8/255 + 1e-5)
        again = adapter.run_experiment(experiment, self.image, 'clean', 'PGD', 8, 2, 10)
        self.assertEqual(result['adversarial_image'].tobytes(), again['adversarial_image'].tobytes())

    def test_zero_budget(self):
        result = adapter.run_experiment(experiment, self.image, 'clean', 'PGD', 0, 2, 10)
        self.assertEqual(result['linf'], 0)
        self.assertEqual(result['original_image'].tobytes(), result['adversarial_image'].tobytes())
        self.assertEqual(result['original_label'], result['adversarial_label'])

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            adapter.run_experiment(experiment, self.image, 'fgsm', 'FGSM', 8, None, None)

    def test_checkpoint_not_updated(self):
        path = service.checkpoint_path('clean')
        before = path.read_bytes()
        adapter.run_experiment(experiment, self.image, 'clean', 'FGSM', 8, None, None)
        self.assertEqual(before, path.read_bytes())

    def test_legacy_contract(self):
        from frontend import mock_adapter
        result = adapter.run_experiment(mock_adapter, self.image, 'clean', 'FGSM', 8, None, None, true_label='cat')
        self.assertIsNone(result['true_label'])


if __name__ == '__main__':
    unittest.main()
