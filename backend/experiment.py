"""Live adapter for the team's Streamlit dashboard.

The two required callables follow frontend/adapter.py's contract. The optional
true_label keyword is explicitly negotiated by the frontend, so an upload is
never silently treated as a labelled dataset sample.
"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import CIFAR10

from . import service

ACCEPTS_TRUE_LABEL = True
ROOT = Path(__file__).resolve().parents[1]


def list_samples():
    """First two official test images per class, with stable dataset indices."""
    root = Path(os.environ.get('CIFAR10_DATA_ROOT', str(ROOT / 'data')))
    dataset = CIFAR10(root=str(root), train=False, download=True, transform=None)
    counts = [0] * len(service.CLASS_NAMES)
    samples = []
    for index, target in enumerate(dataset.targets):
        if counts[target] >= 2:
            continue
        preview, target = dataset[index]
        samples.append({'id': f'test-{index:05d}', 'preview': preview.convert('RGB'),
                        'true_label': service.CLASS_NAMES[target]})
        counts[target] += 1
        if all(count >= 2 for count in counts):
            break
    return sorted(samples, key=lambda item: (service.CLASS_NAMES.index(item['true_label']), item['id']))


def _pixels(tensor):
    return service.to_pixels(tensor.detach().cpu())[0].permute(1, 2, 0).numpy()


def _rgb(pixels):
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8), 'RGB')


def run_experiment(image, model_id, attack, epsilon, alpha, iterations, *, true_label=None):
    """Single-image, untargeted L-inf FGSM/PGD. No model training or writes.

    The frontend sends decimal pixel-space epsilon/alpha (not slider integers).
    For unlabeled uploads, attack the original prediction, not an invented label.
    """
    if not isinstance(image, Image.Image) or image.mode != 'RGB':
        raise ValueError('Expected an RGB Pillow image.')
    if attack not in ('fgsm', 'pgd'):
        raise ValueError('Choose FGSM or PGD.')
    if true_label is not None and true_label not in service.CLASS_NAMES:
        raise ValueError('Unknown CIFAR-10 label.')
    if attack == 'pgd' and (alpha is None or iterations is None):
        raise ValueError('PGD needs alpha and iterations.')
    model = service.load_model(model_id)
    x = service.preprocess_image(image)
    original = service.predict(model, x)[0]
    label = service.CLASS_NAMES.index(true_label) if true_label is not None else original['class_id']
    x_adv = service.generate_adversarial(
        model, x, label, attack_name=attack.upper(), epsilon=epsilon,
        alpha=alpha if attack == 'pgd' else 2/255,
        iterations=iterations if attack == 'pgd' else 1,
    )
    adversarial = service.predict(model, x_adv)[0]
    p, q = _pixels(x), _pixels(x_adv)
    delta = q - p
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > epsilon + 1e-5:
        raise RuntimeError('Invalid adversarial perturbation.')
    # Fixed budget scaling: negative=dark, positive=light, zero=mid-gray.
    enhanced = np.full_like(delta, .5) if epsilon == 0 else .5 + delta / (2 * epsilon)
    return {
        'original_image': _rgb(p), 'adversarial_image': _rgb(q),
        'perturbation_image': _rgb(enhanced),
        'original_label': original['class_name'], 'original_confidence': original['confidence'],
        'adversarial_label': adversarial['class_name'], 'adversarial_confidence': adversarial['confidence'],
        'true_label': true_label, 'attack_label': service.CLASS_NAMES[label],
        'linf': float(np.max(np.abs(delta))),
    }
