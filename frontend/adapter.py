"""Frontend boundary for a teammate-provided experiment callable."""

from PIL import Image

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def run_experiment(backend, image, model_id, attack, epsilon, alpha, iterations):
    result = backend.run_experiment(
        image=image,
        model_id=model_id,
        attack=attack.lower(),
        epsilon=epsilon / 255,
        alpha=alpha / 255 if alpha is not None else None,
        iterations=iterations,
    )
    for key in ("original_image", "adversarial_image", "perturbation_image"):
        preview = result[key]
        if not isinstance(preview, Image.Image) or preview.size != (32, 32) or preview.mode != "RGB":
            raise ValueError(f"{key} must be a 32×32 RGB Pillow image.")
        preview.load()
    for side in ("original", "adversarial"):
        if result[f"{side}_label"] not in CLASSES:
            raise ValueError(f"{side}_label must be a CIFAR-10 class.")
        if not 0 <= result[f"{side}_confidence"] <= 1:
            raise ValueError(f"{side}_confidence must be between 0 and 1.")
    if result["true_label"] is not None and result["true_label"] not in CLASSES:
        raise ValueError("true_label must be a CIFAR-10 class or None.")
    return result
