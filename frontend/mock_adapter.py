"""Small, synthetic image fixtures for the frontend demo."""

from PIL import Image, ImageDraw


def list_samples():
    airplane = Image.new("RGB", (32, 32), "#96b7cf")
    draw = ImageDraw.Draw(airplane)
    draw.rectangle((0, 24, 31, 31), fill="#496851")
    draw.polygon([(0, 23), (7, 17), (13, 23), (22, 17), (31, 23)], fill="#758f78")
    draw.polygon([(4, 11), (7, 11), (11, 14), (17, 14), (13, 8), (16, 8),
                  (23, 14), (28, 14), (30, 16), (28, 18), (21, 18), (15, 22),
                  (12, 22), (15, 18), (7, 17)], fill="#f5eee3")
    draw.line((9, 16, 27, 16), fill="#537591")
    draw.point((27, 15), fill="#274255")

    truck = Image.new("RGB", (32, 32), "#abc4c6")
    draw = ImageDraw.Draw(truck)
    draw.rectangle((0, 21, 31, 31), fill="#54616a")
    draw.line((0, 29, 31, 29), fill="#c9b78c", width=1)
    draw.rectangle((3, 10, 19, 22), fill="#dfae63")
    draw.polygon([(20, 14), (25, 14), (29, 19), (29, 23), (20, 23)], fill="#b45d49")
    draw.polygon([(22, 15), (25, 15), (27, 18), (22, 18)], fill="#dbe6e6")
    for x in (6, 22):
        draw.ellipse((x, 21, x + 5, 26), fill="#253544")
        draw.point((x + 2, 23), fill="#c5c8c6")

    return [
        {"id": "demo-airplane", "preview": airplane, "true_label": "airplane"},
        {"id": "demo-truck", "preview": truck, "true_label": "truck"},
    ]


def run_experiment(image, model_id, attack, epsilon, alpha, iterations):
    # The two blank panels reserve space for live outputs.
    placeholder = Image.new("RGB", (32, 32), "#d9d9d9")
    return {
        "original_image": image.resize((32, 32)),
        "adversarial_image": placeholder,
        "perturbation_image": placeholder.copy(),
        "original_label": "airplane",
        "original_confidence": 0.84,
        "adversarial_label": "bird",
        "adversarial_confidence": 0.61,
        "true_label": None,
    }
