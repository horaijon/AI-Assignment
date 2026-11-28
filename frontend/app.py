from pathlib import Path


import streamlit as st
from PIL import Image, ImageOps

import mock_adapter

MODELS = {
    "clean": "Clean-trained CNN",
    "fgsm": "FGSM-trained CNN",
    "pgd10": "PGD-10-trained CNN",
    "pgd15": "PGD-15-trained CNN",
}


def read_upload(upload):
    with Image.open(upload) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("Choose a PNG or JPEG image.")
        return ImageOps.exif_transpose(source).convert("RGB")


def show_preview(image, label):
    if image.width <= 64 and image.height <= 64:
        image = image.resize((image.width * 6, image.height * 6), Image.Resampling.NEAREST)
    st.image(image, width=224, caption=label, alt=label)


st.set_page_config(page_title="CIFAR-10 Adversarial Robustness", layout="wide")
st.html(Path(__file__).with_name("theme.css"))

st.title("CIFAR-10 Adversarial Robustness")
st.write("Explore how FGSM and PGD attacks affect CNN image classification.")
st.info("**Demo mode — mock output** · The sample illustrations are synthetic.")

image = None
with st.sidebar:
    st.header("Experiment settings")
    st.subheader("Select image")
    source = st.radio("Image source", ["CIFAR-10 sample", "Upload image"])
    if source == "CIFAR-10 sample":
        samples = {sample["id"]: sample for sample in mock_adapter.list_samples()}
        sample_id = st.selectbox(
            "Labeled demo sample", list(samples),
            format_func=lambda key: samples[key]["true_label"].capitalize(),
        )
        image = samples[sample_id]["preview"]
        st.caption(f"Ground-truth class: {samples[sample_id]['true_label']} (fixture label)")
    else:
        upload = st.file_uploader("Image file", type=["png", "jpg", "jpeg"])
        if upload is not None:
            try:
                image = read_upload(upload)
            except (OSError, Image.DecompressionBombError, ValueError):
                st.error("Could not read this image. Choose a valid PNG or JPEG.")
    st.caption("The models classify images into the ten CIFAR-10 categories.")

    st.subheader("Select trained model")
    model_id = st.selectbox("Trained model", MODELS, format_func=MODELS.__getitem__)

    st.subheader("Configure adversarial attack")
    attack = st.selectbox("Attack", ["FGSM", "PGD"])
    epsilon = st.slider("Epsilon (× 1/255)", 0, 16, 8)
    alpha = iterations = None
    if attack == "PGD":
        alpha = st.slider("Alpha (× 1/255)", 1, 16, 2)
        iterations = st.number_input("Iterations", 1, 100, 10)
    submitted = st.button("Run experiment", type="primary", width="stretch")

st.header("Selected image")
st.write("Select an image, choose a model and attack, then run the experiment.")
st.caption("A larger epsilon allows greater changes to the input pixels.")
if image is not None:
    show_preview(image, "Selected image preview")
elif submitted:
    st.warning("Choose an image before running the experiment.")
