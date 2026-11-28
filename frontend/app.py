import os
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import adapter
import mock_adapter

MODELS = {
    "clean": "Clean-trained CNN",
    "fgsm": "FGSM-trained CNN",
    "pgd10": "PGD-10-trained CNN",
    "pgd15": "PGD-15-trained CNN",
}
BENCHMARKS = pd.DataFrame(
    [
        ("Clean data", "91.89%", "82.92%", "81.85%", "80.81%"),
        ("FGSM attack", "8.39%", "46.11%", "46.48%", "46.14%"),
        ("PGD-10 attack", "0.00%", "20.69%", "40.63%", "40.74%"),
    ],
    columns=["Evaluation", "Clean model", "FGSM model", "PGD-10 model", "PGD-15 model"],
)


def read_upload(upload):
    with Image.open(upload) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("Choose a PNG or JPEG image.")
        return ImageOps.exif_transpose(source).convert("RGB")


def show_preview(image, label):
    if image.width <= 64 and image.height <= 64:
        image = image.resize((image.width * 7, image.height * 7), Image.Resampling.NEAREST)
    else:
        image = image.copy()
        image.thumbnail((448, 448))
    st.image(image, width=224, caption=label, alt=label, output_format="PNG")


def show_results(result, settings, source_name, true_label, demo):
    model_id, attack, epsilon, alpha, iterations = settings
    st.header("Experiment results")
    summary = f"{source_name} · {MODELS[model_id]} · {attack} · Epsilon {epsilon}/255"
    if attack == "PGD":
        summary += f" · Alpha {alpha}/255 · {iterations} iterations"
    st.text(summary)
    if demo:
        st.info("Illustrative fixture predictions and confidence. The blank panels are placeholders.")

    images = (
        ("Original image", "Selected image preview" if demo else "Input given to the CNN",
         "original_image"),
        ("Adversarial image", "Placeholder" if demo else "Input after the attack",
         "adversarial_image"),
        ("Perturbation", "Placeholder" if demo else "Perturbation (visibility enhanced)",
         "perturbation_image"),
    )
    for column, (title, caption, key) in zip(st.columns(3), images):
        with column:
            st.subheader(title)
            show_preview(result[key], caption)

    if true_label is not None:
        st.write(f"**Ground-truth class** · {true_label}")
    else:
        st.write("**Ground-truth class** · Unknown")

    original = result["original_label"]
    adversarial = result["adversarial_label"]
    for column, side in zip(st.columns(2), ("original", "adversarial")):
        with column, st.container(border=True):
            label = result[f"{side}_label"]
            confidence = result[f"{side}_confidence"]
            st.metric(f"{side.capitalize()} prediction", label.capitalize())
            st.caption(f"{confidence:.1%} confidence")
            if true_label is not None and not demo:
                if label == true_label:
                    st.badge("Correct", color="green")
                else:
                    st.badge("Incorrect", color="red")

    if not demo:
        if true_label is not None and original != true_label:
            st.info("The clean input was already misclassified.")
        elif true_label is not None and adversarial != true_label:
            st.warning("The attack changed a correct prediction to an incorrect one.")
        else:
            st.write("The predicted class changed." if original != adversarial
                     else "The predicted class stayed the same.")


def request_run():
    st.session_state.run_requested = True


@st.cache_data(show_spinner="Loading available samples…")
def sample_options(backend_name):
    backend = adapter.load_backend(backend_name) if backend_name else mock_adapter
    return adapter.list_samples(backend)


st.set_page_config(page_title="CIFAR-10 Adversarial Robustness", layout="wide")
st.html(Path(__file__).with_name("theme.css"))
st.title("CIFAR-10 Adversarial Robustness")
st.write("Explore how FGSM and PGD attacks affect CNN image classification.")
backend_name = os.environ.get("CIFAR10_BACKEND", "").strip()
demo = not backend_name
if demo:
    st.badge("Demo mode — mock output", color="yellow")
    backend = mock_adapter
else:
    try:
        backend = adapter.load_backend(backend_name)
    except Exception as error:
        st.error("The live model could not be loaded. Check the backend module and its dependencies.")
        st.text(f"{type(error).__name__}: {error}")
        st.stop()
    st.badge("Live model", color="blue")

requested = st.session_state.pop("run_requested", False)
image = true_label = source_name = None
with st.sidebar:
    st.header("Experiment settings")
    st.subheader("Select image")
    source = st.radio("Image source", ["CIFAR-10 sample", "Upload image"])
    if source == "CIFAR-10 sample":
        try:
            samples = sample_options(backend_name)
        except Exception as error:
            st.error("Could not load samples. Check the dataset or switch to Upload image.")
            st.text(f"{type(error).__name__}: {error}")
        else:
            if samples:
                sample_id = st.selectbox(
                    "Labeled demo sample" if demo else "Labeled sample", samples,
                    format_func=lambda key: samples[key]["true_label"].capitalize()
                    + ("" if demo else f" · {key}"),
                )
                image = samples[sample_id]["preview"]
                true_label = samples[sample_id]["true_label"]
                source_name = f"{true_label.capitalize()} demo sample" if demo else f"Sample {sample_id}"
                st.caption(f"Ground-truth class: {true_label}" + (" (fixture label)" if demo else ""))
            else:
                st.info("No labeled samples are available. Switch to Upload image to continue.")
    else:
        upload = st.file_uploader("Image file", type=["png", "jpg", "jpeg"])
        if upload is not None:
            try:
                image = read_upload(upload)
                source_name = upload.name
                if "displayed" in st.session_state:
                    show_preview(image, "Uploaded image preview")
            except (OSError, Image.DecompressionBombError, ValueError):
                st.error("Could not read this image. Choose a valid PNG or JPEG.")
    st.caption("The models classify images into the ten CIFAR-10 categories.")

    st.subheader("Select trained model")
    model_id = st.selectbox("Trained model", MODELS, format_func=MODELS.__getitem__,
                          label_visibility="collapsed")

    st.subheader("Configure adversarial attack")
    attack = st.selectbox("Attack", ["FGSM", "PGD"])
    epsilon = st.slider("Epsilon (× 1/255)", 0, 16, 8)
    alpha = iterations = None
    if attack == "PGD":
        alpha = st.slider("Alpha (× 1/255)", 1, 16, 2)
        iterations = st.number_input("Iterations", 1, 100, 10)
    st.button("Run experiment", type="primary", width="stretch", disabled=requested,
              on_click=request_run)

if requested:
    if image is None:
        st.session_state.run_notice = ("warning", "Choose an image before running the experiment.")
    else:
        settings = (model_id, attack, epsilon, alpha, iterations)
        try:
            with st.spinner("Running experiment…"):
                result = adapter.run_experiment(backend, image.copy(), *settings)
                if true_label is not None and result["true_label"] not in (None, true_label):
                    raise ValueError("The returned true label differs from the sample label.")
            st.session_state.displayed = (result, settings, source_name, true_label, demo)
        except Exception as error:
            st.session_state.run_notice = ("error", f"{type(error).__name__}: {error}")
    st.rerun()

notice = st.session_state.pop("run_notice", None)
if notice is not None:
    level, message = notice
    if level == "warning":
        st.warning(message)
    else:
        st.error("The experiment could not run. Check the selected settings and backend.")
        st.text(message)

if "displayed" in st.session_state:
    show_results(*st.session_state.displayed)
else:
    st.header("Selected image")
    st.write("Select an image, choose a model and attack, then run the experiment.")
    st.caption("A larger epsilon allows greater changes to the input pixels.")
    if image is not None:
        label = "Synthetic demo sample" if demo else "CIFAR-10 sample preview"
        show_preview(image, label if true_label else "Uploaded image preview")

st.divider()
st.header("Existing model comparison")
st.caption("Historical notebook results — epsilon = 8/255 for attack evaluations")
st.table(BENCHMARKS, hide_index=True)
st.write("Adversarial training improved robustness in these experiments, with a trade-off in clean accuracy.")
st.caption("Values supplied in the assignment discussion. Notebook verification is pending.")
