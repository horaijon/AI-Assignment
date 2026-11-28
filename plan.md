# Frontend Implementation Plan — CIFAR-10 Adversarial Robustness

## 1. Project overview

**Academic project title:** Adversarial Robustness of Convolutional Neural Networks for CIFAR-10 Image Classification

Build a simple local Streamlit dashboard for our AI subject assignment. It will demonstrate how adversarial attacks affect CNN image classification and how adversarial training improves robustness.

The main demonstration is:

1. Select a CIFAR-10 image and a trained CNN.
2. Choose FGSM or PGD and configure the attack.
3. Run the experiment.
4. Show the original image, adversarial image, and perturbation.
5. Compare the original and adversarial predictions.
6. Repeat with an adversarially trained model to observe the difference.

This is a college assignment, not a production product. Prioritize a functional, understandable algorithm demonstration over additional features or visual effects.

## 2. Instructions for Codex

Implement **only the frontend** described in this file.

- First inspect the repository, README, existing files and any backend interface supplied by the teammate.
- Preserve existing research notebooks, neural network architecture, checkpoints, training code, attack algorithms and experimental results.
- Do not train models or implement FGSM/PGD yourself. The teammate owns those parts.
- Use the existing backend interface if available. Otherwise, create a small frontend-facing adapter contract and a clearly labelled mock mode so the UI can be built independently.
- Do not add React, a REST server, authentication, a database, cloud deployment or additional AI features.
- Do not invent experimental results or represent mock output as real model inference.
- Work through the checklist in Section 9, testing each stage before proceeding.

## 3. Technology stack

| Technology | Purpose |
|---|---|
| Python | Application language |
| Streamlit | Local web interface |
| Pillow | Image preview and upload handling |
| Pandas | Display the existing model comparison table |

Reuse the team's existing Python environment. Add only the frontend dependencies that are missing. PyTorch, Torchvision, model loading, preprocessing and attack functions belong to the teammate's implementation.

## 4. Scope and responsibilities

| Frontend (my responsibility) | AI/backend (teammate's responsibility) |
|---|---|
| Dashboard layout | CNN architecture and trained weights |
| Image picker and upload UI | CIFAR-10 dataset retrieval |
| Model and attack controls | Correct image preprocessing |
| Display predictions and confidence | Clean and adversarial inference |
| Original/adversarial/perturbation previews | FGSM and PGD execution |
| Historical comparison table | Export real metrics and confusion matrices |
| Loading and error states | Validation of model inputs and attack parameters |

The frontend should treat the backend as a callable Python module. A separate web API is not required.

## 5. Single-page dashboard

Use one Streamlit page with a sidebar for experiment settings and a main area for the output.

### Header

- Title: **CIFAR-10 Adversarial Robustness**
- Subtitle: *Explore how FGSM and PGD attacks affect CNN image classification.*
- A small mode indicator: **Live model** or **Demo mode — mock output**.

### Sidebar — Experiment settings

**1. Select image**

- Radio buttons: `CIFAR-10 sample` or `Upload image`.
- Dataset mode: choose an available labelled sample supplied by the teammate. Show its ground-truth class.
- Upload mode: accept PNG, JPG and JPEG. Validate that the file is a readable image; show the preview.
- Display a short note that the models classify images into the ten CIFAR-10 categories, not arbitrary objects.
- For uploaded images, the true class is unknown unless the user provides a trusted label. Do not claim classification correctness.

**2. Select trained model**

- Clean-trained CNN
- FGSM-trained CNN
- PGD-10-trained CNN
- PGD-15-trained CNN

The model name describes how it was **trained**. It does not determine which attack the user may select.

**3. Configure adversarial attack**

- Attack: FGSM or PGD.
- Epsilon (perturbation strength): slider in steps of 1/255. Suggested range 0/255–16/255, default 8/255, subject to the teammate's supported range.
- For PGD only, show alpha (step size) and iterations. Suggested defaults are 2/255 and 10 iterations, to be confirmed against the actual attack function.
- Hide PGD-only settings for FGSM.
- Convert slider units to the corresponding decimal pixel-space values at the adapter boundary. The backend handles correct normalization and clipping.
- Button: **Run experiment**.

Use an explicit button, not automatic inference every time a widget changes. Disable or avoid duplicate submissions while an experiment runs.

### Main area — Before running

- Brief instruction: "Select an image, choose a model and attack, then run the experiment."
- Show the selected image preview.
- Clearly explain epsilon: a larger value allows greater changes to the input pixels.
- Do not display made-up predictions while waiting.

### Main area — Experiment results

Use three equal image columns:

| Original image | Adversarial image | Perturbation |
|---|---|---|
| Image given to the CNN | Image after the attack | Visualized difference between the two |

- Use the actual 32×32 model inputs returned by the backend. Enlarge for viewing without changing the experiment.
- Ask the backend to return a contrast-enhanced perturbation preview if needed. Label it **Perturbation (visibility enhanced)** so it is not mistaken for the actual perturbation magnitude.
- Do not generate a decorative noise pattern as the perturbation.

Below the images, show two clear prediction cards:

- **Original prediction:** class and confidence (%).
- **Adversarial prediction:** class and confidence (%).

If the sample has a known true label, show it and whether each prediction is correct. If it was already misclassified on the clean input, say so; do not treat that as a successful clean-to-incorrect attack. For unknown labels, report whether the class changed without claiming correctness or attack success.

Show the model, attack, epsilon and (for PGD) alpha and iterations used for the displayed result. The result must remain tied to the submitted settings, even if sidebar controls are changed afterwards.

If probabilities are supplied by the backend, optionally display a simple bar chart of original vs. adversarial class probabilities. This is secondary; complete the image and prediction comparison first.

### Main area — Existing model comparison

Below the interactive experiment, display the project's previously recorded benchmark results. Do not rerun the full CIFAR-10 test set from the UI.

| Evaluation | Clean model | FGSM model | PGD-10 model | PGD-15 model |
|---|---:|---:|---:|---:|
| Clean data | 91.89% | 82.92% | 81.85% | 80.81% |
| FGSM attack | 8.39% | 46.11% | 46.48% | 46.14% |
| PGD-10 attack | 0.00% | 20.69% | 40.63% | 40.74% |

Label these as **Historical notebook results — epsilon = 8/255 for attack evaluations**. The values are from the shared assignment discussion; confirm them against the teammate's notebook before final submission. They must never be shown as the result of a single live image experiment.

One short explanation beneath the table: adversarial training improved robustness in these experiments, with a trade-off in clean accuracy.

If the teammate supplies actual confusion matrix images, display them in an optional collapsed section. Otherwise omit that section. No extra benchmark or attack is required.

## 6. Frontend/backend interface

Use the teammate's existing function signatures if there are any. The following is a **proposed contract**, not an instruction to implement the AI algorithms.

The teammate should provide:

- `list_samples()`: available CIFAR-10 samples with an ID, preview and true class.
- `run_experiment(image, model_id, attack, epsilon, alpha, iterations)`: performs preprocessing, inference and attack execution, and returns one response.

Suggested model IDs: `clean`, `fgsm`, `pgd10`, `pgd15`. Suggested attack IDs: `fgsm`, `pgd`.

Minimum response:

```text
original_image       # RGB image, actual model input
adversarial_image    # RGB image, after perturbation
perturbation_image   # visualization of the actual difference
original_label       # predicted class
original_confidence  # value from 0 to 1
adversarial_label    # predicted class
adversarial_confidence
true_label           # known dataset label, or None
```

Agree on image format (PIL image or RGB array), label ordering, confidence units, supported parameters and checkpoint names with the teammate before connecting the live implementation.

The ten CIFAR-10 categories are: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. Verify that model outputs use the same label ordering as the training code.

### Mock mode

If the actual backend is not available yet:

- Create a lightweight fixture adapter that returns placeholder images and sample output.
- Show an obvious mock-mode banner.
- Label all fixture values as illustrative.
- Do not simulate scientific claims or show pretend attack results as real.
- Keep the same response shape as the real adapter so switching to live integration requires minimal UI changes.

If the live backend fails, display the actual error with a friendly explanation. Do not silently switch to mocks.

## 7. Design guidelines

Keep the UI simple and suitable for a college presentation.

- Light-only neo-brutalist theme with a white background, square controls, and readable text.
- Streamlit's native components; minimal custom CSS, if any.
- Green highlighting for correct classification and red for incorrect classification, with accompanying text labels.
- Make the three images the main visual focus.
- Use simple tables and plain English.
- Do not build a landing page, login page, complex navigation, animated effects or decorative dashboard widgets.

## 8. Suggested frontend files

Adapt to the existing repository structure instead of reorganizing unrelated files.

```text
README.md               # How to run and connect the dashboard
frontend/
  app.py                # Streamlit dashboard
  adapter.py            # Frontend-facing interface to teammate's module
  mock_adapter.py       # Mock fixtures for independent UI testing
  requirements.txt     # Frontend-specific dependencies, if needed
```

If there is already an application directory or shared dependency file, reuse it. Keep all frontend logic small and easy for us to explain during the viva.

Example run command from the repository root:

```bash
python -m streamlit run frontend/app.py
```

## 9. Implementation checklist

### Phase 1 — Basic interface

- [x] Inspect repository and confirm where frontend files should live.
- [x] Create the one-page Streamlit layout.
- [x] Add sample picker/upload, model dropdown, attack dropdown and conditional parameters.
- [x] Add the Run experiment button and image preview.

### Phase 2 — Results display

- [x] Wire the UI to a mock adapter with the documented response shape.
- [x] Display the three image panels and prediction/confidence cards. Demo mode labels the adversarial and perturbation panels as placeholders.
- [x] Handle known versus unknown true labels in the results panel.
- [x] Keep results in session state until the next successful run.
- [x] Show loading, missing-image and invalid-input states.
- [x] Add the historical benchmark comparison table.

### Phase 3 — Integration and testing

- [x] Implement the frontend adapter and document the backend contract in the [README](README.md#connect-the-teammates-backend).
- [x] Verify upload handling, conditional attack controls, and epsilon and alpha conversion.
- [x] Verify all four model selections, result rendering, and error handling with a test adapter.
- [x] Write setup instructions and add [demo-mode screenshots](README.md#dashboard-screenshots).
- [ ] Connect the teammate's real adapter without modifying the AI algorithms.
- [ ] Run an actual FGSM experiment on a CIFAR-10 sample.
- [ ] Run an actual PGD experiment on a CIFAR-10 sample.
- [ ] Verify each available trained checkpoint loads and confirm that the displayed results match the live backend output.
- [ ] Confirm the historical benchmark values against the teammate's notebook.
- [ ] Capture live-mode screenshots for the assignment report.

The frontend is ready for handoff. Live verification requires the teammate's importable experiment module, labeled CIFAR-10 samples, and trained checkpoints. Set `CIFAR10_BACKEND` to the module name using the README instructions. The notebook is needed to confirm the historical benchmark table.

## 10. Final faculty demonstration

1. Select a labelled CIFAR-10 image.
2. Choose the clean-trained CNN, FGSM and epsilon 8/255.
3. Run and explain the clean and adversarial images and predictions.
4. Change to PGD and explain the repeated attack steps briefly.
5. Try the same image and attack using a PGD-10-trained CNN.
6. Use the recorded benchmark table to explain the clean accuracy versus robustness trade-off.

Choose a real sample during testing that clearly illustrates the behavior; do not hard-code its output. Not every image must be misclassified by an attack or defended successfully.

**Definition of done:** The dashboard can run locally, accept a sample or upload, send the selected parameters to the teammate's real FGSM/PGD implementation, and faithfully display the actual input, perturbation and predictions. It needs to be simple enough to demonstrate and explain in a few minutes.

**Out of scope:** New neural networks, new attack algorithms, FAB-based training, additional research experiments, authentication, deployment and elaborate UI features.
