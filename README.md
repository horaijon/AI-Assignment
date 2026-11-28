# AI Assignment

**Adversarial Robustness of Convolutional Neural Networks for CIFAR-10 Image Classification**

A local Streamlit dashboard that compares a CNN’s original and adversarial predictions alongside the assignment’s historical benchmark results. Demo mode uses synthetic images and clearly labeled illustrative output.

## Run locally

From the repository root, use the team’s Python environment or create one with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py
```

Choose a sample or upload a PNG or JPEG, select a CNN and attack, then click **Run experiment**. PGD reveals step size and iteration controls. The results panel keeps the settings from the last successful run.

Run the frontend checks with `python -m unittest discover -s frontend -v`.

## Dashboard screenshots

**Demo results and historical benchmark table**

![Light-mode dashboard showing a synthetic airplane, placeholder image panels, and the historical benchmark table](docs/demo-results.png)

**PGD controls before a run**

![Light-mode dashboard showing a synthetic truck and the PGD epsilon, alpha, and iteration controls](docs/demo-pgd-controls.png)

## Connect the teammate’s backend

When the teammate’s module and checkpoints are available, make the module importable in the same environment and start the app with its dotted module name.

```sh
CIFAR10_BACKEND=your_team_module python -m streamlit run frontend/app.py
```

The module must expose these two callables:

| Callable | Contract |
| --- | --- |
| `list_samples()` | Returns records with `id` (unique string), `preview` (RGB Pillow image to pass to the experiment), and `true_label` (CIFAR-10 class). |
| `run_experiment(image, model_id, attack, epsilon, alpha, iterations)` | Accepts an RGB Pillow image, model ID `clean`, `fgsm`, `pgd10`, or `pgd15`, and attack ID `fgsm` or `pgd`. Epsilon and alpha are decimal pixel-space values. For FGSM, alpha and iterations are `None`. |

Return a mapping with these fields:

- `original_image` and `adversarial_image` are the actual 32×32 RGB Pillow model inputs. `perturbation_image` is a 32×32 RGB Pillow visibility-enhanced preview of their actual difference.
- `original_label` and `adversarial_label` are lowercase CIFAR-10 class names. `original_confidence` and `adversarial_confidence` are numbers from 0 to 1.
- `true_label` is a known CIFAR-10 class or `None`. The dashboard uses the selected sample’s label for correctness and treats uploads as unlabeled.

The backend owns model loading, input preprocessing, inference, normalization, clipping, and attack execution. A configured backend error is shown in the dashboard. Omitting `CIFAR10_BACKEND` starts demo mode.

## Implementation status

- Phase 1 and Phase 2 are implemented and tested.
- Phase 3 includes the frontend adapter contract, frontend tests with a test backend, and local setup instructions.
- Live verification requires the teammate’s CIFAR-10 sample provider, callable experiment module, and trained checkpoints. Confirm the supported parameters and benchmark values against the teammate’s code and notebook before submission.

[Original frontend implementation plan](plan.md) · [Neo Brutalism theme by Serafim](https://21st.dev/@serafimcloud/themes/neo-brutalism)

## Integrated live backend

The repository now includes `backend.experiment`, implementing the two required callables using the notebook's final CNN and pixel-space FGSM/PGD. The adapter supports an optional `true_label` keyword when a backend advertises `ACCEPTS_TRUE_LABEL=True`; the original contract and mock backend remain compatible. See [integration handoff](INTEGRATION.md) for dependencies, checkpoint filenames, dataset settings, live-mode commands and testing. Actual trained checkpoints are not bundled. The historical benchmark table has been checked against notebook outputs; live verification remains dependent on real checkpoints and dataset access.
