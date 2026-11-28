# Backend integration handoff

Base: teammate repository ZIP, commit `2667a0d9f5a75bebf4df5938bcf2cd4fe00dc77f`.

This is an overlay, not a new frontend. Extract its contents into the existing repository root (the directory containing `frontend/` and `README.md`). It adds `backend/`, `models/README.md`, `results/`, `tests/`, `verify_live.py`, `export_weights_cell.py` and `requirements-backend.txt`. It updates `frontend/adapter.py`, `frontend/app.py`, `.gitignore` and `README.md`. The CSS, fonts, screenshots, original frontend tests and plan are unchanged. Review any edits your teammate made after the base commit before overwriting these four files.

## 1. Install dependencies

Run from the repository root in the team's existing environment or Python 3.11/3.12 environment. Windows PowerShell:

```powershell
python -m pip install -r frontend/requirements.txt -r requirements-backend.txt
```

The model loader automatically selects CUDA when available, otherwise CPU. Use matching PyTorch/torchvision builds for the machine; a CPU installation is sufficient for the UI. The existing frontend version requirements were retained.

## 2. Place trained checkpoints locally

| Model ID | Accepted filename in `models/` |
|---|---|
| clean | `clean_model.pth` or `best_model.pth` |
| fgsm | `fgsm_model.pth` |
| pgd10 | `pgd10_model.pth` or `Best_Robust_Model.pth` |
| pgd15 | `pgd15_model.pth` |

The `best_model.pth` must be the final 64-channel AugCNNModel_1 from cell 175, not any earlier checkpoint. If notebook variables are still in memory, copy `export_weights_cell.py` into a new cell and run it; otherwise use any previously saved checkpoints. Missing checkpoints show a clear error, not fabricated predictions. All model IDs remain selectable to preserve frontend compatibility; use an available one for the demonstration. Do not commit weights or CIFAR-10 data to the public repository; `.gitignore` excludes them.

## 3. Check the live backend

```powershell
python verify_live.py --model clean
python verify_live.py --model pgd10
```

Use only models whose files you have. The script loads the official CIFAR-10 test split via torchvision (downloads the archive if not present) and performs FGSM and PGD on one labelled test image with epsilon 8/255, alpha 2/255, 10 PGD steps. It checks the response schema, ground-truth label and L-infinity budget. A successful run means the pipeline works, not that an attack necessarily changes the predicted class. It does not recompute the historical benchmark. The data directory defaults to `data/`; to reuse a dataset already downloaded elsewhere, set `$env:CIFAR10_DATA_ROOT = 'C:\path\to\data'` (the directory containing `cifar-10-batches-py`). The UI offers two deterministic samples per class and arbitrary RGB image uploads. If the dataset cannot be downloaded, use uploads in the UI.

## 4. Launch the teammate's dashboard

PowerShell:

```powershell
$env:CIFAR10_BACKEND = 'backend.experiment'
python -m streamlit run frontend/app.py
```

Command Prompt:

```bat
set CIFAR10_BACKEND=backend.experiment
python -m streamlit run frontend/app.py
```

macOS/Linux:

```sh
CIFAR10_BACKEND=backend.experiment python -m streamlit run frontend/app.py
```

In live mode choose a test sample, an available model and FGSM, click Run experiment. Then choose PGD and run with defaults. Check that original/adversarial/perturbation previews and probabilities are displayed. An upload uses its original prediction as the attack reference label and its true label remains unknown. A CIFAR-10 sample uses its actual ground truth. Displayed images are 8-bit previews of the float inputs; predictions and L-infinity distances use unrounded tensors. Gray means zero perturbation in the enhanced preview.

To run the original demo, unset CIFAR10_BACKEND; e.g. PowerShell `Remove-Item Env:CIFAR10_BACKEND -ErrorAction SilentlyContinue`.

## 5. Tests and known limits

```powershell
python -m unittest discover -s tests -v
# Run teammate's existing frontend tests after installing Streamlit:
python -m unittest discover -s frontend -v
```

Seven integration tests passed locally with PyTorch 2.10.0+cpu / torchvision 0.25.0+cpu. They use a temporary randomly initialized state_dict and a mocked dataset provider solely to test the interface and mathematical constraints. No test weights are included. Actual CIFAR-10 retrieval, inference with the user's trained weights and Streamlit browser/AppTest execution remain unverified in the build environment. The original notebook architecture was compared structurally to the extracted class and matched exactly. All 12 historical values in the frontend table match the notebook cells 182 and 187 (zero-based), including the later 40.63% PGD-10 result. The historical table is not live evaluation.

## 6. Share changes using Git

Work in the existing clone; if you only downloaded a ZIP, clone the repository first. In the clone, create a branch before extracting this overlay. Review changes and run tests, then:

```sh
git add backend frontend/adapter.py frontend/app.py models/README.md results tests verify_live.py export_weights_cell.py requirements-backend.txt INTEGRATION.md README.md .gitignore
git commit -m "Integrate CIFAR-10 backend with dashboard"
git push -u origin backend-integration
```

Open a pull request into main and ask the frontend teammate to review. No repository was modified remotely by ChatGPT.
