# Copy this cell into the ORIGINAL notebook after training, while models are in memory.
# It does not train models. It skips unavailable variables and never substitutes random weights.
from pathlib import Path
import torch

output_dir = Path('models')
output_dir.mkdir(exist_ok=True)
for filename, variable in {
    'clean_model.pth': 'wide_model',
    'fgsm_model.pth': 'FGSM_model',
    'pgd10_model.pth': 'PGD10_model',
    'pgd15_model.pth': 'PGD15_model',
}.items():
    trained_model = globals().get(variable)
    if trained_model is None:
        print(f'Skipped {variable}: not in memory. Look for its existing checkpoint.')
        continue
    torch.save({k: v.detach().cpu() for k, v in trained_model.state_dict().items()}, output_dir / filename)
    print(f'Saved {output_dir / filename}')
