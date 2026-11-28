# Local trained checkpoints (not included)
Place the notebook's state_dict files here. Supported names:

- clean_model.pth or best_model.pth (final wide CNN, not an earlier model)
- fgsm_model.pth
- pgd10_model.pth or Best_Robust_Model.pth
- pgd15_model.pth

The loader uses strict state_dict matching and weights_only=True. Missing models raise an explicit error. Never substitute randomly initialized weights for live demonstrations. Copy export_weights_cell.py into the original notebook only if the trained models are still in memory. The original notebook outputs cannot recreate the weights. Keep these files local; they are ignored by git.
