"""Inference and attacks adapted from the notebook (cells 165, 168–172, 186, 200–201).
Contract: public image tensors are normalized float32 BCHW; epsilon and alpha are
in raw [0,1] pixel space. No training or checkpoint writes happen here.
"""
from pathlib import Path
import torch
from torch.nn import functional as F
from PIL import Image
from torchvision.transforms import v2
from .model import AugCNNModel_1

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
MODEL_NAMES = {'clean':'Clean CNN','fgsm':'FGSM CNN','pgd10':'PGD-10 CNN','pgd15':'PGD-15 CNN'}
ATTACK_NAMES = ['FGSM','PGD','APGD-CE','APGDT','FAB','Square','AutoAttack']
MEAN = [0.4914,0.4822,0.4465]
STD = [0.2470,0.2435,0.2616]
ALIASES = {'clean':['clean_model.pth','best_model.pth'], 'fgsm':['fgsm_model.pth'],
           'pgd10':['pgd10_model.pth','Best_Robust_Model.pth'], 'pgd15':['pgd15_model.pth']}

def checkpoint_path(model_name):
    if model_name not in ALIASES: raise ValueError(f'Unknown model: {model_name}')
    return next((ROOT/'models'/n for n in ALIASES[model_name] if (ROOT/'models'/n).is_file()),None)

def available_models():
    return {k:checkpoint_path(k) for k in MODEL_NAMES}

def load_model(model_name, device=None):
    path = checkpoint_path(model_name)
    if path is None: raise FileNotFoundError(f'Missing weights for {model_name}; add {ALIASES[model_name][0]} in models/.')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = AugCNNModel_1(input_shape=3,hidden_units=64,output_shape=10)
    weights = torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(weights,strict=True)
    return model.to(device).eval()

_transform = v2.Compose([v2.Resize((32,32)),v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(MEAN,STD)])
def preprocess_image(image):
    if not isinstance(image,Image.Image): raise TypeError('Expected PIL image')
    return _transform(image.convert('RGB')).unsqueeze(0)

def _constants(x):
    return x.new_tensor(MEAN).view(1,3,1,1), x.new_tensor(STD).view(1,3,1,1)
def _normalize(x):
    mean,std = _constants(x); return (x-mean)/std

def to_pixels(x):
    mean,std = _constants(x); return (x*std+mean).clamp(0,1)

def _input(model,x):
    if x.ndim != 4 or x.shape[1:] != (3,32,32): raise ValueError('Expected (B,3,32,32) tensor')
    return x.detach().to(device=next(model.parameters()).device,dtype=torch.float32)

def predict(model,image_tensor):
    model.eval()
    with torch.inference_mode():
        probs = model(_input(model,image_tensor)).softmax(dim=1).cpu()
    return [{'class_id':int(p.argmax()),'class_name':CLASS_NAMES[int(p.argmax())],
             'confidence':float(p.max()),'probabilities':p.tolist()} for p in probs]

def generate_adversarial(model,image_tensor,label,attack_name='FGSM',epsilon=8/255,alpha=2/255,iterations=10,seed=42,queries=1000):
    """Return normalized adversarial tensor on the model device. label: int or B labels."""
    if attack_name not in ATTACK_NAMES: raise ValueError('Unsupported attack')
    if not 0<=epsilon<=1 or not 0<alpha<=1 or not 1<=iterations<=100 or not 1<=queries<=5000: raise ValueError('Invalid attack parameters')
    model.eval(); x = _input(model,image_tensor)
    y = torch.as_tensor(label,device=x.device,dtype=torch.long).reshape(-1)
    if len(y)!=len(x) or (y<0).any() or (y>=10).any(): raise ValueError('Provide one valid class label per image')
    if epsilon==0: return x.clone()
    original=to_pixels(x)
    with torch.enable_grad():
        if attack_name in ('FGSM','PGD'):
            p=original.clone()
            if attack_name=='PGD':
                generator=torch.Generator(device=x.device).manual_seed(seed)
                p=(p+torch.empty_like(p).uniform_(-epsilon,epsilon,generator=generator)).clamp(0,1)
            for _ in range(1 if attack_name=='FGSM' else iterations):
                p=p.detach().requires_grad_(True)
                grad,=torch.autograd.grad(F.cross_entropy(model(_normalize(p)),y),p)
                with torch.no_grad():
                    p=p+(epsilon if attack_name=='FGSM' else alpha)*grad.sign()
                    p=(original+(p-original).clamp(-epsilon,epsilon)).clamp(0,1)
            return _normalize(p.detach())
        import torchattacks as ta
        # Pass raw pixels to a wrapper that normalizes exactly once.
        class PixelModel(torch.nn.Module):
            def __init__(self,m): super().__init__(); self.m=m
            def forward(self,p): return self.m(_normalize(p))
        wrapper=PixelModel(model).eval()
        common=dict(model=wrapper,norm='Linf',eps=epsilon,seed=seed)
        if attack_name=='Square': attack=ta.Square(**common,n_restarts=1,n_queries=queries)
        elif attack_name=='AutoAttack': attack=ta.AutoAttack(**common,version='standard',n_classes=10)
        else:
            cls={'APGD-CE':ta.APGD,'APGDT':ta.APGDT,'FAB':ta.FAB}[attack_name]
            attack=cls(**common,n_restarts=1,steps=iterations)
        p=attack(original.detach(),y).detach()
        if not torch.isfinite(p).all(): raise RuntimeError('Attack produced non-finite pixels')
        if (p-original).abs().max()>epsilon+1e-5: raise RuntimeError('Attack exceeded epsilon budget')
        return _normalize(p.clamp(0,1))

def perturbation_stats(original,adversarial):
    delta=(to_pixels(adversarial.detach().cpu())-to_pixels(original.detach().cpu())).abs()
    return {'linf':float(delta.max()),'mean_abs':float(delta.mean()),'l2':float(delta.norm())}

def compare_models(image_tensor,label,attack_name,epsilon,alpha=2/255,iterations=10,*,model_loader=load_model,model_names=None,source_model=None,seed=42,queries=1000,shared_adversarial=None):
    """White-box per-model by default; set source_model for transfer evaluation.
    Return one result per selected model. Unavailable models are not silently fabricated.
    """
    names=list(model_names) if model_names is not None else [k for k,p in available_models().items() if p]
    if not names: raise FileNotFoundError('No checkpoints available')
    common=dict(attack_name=attack_name,epsilon=epsilon,alpha=alpha,iterations=iterations,seed=seed,queries=queries)
    shared=shared_adversarial if source_model and shared_adversarial is not None else (generate_adversarial(model_loader(source_model),image_tensor,label,**common) if source_model else None)
    rows=[]
    for name in names:
        model=model_loader(name)
        adv=shared if shared is not None else generate_adversarial(model,image_tensor,label,**common)
        rows.append({'model':name,'original':predict(model,image_tensor)[0],'adversarial':predict(model,adv)[0],**perturbation_stats(image_tensor,adv)})
    return rows

def load_experimental_results():
    import pandas as pd
    return pd.read_csv(ROOT/'results'/'accuracy_results.csv')
