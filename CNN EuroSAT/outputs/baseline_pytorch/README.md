# CNN de base EuroSAT (PyTorch)

Petit CNN construit pour ce projet : 4 blocs de convolution (32, 64, 128, 192 filtres), pooling global moyen, tête 192 -> 128 -> 4. Entrée : image 64x64 RGB en [0, 1] (tenseur NCHW) ; la normalisation est dans le module (tampons `img_mean` et `img_std`, calculés sur l'entraînement). `forward` rend les logits des 4 classes ; `embedding` rend le vecteur de 192 cases pour le refus hors domaine.

## Recharger le modèle

```python
import importlib.util
spec = importlib.util.spec_from_file_location("modele", "modele_pytorch.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
from safetensors.torch import load_file
modele = module.construire_modele()
modele.load_state_dict(load_file("model.safetensors")); modele.eval()
```

Autres formats dans ce dossier : `model_state_dict.pt` (`torch.load(..., weights_only=True)`) et, quand l'export a pu se faire sur la machine, `model.onnx` qui rend directement les probabilités. Les métriques, la température et les seuils de refus sont dans `metadata.json` et `ood_params.npz`.

Classes : AnnualCrop (cultures annuelles), Forest (forêt), HerbaceousVegetation (végétation herbacée), Highway (autoroute).
