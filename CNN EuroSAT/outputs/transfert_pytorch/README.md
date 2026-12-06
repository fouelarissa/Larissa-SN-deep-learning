# Transfert learning EuroSAT - MobileNetV2 (PyTorch)

Backbone MobileNetV2 (poids ImageNet) dont les trois derniers blocs et la tête ont été affinés sur EuroSAT. Tête : pooling global moyen sur le vecteur de 1280 cases, puis Linear(1280, 256), ReLU, Dropout(0.30), Linear(256, 4). Entrée : image 128x128 RGB en [0, 1] (tenseur NCHW) ; la normalisation ImageNet est dans le module. `forward` rend les logits des 4 classes ; `embedding` rend le vecteur de 1280 cases pour le refus hors domaine.

## Recharger le modèle

```python
import importlib.util
spec = importlib.util.spec_from_file_location("modele", "modele_pytorch.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
from safetensors.torch import load_file
modele = module.construire_modele()
modele.load_state_dict(load_file("model.safetensors")); modele.eval()
```

Autres formats dans ce dossier : `model_state_dict.pt` (`torch.load(..., weights_only=True)`) et, quand l'export a pu se faire sur la machine, `model.onnx` qui rend directement les probabilités. `construire_modele()` ne télécharge aucun poids : tout vient du fichier safetensors. Les métriques, la température, les seuils de refus et les centres de classes sont dans `metadata.json` et `ood_params.npz`.

Classes : AnnualCrop (cultures annuelles), Forest (forêt), HerbaceousVegetation (végétation herbacée), Highway (autoroute).
