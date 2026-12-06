# Quatre paysages vus par satellite

Deux modèles PyTorch apprennent à reconnaître quatre classes de EuroSAT :
les cultures annuelles, la forêt, la végétation herbacée et l'autoroute.

## Ce qu'il y a dans ce dossier

- `CNN_EuroSAT_PyTorch.ipynb` : le notebook complet. Analyse des images,
  découpage, téléchargement du test externe, entraînement des deux modèles,
  sauvegarde. Tout est dedans, on peut le relancer de zéro.
- `preparation.py` : la préparation commune aux deux modèles (inventaire,
  découpage 70/15/15, augmentations). Le notebook s'en sert.
- `app_streamlit.py` : l'application. On choisit le modèle dans la barre
  latérale, on dépose une photo, elle répond, ou elle refuse si la photo
  sort de ce qu'elle connaît.
- `outputs/baseline_pytorch/` : le CNN construit de zéro, sauvegardé.
- `outputs/transfert_pytorch/` : le transfert learning MobileNetV2, sauvegardé.
- `outputs/preparation/` : le manifeste du découpage et les statistiques.
- `external-test/` : le test externe UC Merced (40 photos par classe), les
  photos hors domaine, et les fichiers qui disent d'où ça vient.
- `data/` n'est pas ici : les photos d'entraînement restent dans le dossier
  `data` à côté du projet, comme elles y étaient.

## Lancer l'application

```
streamlit run app_streamlit.py
```

Il faut avoir lancé le notebook avant : l'application charge les modèles
sauvegardés dans `outputs/`.

## Relancer l'entraînement

Ouvrir `CNN_EuroSAT_PyTorch.ipynb` et tout exécuter. Le téléchargement du
test externe ne se refait pas si le zip est déjà dans
`external-test/_source/`. Sur une machine sans carte graphique, comptez
environ une heure pour les deux modèles.

## Les modèles sauvegardés

Chaque dossier modèle contient la même chose :

- `modele_pytorch.py` : la définition du modèle, autonome ;
- `model.safetensors` : les poids (format recommandé, pas de pickle) ;
- `model_state_dict.pt` : les poids relus avec `weights_only=True` ;
- `model.onnx` : le modèle exporté quand l'export a pu se faire sur la
  machine, qui rend directement les probabilités ;
- `ood_params.npz` : les centres de classes et les seuils pour refuser
  les photos hors domaine ;
- `metadata.json` : les métriques, la température, les seuils, et l'empreinte
  de chaque fichier ;
- `README.md`, `historique.csv`, les courbes et les matrices de confusion.

## Si quelque chose plante au premier lancement

- `sklearn` qui échoue avec une erreur pyarrow : l'environnement mélange un
  pyarrow trop récent pour le numpy installé. Désinstaller pyarrow
  (`pip uninstall pyarrow`) suffit pour ce projet, ou installer une paire
  numpy/pyarrow compatible.
- Le modèle qui ne se charge pas : vérifier que `modele_pytorch.py` du
  dossier est bien à côté de `model.safetensors`, et charger le module avec
  `importlib.util` comme dans les `README.md` des dossiers modèles.
