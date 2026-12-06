# Mettre l'application en ligne sur Streamlit Cloud

Ce guide part du dépôt déjà prêt et va jusqu'à l'application ouverte dans le
navigateur. Il n'y a pas de secret à configurer, pas de base de données et pas
de service à payer.

## 1. Ce qui doit être sur GitHub

L'application a besoin de trois familles de fichiers :

- le code : `app_streamlit.py`, `CNN EuroSAT/app_streamlit.py`,
  `CNN EuroSAT/preparation.py`, `CNN EuroSAT/outputs/*/modele_pytorch.py` et
  `cout d'action de Boeing LSTM/src/boeing_lstm/` ;
- les modèles sauvegardés : `model.safetensors`, `metadata.json` et
  `ood_params.npz` pour les deux CNN, puis `ba_lstm_20d_production.pt`,
  `ba_lstm_20d_candidate.pt` et `model_metadata.json` pour le LSTM ;
- les données que l'application lit : les photos de
  `CNN EuroSAT/external-test/`, le fichier
  `cout d'action de Boeing LSTM/data/raw/BA_daily_yahoo.csv`, les figures et
  les rapports de vérification.

Le dossier `data/` à la racine (les images d'entraînement Kaggle) reste hors du
dépôt. Le téléchargement brut `external-test/_source/`, les caches de notebook
et les exports intermédiaires `.pt` et `.onnx` restent dehors eux aussi. Le
fichier `.gitignore` s'en occupe déjà.

Pour vérifier ce que git suivra :

```powershell
git status --ignored
git ls-files
```

## 2. Tester sur la machine avant de pousser

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app_streamlit.py
```

Le navigateur s'ouvre sur `http://localhost:8501`. Les deux onglets doivent
s'afficher, les modèles doivent se charger, et les photos d'exemple doivent
donner une réponse.

## 3. Pousser sur le compte GitHub choisi

Le premier commit est déjà fait dans ce dépôt. Il ne reste qu'à le relier au
dépôt distant du compte qui recevra le projet :

```powershell
git remote add origin https://github.com/<compte>/<depot>.git
git push -u origin main
```

Avec HTTPS, Git Credential Manager demande le jeton du compte au moment du
push. Si un ancien compte est mémorisé, le plus simple est de vider
l'identifiant enregistré dans Windows (Gestionnaire d'identifiants, entrées
GitHub) avant de relancer la commande.

## 4. Créer l'application sur Streamlit Cloud

1. Aller sur `https://share.streamlit.io` et se connecter avec le compte
   GitHub qui vient de recevoir le dépôt.
2. Cliquer sur `Create app`, puis choisir `Deploy from existing repo`.
3. Remplir les trois champs :
   - Repository : `<compte>/<depot>`
   - Branch : `main`
   - Main file path : `app_streamlit.py`
4. Ouvrir `Advanced settings` et choisir la version de Python. Les versions
   épinglées dans `requirements.txt` ont leurs roues binaires pour Python
   3.11, 3.12, 3.13 et 3.14 ; le défaut actuel de la plateforme est 3.14,
   qui est testé. Ne comptez ni sur un fichier `.python-version` ni sur un
   `runtime.txt` : Streamlit Cloud ne les lit pas, seul ce réglage compte.
   Si l'application existe déjà, un simple push des corrections suffit :
   la plateforme reconstruit l'environnement et redémarre, sans avoir à
   supprimer et redéployer l'application.
5. Cliquer sur `Deploy`.

Aucun secret n'est nécessaire. La page de déploiement affiche les journaux en
direct, puis donne l'adresse publique de l'application.

## 5. Ce que fait `requirements.txt`

- `--extra-index-url https://download.pytorch.org/whl/cpu` fait installer
  PyTorch en version CPU. Sans cette ligne, pip prend la roue CUDA et le
  déploiement télécharge plusieurs gigaoctets de bibliothèques NVIDIA.
- `torch==2.15.0+cpu` et `torchvision==0.29.2+cpu` forcent cette roue CPU en
  plus de l'index.
- `opencv-python-headless` évite la dépendance à `libGL`, absente des
  conteneurs Streamlit. La version épinglée est `4.13.0.92` : les versions
  OpenCV ont quatre chiffres, et `5.1.0` n'existe pas sur PyPI (la version
  5.1 publiée est `5.1.0.95`). Épingler `5.1.0` rend la résolution uv
  impossible sur n'importe quelle version de Python.
- `pandas==2.3.3` et `Pillow==11.3.0` sont les premières versions de leur
  série à fournir des roues pour Python 3.14. Les versions précédentes
  (`pandas==2.2.3`, `Pillow==11.0.0`) n'en ont pas : pip retombe alors sur
  les fichiers sources (`.tar.gz`) et la compilation échoue ou traîne.
- `yfinance` n'est plus dans `requirements.txt` : l'application ne lit que
  le CSV déjà sauvegardé, et `boeing_lstm.data` ne l'importe maintenant
  que dans `download_ohlcv`. Sa présence bloquait aussi la résolution uv,
  car il exige `requests>=2.31` alors que l'index miroir PyTorch CPU ne
  contient que `requests==2.28.1`.
- `packages.txt` ajoute `libgomp1`, la bibliothèque OpenMP utilisée par
  PyTorch.

## 6. Temps de déploiement

Le premier déploiement prend quelques minutes : PyTorch et Streamlit Cloud
téléchargent et installent les paquets une fois. Les déploiements suivants
réutilisent le cache et repartent en moins d'une minute. Une fois lancée,
l'application répond rapidement.

## 7. Si quelque chose bloque

| Message | Cause | Correction |
|---|---|---|
| `Because there is no version of opencv-python-headless==5.1.0` | cette version n'existe pas sur PyPI (les versions OpenCV ont quatre chiffres, ex. `5.1.0.95`) | épingler une version publiée, ici `4.13.0.92` |
| `pandas-2.2.3.tar.gz` téléchargé au lieu d'une roue, puis compilation sans fin | `pandas==2.2.3` n'a pas de roue pour Python 3.14, le défaut actuel de la plateforme | `pandas==2.3.3` (idem `Pillow==11.0.0` → `11.3.0`) |
| `streamlit and yfinance are incompatible` sous uv, à propos de `requests` | `yfinance` exige `requests>=2.31`, mais l'index miroir PyTorch CPU, que uv examine en premier, ne contient que `requests==2.28.1` | retirer `yfinance` des dépendances de l'application (import paresseux dans `download_ohlcv`) |
| `ModuleNotFoundError: No module named ...` | un paquet manque dans `requirements.txt` | ajouter le paquet à la racine, puis relancer le déploiement |
| installation qui dure très longtemps ou dépasse la mémoire | pip a pris la roue CUDA | vérifier la ligne `--extra-index-url` et les versions `+cpu` |
| `ImportError: libGL.so.1` | `opencv-python` classique | garder `opencv-python-headless` |
| `FileNotFoundError` sur un `.pt` ou un `.safetensors` | le modèle n'a pas été poussé | vérifier avec `git ls-files` puis pousser le fichier |
| `FileNotFoundError` sur `BA_daily_yahoo.csv` | les données LSTM ont été ignorées par erreur | vérifier que `.gitignore` ne cible que `/data/` à la racine |
| l'application plante à l'import de `boeing_lstm` | `yfinance` absent | ne devrait plus arriver : l'import est paresseux, il ne sert qu'à télécharger de nouvelles données |
| l'application marche en local mais pas en ligne | un chemin diffère par la casse ou une apostrophe | garder les noms exacts `CNN EuroSAT` et `cout d'action de Boeing LSTM` |

## 8. Limites GitHub à garder en tête

GitHub refuse un fichier de plus de 100 Mo et un push de plus de 2 Go. Le
dépôt préparé ici reste largement en dessous : les poids des modèles utiles
pèsent environ 11 Mo pour les CNN et moins d'1 Mo pour le LSTM. Les fichiers
exclus (dataset Kaggle, exports ONNX, checkpoints intermédiaires) sont ceux
qui feraient grossir le dépôt sans servir l'application.

Pour lister les gros fichiers suivis par git :

```powershell
git ls-files | ForEach-Object { Get-Item $_ } | Sort-Object Length -Descending | Select-Object -First 10 Name, Length
```

## 9. Mettre à jour l'application

Après une modification locale :

```powershell
git add -A
git commit -m "Description courte du changement"
git push
```

Streamlit Cloud détecte le push et redémarre l'application tout seul. Il n'y
a rien à recliquer sur le site.
