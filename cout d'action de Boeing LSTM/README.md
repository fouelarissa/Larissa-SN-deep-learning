# Prédiction du cours de Boeing sur 20 séances avec un LSTM

Ce dossier contient une étude complète et reproductible du cours de l'action **The Boeing Company (BA, NYSE)**, avec un modèle LSTM qui prévoit, à la clôture d'une séance, les rendements cumulés des 20 séances suivantes.

Le travail est organisé autour d'un notebook principal, dans le même ordre que l'étude CNN précédente : analyses statistiques et analytiques d'abord, preprocessing ensuite, choix et présentation de l'architecture, entraînement, évaluation contre des baselines, prévision sur 20 jours, visualisation du modèle, puis sauvegarde prête pour une intégration.

## Données

Les données viennent de Yahoo Finance, téléchargées avec `yfinance`. Le fichier fourni avec ce travail contient 4 257 séances, du 4 janvier 2010 au 4 décembre 2026. La dernière clôture du fichier est de 169,49 USD. Le SPY est téléchargé sur la même période pour servir de repère de marché dans les analyses ; le modèle, lui, ne reçoit que des variables construites à partir de BA.

Pour retélécharger les données :

```powershell
python scripts\download_data.py
```

Le script réessaie en cas de coupure réseau et écrit une trace de provenance dans `data/raw/download_metadata.json`.

## Modèle en bref

- Fenêtre d'entrée : 60 séances, 13 variables causales (rendements sur 1, 5 et 20 séances, volatilités sur 5, 20 et 60 séances, fourchette du jour, position de la clôture, gap d'ouverture, volume relatif, RSI 14 centré, distances aux moyennes mobiles à 20 et 60 séances).
- Cible : les rendements logarithmiques cumulés de j+1 à j+20, rapportés à la clôture d'origine. Le prix se reconstruit par exponentiation.
- Architecture : LSTM de 32 unités, dropout, LSTM de 16 unités, pooling par attention sur les 60 séances, tête dense de 32 unités, sortie linéaire de 20 valeurs. Prédiction directe en une passe, pas de récursion séance par séance.
- Entraînement : AdamW, perte de Huber, clipping de gradient, arrêt anticipé sur validation, lots de 128 fenêtres, ensemble de trois graines.
- Découpage : chronologique, avec une purge de 20 séances entre entraînement, validation et test. Les scalers robustes sont ajustés sur l'entraînement seul.
- Garde-fous à l'évaluation : baseline plat (dernière clôture répétée) et baseline de dérive médiane. Un facteur de shrinkage, choisi sur la validation, peut rapprocher la prévision du baseline plat si le modèle parle trop fort.

Les chiffres d'évaluation ne sont pas recopiés ici à la main : ils vivent dans les sorties du notebook (`outputs/candidate_metrics_by_horizon.csv`, `outputs/lookback_comparison.csv`) et dans `outputs/rapport_prediction.md`, généré à chaque exécution avec les valeurs du moment.

## Arborescence

```text
cout d'action de Boeing LSTM/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # BA et SPY téléchargés depuis Yahoo Finance
│   └── processed/            # ba_features_depuis_2016.csv : les 13 variables causales
├── notebooks/
│   └── 01_LSTM_Boeing_prediction_20_jours.ipynb
├── src/boeing_lstm/
│   ├── config.py             # fenêtre, horizon, architecture, entraînement
│   ├── data.py               # téléchargement Yahoo Finance et nettoyage
│   ├── features.py           # 13 variables causales
│   ├── dataset.py            # fenêtrage direct, scaler robuste, purge temporelle
│   ├── model.py              # architecture LSTM + attention
│   ├── train.py              # boucle d'entraînement PyTorch
│   ├── metrics.py            # métriques en dollars, par horizon
│   └── predict.py            # prévision 20 séances et intervalles empiriques
├── scripts/
│   ├── download_data.py      # téléchargement BA + SPY avec provenance
│   └── predict_20d.py        # recharge le checkpoint et produit la prévision
├── models/
│   ├── ba_lstm_20d_production.pt
│   ├── ba_lstm_20d_candidate.pt
│   └── model_metadata.json
└── outputs/
    ├── figures/              # 15 figures du notebook
    ├── prediction_20_jours.csv
    ├── rapport_prediction.md
    ├── candidate_metrics_by_horizon.csv
    ├── lookback_comparison.csv
    └── cache/                # modèles entraînés, réutilisés si la configuration ne change pas
```

## Exécuter le notebook

Depuis la racine du projet (le dossier qui contient ce README), avec un environnement Python 3.10 ou plus :

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab
```

ou, en exécution complète sans interface :

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "notebooks/01_LSTM_Boeing_prediction_20_jours.ipynb"
```

Attention au détail qui coûte cher : le chemin contient des espaces et une apostrophe, d'où les guillemets dans la commande. Les entraînements longs sont mis en cache dans `outputs/cache` avec une empreinte de configuration. Relancer le notebook ne réentraîne donc pas un modèle identique, et toute modification de configuration, de variables ou de dernière séance connue invalide le cache concerné.

Sur CPU, une première exécution complète prend un certain temps (comparaison des fenêtres 30, 60 et 90 séances, ensemble candidat de trois graines, réentraînement final de trois graines). Avec un GPU CUDA disponible, PyTorch l'utilise automatiquement.

## Produire une prévision sans réentraîner

```powershell
python scripts\predict_20d.py
```

Le script recharge `models/ba_lstm_20d_production.pt`, recalcule les variables sur le dernier fichier de données présent, et écrit `outputs/prediction_20_jours_script.csv`. Avec `--download`, il retélécharge d'abord BA depuis Yahoo Finance. Ce script est aussi la forme minimale du branchement dans une application : fournir un historique OHLCV couvrant la chauffe des indicateurs (au moins 60 séances avant la fenêtre), charger les scalers et les modèles depuis le checkpoint, moyenner les rendements cumulés des trois graines, appliquer le facteur de shrinkage, puis reconstruire les prix.

## Fichiers de sortie importants

- `outputs/prediction_20_jours.csv` : les 20 séances prévues, avec rendement cumulé, prix central et bornes d'un intervalle empirique à 80 %.
- `outputs/rapport_prediction.md` : le rapport généré par le notebook, avec les métriques du protocole candidat et la lecture de la prévision du moment.
- `models/ba_lstm_20d_production.pt` : ensemble réentraîné sur toute la fenêtre modélisée 2016-2026, avec ses scalers, son facteur de shrinkage, ses quantiles de résidus et son historique d'entraînement.
- `models/ba_lstm_20d_candidate.pt` : l'ensemble évalué proprement sur train, validation puis test. Ses métriques sont celles citées dans le rapport.
- `models/model_metadata.json` : métadonnées lisibles sans PyTorch, avec tailles et empreintes SHA-256 des fichiers sauvegardés.
- `outputs/prediction_20_jours_script.csv` : même prévision, reproduite par `scripts/predict_20d.py` après rechargement du checkpoint.
- `outputs/verification/` : contrôle indépendant des données Yahoo du dernier mois et des prédictions du modèle candidat sur le test.

## Limites à garder en tête

Le modèle ne voit ni les nouvelles, ni les taux, ni les constructeurs concurrents. Un choc entre l'origine et j+20 rend la trajectoire centrale caduque le jour où il se produit, et l'intervalle empirique ne couvre que les erreurs passées d'un régime comparable. Le gain sur le baseline plat est modeste sur le test, ce que le notebook affiche au lieu de le cacher. Enfin, aucun backtest de stratégie n'est inclus : il n'y a ni coûts de transaction, ni slippage, ni règle de passage de positions. Ce travail produit une prévision de prix documentée, pas un système de négociation.
