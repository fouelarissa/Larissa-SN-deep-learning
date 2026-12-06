# Paysages satellite et cours de Boeing

Deux projets d'apprentissage profond vivent côte à côte dans ce dossier, avec une seule
application Streamlit pour les interroger.

| Dossier | Sujet | Modèles |
|---|---|---|
| `CNN EuroSAT/` | Quatre paysages vus du satellite (cultures, forêt, herbe, autoroute) | CNN construit de zéro et transfert learning MobileNetV2, en PyTorch |
| `cout d'action de Boeing LSTM/` | Cours de Boeing, 20 séances à l'avance | LSTM empilé avec attention, ensemble de trois graines, en PyTorch |

## Lancer l'application

```powershell
python -m pip install -r requirements.txt
streamlit run app_streamlit.py
```

La marche à suivre complète pour la mettre en ligne sur Streamlit Cloud est
dans [DEPLOIEMENT_STREAMLIT.md](DEPLOIEMENT_STREAMLIT.md).

L'onglet CNN a besoin des dossiers `CNN EuroSAT/outputs/baseline_pytorch/` et
`CNN EuroSAT/outputs/transfert_pytorch/` remplis par le notebook.
L'onglet LSTM a besoin des checkpoints `models/ba_lstm_20d_production.pt` et
`models/ba_lstm_20d_candidate.pt`, eux aussi produits par leur notebook.

## Vérifier les prévisions du LSTM contre Yahoo Finance

```powershell
cd "cout d'action de Boeing LSTM"
python scripts\verify_predictions.py
```

Le script compare le fichier de cours du projet à l'extrait Yahoo récent conservé dans
`outputs/verification/`, puis remet les prévisions du modèle candidat en face des clôtures
réelles du bloc de test. Il écrit `outputs/verification/historique_predictions_test.csv` et
`verification_summary.json`, que l'application affiche dans l'onglet « L'historique vérifié ».

## Refaire les entraînements

```powershell
cd "CNN EuroSAT"
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "CNN_EuroSAT_PyTorch.ipynb"

cd "..\cout d'action de Boeing LSTM"
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "notebooks\01_LSTM_Boeing_prediction_20_jours.ipynb"
```

Cette machine n'a pas de carte graphique CUDA : PyTorch tourne sur le CPU. Les notebooks
détectent CUDA tout seuls et l'utiliseraient sur une autre machine, sans changement de code.
