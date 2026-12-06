"""Confronte les prévisions déjà faites par le LSTM aux cours réels de Boeing.

Deux contrôles, séparés exprès :

1. Les données du projet viennent-elles bien de Yahoo Finance ? Le fichier
   `data/raw/BA_daily_yahoo.csv` est comparé à l'extrait frais conservé dans
   `outputs/verification/BA_yahoo_dernier_mois.csv`, téléchargé depuis
   l'interface publique de Yahoo Finance.
2. Les prévisions du modèle candidat, faites sur des séances qu'il n'a jamais
   vues, collent-elles aux cours qui ont suivi ? Chaque origine du bloc de test
   produit 20 prix prévus ; on les met en face des 20 clôtures réelles.

Le script écrit deux fichiers lisibles par l'application Streamlit :
`historique_predictions_test.csv` (une ligne par origine) et
`verification_summary.json` (les chiffres qui résument le contrôle).

Usage, depuis la racine du projet :
    python scripts/verify_predictions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from boeing_lstm.data import load_ohlcv_csv
from boeing_lstm.dataset import RobustScalerNP, build_datasets, cumulative_log_returns, make_windows
from boeing_lstm.features import FEATURE_COLUMNS, add_features
from boeing_lstm.metrics import overall_metrics, per_horizon_metrics, prices_from_cumulative
from boeing_lstm.model import build_model
from boeing_lstm.predict import ensemble_cumulative_returns

SORTIE = ROOT / "outputs" / "verification"
SORTIE.mkdir(parents=True, exist_ok=True)


def controler_source(ba: pd.DataFrame) -> dict:
    """Compare le fichier du projet à l'extrait Yahoo récent, s'il est présent."""
    chemin_extrait = SORTIE / "BA_yahoo_dernier_mois.csv"
    if not chemin_extrait.exists():
        return {"extrait_disponible": False}
    extrait = pd.read_csv(chemin_extrait, parse_dates=["date"]).set_index("date")["close_yahoo"]
    commun = ba["Close"].reindex(extrait.index).dropna()
    if len(commun) == 0:
        return {"extrait_disponible": True, "dates_communes": 0}
    ecarts = (commun - extrait.reindex(commun.index)).abs()
    return {
        "extrait_disponible": True,
        "dates_communes": int(len(commun)),
        "ecart_max_usd": float(ecarts.max()),
        "ecart_moyen_usd": float(ecarts.mean()),
        "conforme": bool(ecarts.max() < 0.02),
        "derniere_cloture_fichier": float(ba["Close"].iloc[-1]),
        "derniere_cloture_yahoo": float(extrait.iloc[-1]),
        "derniere_date_fichier": str(ba.index.max().date()),
    }


def charger_ensemble(chemin: Path):
    """Reconstruit l'ensemble de modèles depuis un checkpoint du projet."""
    # Fichier produit par ce projet : on peut le relire avec weights_only=False.
    checkpoint = torch.load(chemin, map_location="cpu", weights_only=False)
    modeles = []
    for etat in checkpoint["state_dicts"]:
        modele = build_model(len(checkpoint["feature_columns"]), checkpoint["model_config"])
        modele.load_state_dict(etat)
        modele.eval()
        modeles.append(modele)
    return checkpoint, modeles


def controler_predictions(ba: pd.DataFrame) -> dict:
    """Prévisions du candidat sur le bloc de test, face aux clôtures réelles."""
    chemin = ROOT / "models" / "ba_lstm_20d_candidate.pt"
    if not chemin.exists():
        return {"checkpoint_disponible": False}

    checkpoint, modeles = charger_ensemble(chemin)
    featured = add_features(ba)
    modelling = featured.loc[checkpoint["training_window"][0]:].copy()
    lookback = int(checkpoint["model_config"]["lookback"])
    horizon = int(checkpoint["model_config"]["horizon"])
    ds = build_datasets(modelling, checkpoint["feature_columns"], lookback=lookback, horizon=horizon)

    feature_scaler = RobustScalerNP.from_dict(checkpoint["feature_scaler"])
    target_scaler = RobustScalerNP.from_dict(checkpoint["target_scaler"])
    brut = modelling[checkpoint["feature_columns"]].to_numpy(dtype=float)
    fenetres = make_windows(feature_scaler.transform(brut), ds.test_origin_idx, lookback)
    pred_cum = ensemble_cumulative_returns(modeles, fenetres, target_scaler)
    alpha = float(checkpoint["shrinkage_alpha"])
    pred_cum = alpha * pred_cum

    closes = modelling["Close"].to_numpy(dtype=float)
    act_cum = cumulative_log_returns(closes, ds.test_origin_idx, horizon)
    last_close = closes[ds.test_origin_idx]
    dates = modelling.index[ds.test_origin_idx]
    if "test_window" in checkpoint:
        debut, fin = checkpoint["test_window"]
        recouvre = (str(dates[0].date()) >= str(debut)) and (str(dates[-1].date()) <= str(fin))
        if not recouvre:
            print(
                "Attention : les origines recalculées sortent de la fenêtre de test "
                f"sauvegardée ({debut} au {fin}). Vérifier le découpage."
            )
    prix_reel = prices_from_cumulative(last_close, act_cum)
    prix_prevu = prices_from_cumulative(last_close, pred_cum)

    quantiles = checkpoint["residual_quantiles"]
    q10 = np.asarray(quantiles["q10"], dtype=float)
    q90 = np.asarray(quantiles["q90"], dtype=float)
    bas = prices_from_cumulative(last_close, pred_cum + q10[None, :])
    haut = prices_from_cumulative(last_close, pred_cum + q90[None, :])
    couverture = ((prix_reel >= bas) & (prix_reel <= haut)).mean(axis=0)

    table_horizon = per_horizon_metrics(prix_reel, prix_prevu, last_close)
    resume = overall_metrics(prix_reel, prix_prevu, last_close)

    lignes = []
    for i, date in enumerate(dates):
        lignes.append(
            {
                "date_origine": date.date().isoformat(),
                "cloture_origine_usd": round(float(last_close[i]), 2),
                "prix_prevu_j20_usd": round(float(prix_prevu[i, -1]), 2),
                "prix_reel_j20_usd": round(float(prix_reel[i, -1]), 2),
                "erreur_j20_usd": round(float(prix_prevu[i, -1] - prix_reel[i, -1]), 2),
                "erreur_absolue_j20_usd": round(float(abs(prix_prevu[i, -1] - prix_reel[i, -1])), 2),
                "dans_intervalle_80_j20": bool(bas[i, -1] <= prix_reel[i, -1] <= haut[i, -1]),
                "borne_basse_j20_usd": round(float(bas[i, -1]), 2),
                "borne_haute_j20_usd": round(float(haut[i, -1]), 2),
            }
        )
    pd.DataFrame(lignes).to_csv(SORTIE / "historique_predictions_test.csv", index=False)
    table_horizon.round(4).to_csv(SORTIE / "metriques_par_horizon_test.csv", index=False)

    return {
        "checkpoint_disponible": True,
        "origines_test": int(len(dates)),
        "premiere_origine": dates[0].date().isoformat(),
        "derniere_origine": dates[-1].date().isoformat(),
        "derniere_cloture_connue": str(modelling.index.max().date()),
        "shrinkage_alpha": alpha,
        "couverture_intervalle_80_moyenne": float(couverture.mean()),
        "couverture_intervalle_80_j20": float(couverture[-1]),
        "metriques": resume,
        "rmse_par_horizon_usd": table_horizon["rmse_usd"].round(2).tolist(),
        "rmse_naif_par_horizon_usd": table_horizon["rmse_naif_usd"].round(2).tolist(),
    }


def main() -> int:
    ba = load_ohlcv_csv(ROOT / "data" / "raw" / "BA_daily_yahoo.csv")
    source = controler_source(ba)
    predictions = controler_predictions(ba)
    resultat = {
        "date_du_controle": pd.Timestamp.now().date().isoformat(),
        "source_yahoo": source,
        "predictions_candidat": predictions,
    }
    (SORTIE / "verification_summary.json").write_text(
        json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Contrôle de la source Yahoo Finance")
    if source.get("extrait_disponible"):
        print(f"  dates communes : {source['dates_communes']}")
        print(f"  écart maximum : {source['ecart_max_usd']:.4f} USD")
        print(f"  conforme : {source['conforme']}")
    else:
        print("  extrait Yahoo absent, contrôle de source sauté")

    print("\nContrôle des prévisions du candidat sur le test")
    if predictions.get("checkpoint_disponible"):
        m = predictions["metriques"]
        print(f"  origines : {predictions['origines_test']} "
              f"({predictions['premiere_origine']} au {predictions['derniere_origine']})")
        print(f"  RMSE moyen : {m['rmse_usd']:.2f} USD, MAE : {m['mae_usd']:.2f} USD, "
              f"MAPE : {m['mape_pct']:.2f} %")
        print(f"  gain face au baseline plat : {m['gain_rmse_vs_naif_pct']:+.2f} %")
        print(f"  sens de variation : {m['direction_accuracy_pct']:.1f} %")
        print(f"  couverture de l'intervalle à 80 % : "
              f"{predictions['couverture_intervalle_80_moyenne']:.1%}")
    else:
        print("  checkpoint candidat absent : lancer le notebook d'abord")
    print(f"\nDétail écrit dans : {SORTIE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
