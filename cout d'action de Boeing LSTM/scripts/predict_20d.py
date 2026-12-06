"""Recharge le checkpoint de production et produit la prévision à 20 séances.

Usage depuis la racine du dossier projet :
    python scripts/predict_20d.py
    python scripts/predict_20d.py --download

Sans option, le fichier data/raw/BA_daily_yahoo.csv est réutilisé tel quel.
Avec --download, un nouvel historique Yahoo Finance est téléchargé avant la
prévision. Dans les deux cas, le modèle chargé est celui du checkpoint : cet
outil ne réentraîne rien.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from boeing_lstm.data import download_ohlcv, load_ohlcv_csv, save_ohlcv
from boeing_lstm.dataset import RobustScalerNP, last_window
from boeing_lstm.features import add_features
from boeing_lstm.model import build_model
from boeing_lstm.predict import build_forecast_frame, ensemble_cumulative_returns


def main() -> None:
    parser = argparse.ArgumentParser(description="Prévision BA à 20 séances depuis le checkpoint de production")
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "ba_lstm_20d_production.pt"))
    parser.add_argument("--data", default=str(ROOT / "data" / "raw" / "BA_daily_yahoo.csv"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "prediction_20_jours_script.csv"))
    parser.add_argument("--download", action="store_true", help="Retélécharger BA depuis Yahoo Finance")
    args = parser.parse_args()

    data_path = Path(args.data)
    if args.download:
        ba = download_ohlcv("BA", start_date="2010-01-01")
        save_ohlcv(ba, data_path)
    else:
        ba = load_ohlcv_csv(data_path)

    featured = add_features(ba)
    # Ce checkpoint est produit par ce projet. Ne charger de cette façon que des fichiers de confiance.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    feature_scaler = RobustScalerNP.from_dict(checkpoint["feature_scaler"])
    target_scaler = RobustScalerNP.from_dict(checkpoint["target_scaler"])

    models = []
    for state in checkpoint["state_dicts"]:
        model = build_model(len(checkpoint["feature_columns"]), config)
        model.load_state_dict(state)
        model.eval()
        models.append(model)

    modelling = featured.loc[checkpoint["training_window"][0]:].copy()
    window = last_window(modelling, checkpoint["feature_columns"], feature_scaler, int(config["lookback"]))
    cumulative = float(checkpoint["shrinkage_alpha"]) * ensemble_cumulative_returns(models, window, target_scaler)[0]
    frame = build_forecast_frame(
        featured.index.max(),
        float(featured["Close"].iloc[-1]),
        cumulative,
        residual_quantiles=checkpoint["residual_quantiles"],
        horizon=int(config["horizon"]),
    )
    frame["date_prevue"] = frame["date_prevue"].dt.date
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    print(frame.to_string(index=False))
    print("\nFichier écrit :", output_path)


if __name__ == "__main__":
    main()
