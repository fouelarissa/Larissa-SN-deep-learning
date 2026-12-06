"""Prévision directe des 20 prochaines séances et intervalles empiriques.

Les intervalles ne viennent pas du modèle : ils viennent de ses erreurs passées
sur le test, horizon par horizon. Si le modèle s'est trompé de 8 dollars à
j+20 dans le passé récent, l'intervalle à j+20 le dit. C'est moins flatteur,
et nettement plus utile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import BDay

from .dataset import RobustScalerNP
from .train import predict_array


def forecast_trading_dates(last_date: pd.Timestamp, horizon: int = 20) -> list[pd.Timestamp]:
    """Prochains jours ouvrés, hors jours fériés fédéraux américains.

    Le calendrier exact dépend des jours d'ouverture du NYSE ; cette liste est
    une estimation des séances de bourse, suffisante pour étiqueter un horizon.
    """
    calendar = USFederalHolidayCalendar()
    holidays = set(calendar.holidays(start=last_date - pd.Timedelta(days=5), end=last_date + pd.Timedelta(days=60)).date)
    dates = []
    current = pd.Timestamp(last_date)
    while len(dates) < int(horizon):
        current = current + BDay(1)
        if current.date() not in holidays:
            dates.append(current)
    return dates


def ensemble_cumulative_returns(models, x_scaled: np.ndarray, target_scaler: RobustScalerNP) -> np.ndarray:
    """Moyenne des rendements cumulés prédits par plusieurs graines.

    La moyenne se fait après retour à l'échelle réelle des rendements, pas sur
    les unités normalisées : chaque horizon garde sa propre échelle.
    """
    predictions = []
    for model in models:
        scaled = predict_array(model, x_scaled)
        predictions.append(target_scaler.inverse_transform(scaled))
    return np.mean(np.stack(predictions, axis=0), axis=0)


def empirical_residual_quantiles(actual_cumret: np.ndarray, pred_cumret: np.ndarray) -> dict:
    residuals = np.asarray(actual_cumret, dtype=float) - np.asarray(pred_cumret, dtype=float)
    return {
        "q10": np.percentile(residuals, 10, axis=0).tolist(),
        "q90": np.percentile(residuals, 90, axis=0).tolist(),
        "residual_std": np.std(residuals, axis=0).tolist(),
        "n_test_origins": int(residuals.shape[0]),
    }


def build_forecast_frame(
    last_date: pd.Timestamp,
    last_close: float,
    cumulative_returns: np.ndarray,
    residual_quantiles: dict | None = None,
    horizon: int = 20,
) -> pd.DataFrame:
    cumulative_returns = np.asarray(cumulative_returns, dtype=float).reshape(-1)
    if len(cumulative_returns) != int(horizon):
        raise ValueError(f"Il faut {horizon} rendements cumulés, reçu {len(cumulative_returns)}.")
    dates = forecast_trading_dates(pd.Timestamp(last_date), horizon=horizon)
    prices = float(last_close) * np.exp(cumulative_returns)
    frame = pd.DataFrame(
        {
            "date_prevue": dates,
            "horizon_jours": np.arange(1, horizon + 1),
            "rendement_log_cumule": cumulative_returns,
            "prix_prevu_usd": prices,
        }
    )
    if residual_quantiles is not None:
        q10 = np.asarray(residual_quantiles["q10"], dtype=float)
        q90 = np.asarray(residual_quantiles["q90"], dtype=float)
        frame["borne_basse_80pct_usd"] = float(last_close) * np.exp(cumulative_returns + q10)
        frame["borne_haute_80pct_usd"] = float(last_close) * np.exp(cumulative_returns + q90)
    return frame
