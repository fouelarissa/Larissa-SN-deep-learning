"""Métriques en dollars, pas seulement en unités normalisées.

Un RMSE sur rendements cumulés normalisés ne parle à personne. Tout le tableau
d'évaluation est donc ramené au prix, horizon par horizon, avec le baseline
plat (le cours du jour de l'origine, répété sur 20 séances) comme garde-fou :
si le LSTM ne bat pas ce baseline, il n'a rien appris d'utile à cet horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def prices_from_cumulative(last_close: np.ndarray, cumulative_log_returns: np.ndarray) -> np.ndarray:
    last_close = np.asarray(last_close, dtype=float)[:, None]
    return last_close * np.exp(np.asarray(cumulative_log_returns, dtype=float))


def per_horizon_metrics(actual_price: np.ndarray, pred_price: np.ndarray, last_close: np.ndarray) -> pd.DataFrame:
    actual_price = np.asarray(actual_price, dtype=float)
    pred_price = np.asarray(pred_price, dtype=float)
    last_close = np.asarray(last_close, dtype=float)
    horizon = actual_price.shape[1]
    naive_price = np.repeat(last_close[:, None], horizon, axis=1)

    rows = []
    for h in range(horizon):
        err = pred_price[:, h] - actual_price[:, h]
        err_naive = naive_price[:, h] - actual_price[:, h]
        actual_dir = np.sign(actual_price[:, h] - last_close)
        pred_dir = np.sign(pred_price[:, h] - last_close)
        # Un rendement exactement nul est rare ; on l'exclut du score de sens.
        usable = actual_dir != 0
        rows.append(
            {
                "horizon_jours": h + 1,
                "rmse_usd": float(np.sqrt(np.mean(err**2))),
                "mae_usd": float(np.mean(np.abs(err))),
                "mape_pct": float(np.mean(np.abs(err / actual_price[:, h])) * 100.0),
                "rmse_naif_usd": float(np.sqrt(np.mean(err_naive**2))),
                "mae_naif_usd": float(np.mean(np.abs(err_naive))),
                "gain_rmse_vs_naif_pct": float(
                    (1.0 - np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(err_naive**2))) * 100.0
                ),
                "direction_accuracy_pct": float(np.mean(pred_dir[usable] == actual_dir[usable]) * 100.0),
            }
        )
    return pd.DataFrame(rows)


def overall_metrics(actual_price: np.ndarray, pred_price: np.ndarray, last_close: np.ndarray) -> dict:
    table = per_horizon_metrics(actual_price, pred_price, last_close)
    return {
        "rmse_usd": float(table["rmse_usd"].mean()),
        "mae_usd": float(table["mae_usd"].mean()),
        "mape_pct": float(table["mape_pct"].mean()),
        "rmse_naif_usd": float(table["rmse_naif_usd"].mean()),
        "gain_rmse_vs_naif_pct": float(table["gain_rmse_vs_naif_pct"].mean()),
        "direction_accuracy_pct": float(table["direction_accuracy_pct"].mean()),
        "rmse_jour1_usd": float(table.loc[0, "rmse_usd"]),
        "rmse_jour20_usd": float(table.loc[19, "rmse_usd"]) if len(table) >= 20 else None,
        "gain_jour20_pct": float(table.loc[19, "gain_rmse_vs_naif_pct"]) if len(table) >= 20 else None,
    }
