"""Indicateurs causaux calculés séance par séance.

Chaque valeur à la date t n'utilise que des informations connues au plus tard
à la clôture de t. Aucun indicateur centré, aucun lissage qui regarde vers
l'avenir, aucun remplissage par interpolation rétrospective.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ret1",
    "ret5",
    "ret20",
    "vol5",
    "vol20",
    "vol60",
    "range_pct",
    "close_position",
    "gap_log",
    "volume_log_ratio20",
    "rsi14_centered",
    "dist_sma20",
    "dist_sma60",
]


def _rsi14(close: pd.Series) -> pd.Series:
    """RSI 14 en moyenne simple des gains et pertes, borné entre 0 et 100."""
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = (-delta.clip(upper=0))
    mean_gain = gains.rolling(14).mean()
    mean_loss = losses.rolling(14).mean()
    rsi = 100.0 - 100.0 / (1.0 + mean_gain / mean_loss.replace(0, np.nan))
    rsi = rsi.where(mean_loss > 0, 100.0)
    rsi = rsi.where(~(mean_gain.isna() & mean_loss.isna()), np.nan)
    return rsi


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les 13 variables d'entrée au OHLCV, puis retire le temps de
    chauffe (60 séances à cause de vol60 et dist_sma60)."""
    out = df.sort_index().copy()
    close = out["Close"].astype(float)
    log_close = np.log(close)

    out["ret1"] = log_close.diff(1)
    out["ret5"] = log_close.diff(5)
    out["ret20"] = log_close.diff(20)

    out["vol5"] = out["ret1"].rolling(5).std()
    out["vol20"] = out["ret1"].rolling(20).std()
    out["vol60"] = out["ret1"].rolling(60).std()

    high_low = (out["High"] - out["Low"]).replace(0, np.nan)
    out["range_pct"] = high_low / close
    out["close_position"] = (close - out["Low"]) / high_low
    out["gap_log"] = np.log(out["Open"] / close.shift(1))

    volume_ma20 = out["Volume"].rolling(20).mean()
    out["volume_log_ratio20"] = np.log(
        (out["Volume"] + 1.0) / (volume_ma20 + 1.0)
    )

    out["rsi14_centered"] = (_rsi14(close) - 50.0) / 50.0
    out["dist_sma20"] = np.log(close / close.rolling(20).mean())
    out["dist_sma60"] = np.log(close / close.rolling(60).mean())

    out = out.dropna(subset=FEATURE_COLUMNS)
    return out
