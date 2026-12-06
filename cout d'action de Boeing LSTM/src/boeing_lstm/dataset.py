"""Fenêtrage direct sur 20 séances, normalisation robuste, purge temporelle.

Point sensible du projet : les séquences ne sont construites qu'après le
découpage chronologique, et la dernière origine d'entraînement vérifie
origine + horizon < début de validation. Entre deux blocs, 20 séances ne sont
donc jamais à la fois dans les étiquettes d'un bloc et dans l'entrée du suivant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class RobustScalerNP:
    """Médiane et écart interquartile, ajustés uniquement sur l'entraînement.

    L'écart interquartile doit rester éloigné de zéro. Sur les rendements du
    Boeing, le min-max mettrait mars 2020 au centre de l'échelle et écraserait
    toutes les séances ordinaires ; le robuste évite cet écueil.
    """

    def __init__(self, clip: float = 10.0):
        self.clip = float(clip)
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        self.center_ = np.median(x, axis=0)
        q1 = np.percentile(x, 25, axis=0)
        q3 = np.percentile(x, 75, axis=0)
        scale = q3 - q1
        std = np.std(x, axis=0)
        self.scale_ = np.where(scale > 1e-12, scale, np.where(std > 1e-12, std, 1.0))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RobustScalerNP doit être ajusté avant transform().")
        x = np.asarray(x, dtype=float)
        scaled = (x - self.center_) / self.scale_
        return np.clip(scaled, -self.clip, self.clip)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RobustScalerNP doit être ajusté avant inverse_transform().")
        return np.asarray(x, dtype=float) * self.scale_ + self.center_

    def to_dict(self) -> dict:
        return {
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
            "clip": self.clip,
        }

    @classmethod
    def from_dict(cls, values: dict):
        scaler = cls(clip=float(values.get("clip", 10.0)))
        scaler.center_ = np.asarray(values["center"], dtype=float)
        scaler.scale_ = np.asarray(values["scale"], dtype=float)
        return scaler


@dataclass
class SplitData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_origin_idx: np.ndarray
    val_origin_idx: np.ndarray
    test_origin_idx: np.ndarray
    feature_scaler: RobustScalerNP
    target_scaler: RobustScalerNP
    train_end_idx: int
    val_end_idx: int


def cumulative_log_returns(close: np.ndarray, origin_idx: np.ndarray, horizon: int) -> np.ndarray:
    """Rendement cumulé à chaque horizon : log(P[t+h] / P[t]), h = 1..H."""
    close = np.asarray(close, dtype=float)
    offsets = np.arange(1, horizon + 1)
    target_idx = origin_idx[:, None] + offsets[None, :]
    return np.log(close[target_idx] / close[origin_idx][:, None])


def make_windows(features: np.ndarray, origin_idx: np.ndarray, lookback: int) -> np.ndarray:
    """Fenêtre [t-lookback+1, t] pour chaque origine t. Forme (n, lookback, F)."""
    features = np.asarray(features, dtype=float)
    starts = origin_idx - lookback + 1
    if np.any(starts < 0):
        raise ValueError("Certaines origines sont trop proches du début de la série.")
    index = starts[:, None] + np.arange(lookback)[None, :]
    return features[index]


def _segment_origins(start: int, end_exclusive: int, lookback: int, horizon: int) -> np.ndarray:
    first = max(start, lookback - 1)
    last_stop = end_exclusive - horizon
    if last_stop <= first:
        return np.array([], dtype=int)
    return np.arange(first, last_stop)


def build_datasets(
    featured: pd.DataFrame,
    feature_columns: list[str],
    lookback: int = 60,
    horizon: int = 20,
    train_end_idx: int | None = None,
    val_end_idx: int | None = None,
) -> SplitData:
    """Construit train, validation et test sans fuite entre les blocs.

    Les indices de coupure sont des positions dans `featured`. Par défaut,
    65 % des lignes pour l'entraînement et 15 % ensuite pour la validation.
    La coupure est faite sur le temps, jamais au hasard.
    """
    n = len(featured)
    if train_end_idx is None:
        train_end_idx = int(n * 0.65)
    if val_end_idx is None:
        val_end_idx = int(n * 0.80)
    if not (0 < train_end_idx < val_end_idx < n):
        raise ValueError("Coupures temporelles invalides.")

    raw_features = featured[feature_columns].to_numpy(dtype=float)
    close = featured["Close"].to_numpy(dtype=float)

    feature_scaler = RobustScalerNP().fit(raw_features[:train_end_idx])
    scaled_features = feature_scaler.transform(raw_features)

    train_origins = _segment_origins(0, train_end_idx, lookback, horizon)
    val_origins = _segment_origins(train_end_idx, val_end_idx, lookback, horizon)
    test_origins = _segment_origins(val_end_idx, n, lookback, horizon)
    if len(train_origins) == 0 or len(val_origins) == 0 or len(test_origins) == 0:
        raise ValueError("Un bloc ne contient aucune origine exploitable.")

    y_train_raw = cumulative_log_returns(close, train_origins, horizon)
    target_scaler = RobustScalerNP(clip=20.0).fit(y_train_raw)
    # Le clip de la cible est large : son rôle est d'éviter une valeur aberrante
    # qui ferait diverger l'entraînement, pas de censurer mars 2020.
    y_train = target_scaler.transform(y_train_raw)
    y_val = target_scaler.transform(cumulative_log_returns(close, val_origins, horizon))
    y_test = target_scaler.transform(cumulative_log_returns(close, test_origins, horizon))

    return SplitData(
        x_train=make_windows(scaled_features, train_origins, lookback),
        y_train=y_train,
        x_val=make_windows(scaled_features, val_origins, lookback),
        y_val=y_val,
        x_test=make_windows(scaled_features, test_origins, lookback),
        y_test=y_test,
        train_origin_idx=train_origins,
        val_origin_idx=val_origins,
        test_origin_idx=test_origins,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        train_end_idx=train_end_idx,
        val_end_idx=val_end_idx,
    )


def last_window(featured: pd.DataFrame, feature_columns: list[str], scaler: RobustScalerNP, lookback: int) -> np.ndarray:
    """Dernière fenêtre connue, pour prévoir les 20 séances suivantes."""
    raw = featured[feature_columns].to_numpy(dtype=float)[-lookback:]
    return scaler.transform(raw)[None, :, :]
