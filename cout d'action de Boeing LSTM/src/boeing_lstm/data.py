"""Téléchargement et nettoyage des données Yahoo Finance via yfinance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# yfinance n'est importé qu'au moment du téléchargement (voir download_ohlcv).
# L'importer ici rendrait la lecture d'un CSV local impossible sans yfinance,
# alors que l'application Streamlit ne sert que le CSV déjà sauvegardé.
yf = None


OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance peut renvoyer des colonnes multi-index selon la version."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]) for col in df.columns]
    return df


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Met les prix en forme exploitable, sans inventer de séances absentes."""
    df = _flatten_columns(df.copy())
    missing = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans les données téléchargées : {missing}")

    df = df[OHLCV_COLUMNS]
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    for col in OHLCV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Une séance sans OHLC fiable est retirée. Les week-ends et jours fériés
    # ne sont pas dans l'index : la série reste une série de séances, pas un
    # calendrier civil continu.
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df["Volume"] = df["Volume"].fillna(0).clip(lower=0)
    return df


def download_ohlcv(
    ticker: str = "BA",
    start_date: str = "2010-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Télécharge l'historique journalier. `auto_adjust=False` conserve
    à la fois le Close coté et l'Adj Close corrigé des dividendes."""
    global yf
    if yf is None:
        try:
            import yfinance as yf_module
        except ImportError as erreur:
            raise ImportError(
                "yfinance est requis pour télécharger les données Yahoo Finance "
                "(pip install yfinance). La lecture d'un CSV local n'en a pas besoin."
            ) from erreur
        yf = yf_module
    raw = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw is None or len(raw) == 0:
        raise RuntimeError(f"Aucune donnée reçue pour {ticker} via Yahoo Finance.")
    return clean_ohlcv(raw)


def save_ohlcv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="Date")
    return path


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return clean_ohlcv(df)
