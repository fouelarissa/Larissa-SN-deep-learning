"""Télécharge BA et SPY depuis Yahoo Finance, avec une trace de provenance."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yfinance as yf

from boeing_lstm.data import download_ohlcv, save_ohlcv


def download_with_retry(ticker: str, attempts: int = 4) -> object:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return download_ohlcv(ticker=ticker, start_date="2010-01-01")
        except Exception as exc:  # Yahoo Finance coupe parfois la connexion DNS
            last_error = exc
            print(f"{ticker}, tentative {attempt}/{attempts} : {exc}")
            time.sleep(3)
    raise RuntimeError(f"Téléchargement impossible pour {ticker} après {attempts} tentatives.") from last_error


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    provenance = {
        "source": "Yahoo Finance, via yfinance",
        "yfinance_version": yf.__version__,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
        "failures": {},
    }
    for name, ticker in [("BA", "BA"), ("SPY", "SPY")]:
        try:
            df = download_with_retry(ticker)
        except Exception as exc:
            provenance["failures"][name] = str(exc)
            print(provenance["failures"][name])
            continue
        path = save_ohlcv(df, raw_dir / f"{name}_daily_yahoo.csv")
        provenance["files"][name] = {
            "ticker": ticker,
            "path": str(path.relative_to(ROOT)),
            "rows": int(len(df)),
            "first_date": str(df.index.min().date()),
            "last_date": str(df.index.max().date()),
            "last_close": float(df["Close"].iloc[-1]),
        }
        print(name, provenance["files"][name])

    if "BA" not in provenance["files"]:
        raise SystemExit("BA est indispensable : le projet s'arrête sans ce fichier.")

    meta_path = raw_dir / "download_metadata.json"
    meta_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Metadata:", meta_path)


if __name__ == "__main__":
    main()
