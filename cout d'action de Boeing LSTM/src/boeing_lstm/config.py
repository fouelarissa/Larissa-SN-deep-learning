"""Configuration du projet Boeing LSTM.

Les valeurs par défaut sont celles retenues après les essais décrits dans le
notebook : fenêtre de 60 séances, horizon direct de 20 séances, modèle compact
à deux couches LSTM. Elles restent modifiables sans toucher au code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    ticker: str = "BA"
    benchmark_ticker: str = "SPY"
    start_date: str = "2010-01-01"
    # Début de la fenêtre réellement utilisée pour entraîner les modèles.
    # Les données de 2010 servent aux analyses statistiques et au calcul
    # causal des indicateurs roulants, sans entrer dans l'apprentissage.
    model_start_date: str = "2016-01-01"


@dataclass(frozen=True)
class SequenceConfig:
    lookback: int = 60
    horizon: int = 20


@dataclass(frozen=True)
class ModelConfig:
    # Modèle volontairement compact : avec des rendements boursiers très
    # bruités et des fenêtres qui se recoupent, un gros réseau mémorise le
    # passé avant d'avoir appris quelque chose de transférable.
    hidden1: int = 32
    hidden2: int = 16
    head_hidden: int = 32
    dropout: float = 0.35
    attention: bool = True


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 90
    # Lots larges : les fenêtres se recouvrent massivement, un gradient bruité
    # par petits lots ne sert pas à grand-chose ici, et sur CPU le lot de 128
    # rend l'entraînement plusieurs fois plus rapide que le lot de 32.
    batch_size: int = 128
    learning_rate: float = 7e-4
    weight_decay: float = 5e-3
    huber_delta: float = 1.0
    gradient_clip: float = 1.0
    early_stopping_patience: int = 12
    seed: int = 42


DATA = DataConfig()
SEQUENCE = SequenceConfig()
MODEL = ModelConfig()
TRAIN = TrainConfig()
