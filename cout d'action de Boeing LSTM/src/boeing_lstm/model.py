"""Architecture retenue : encodeur LSTM empilé, pooling par attention,
tête directe qui produit les 20 rendements cumulés en une seule passe.

La prédiction directe évite la récursion sur 20 pas. En récursion, la séance
prédite deviendrait l'entrée de la suivante, avec des OHLCV reconstruits de
toutes pièces, et l'erreur s'accumulerait à chaque pas. Ici, le modèle voit
uniquement le passé réel et rend le vecteur complet à l'horizon demandé.
"""

from __future__ import annotations

import torch
from torch import nn


class BoeingLSTM(nn.Module):
    """Forme des tenseurs : entrée (batch, lookback, features),
    sortie (batch, horizon)."""

    def __init__(
        self,
        input_features: int,
        horizon: int = 20,
        hidden1: int = 64,
        hidden2: int = 32,
        head_hidden: int = 64,
        dropout: float = 0.25,
        attention: bool = True,
    ):
        super().__init__()
        self.horizon = int(horizon)
        self.attention_enabled = bool(attention)
        self.lstm1 = nn.LSTM(
            input_size=int(input_features),
            hidden_size=int(hidden1),
            num_layers=1,
            batch_first=True,
        )
        self.lstm2 = nn.LSTM(
            input_size=int(hidden1),
            hidden_size=int(hidden2),
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.attention = nn.Linear(int(hidden2), 1) if attention else None
        self.head = nn.Sequential(
            nn.Linear(int(hidden2), int(head_hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(head_hidden), int(horizon)),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        out, _ = self.lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)

        weights = None
        if self.attention_enabled and self.attention is not None:
            scores = self.attention(out).squeeze(-1)
            weights = torch.softmax(scores, dim=1)
            context = torch.sum(out * weights.unsqueeze(-1), dim=1)
        else:
            context = out[:, -1, :]

        prediction = self.head(self.dropout(context))
        if return_attention:
            return prediction, weights
        return prediction


def build_model(input_features: int, config: dict) -> BoeingLSTM:
    return BoeingLSTM(
        input_features=int(input_features),
        horizon=int(config.get("horizon", 20)),
        hidden1=int(config.get("hidden1", 64)),
        hidden2=int(config.get("hidden2", 32)),
        head_hidden=int(config.get("head_hidden", 64)),
        dropout=float(config.get("dropout", 0.25)),
        attention=bool(config.get("attention", True)),
    )


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
