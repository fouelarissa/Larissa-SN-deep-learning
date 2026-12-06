"""Boucle d'entraînement PyTorch, sans état caché transporté entre séquences.

Les fenêtres sont des échantillons indépendants une fois construites : on peut
donc les mélanger dans l'entraînement. La validation et le test, eux, restent
dans l'ordre du temps et ne servent jamais à ajuster les paramètres.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(np.asarray(x), dtype=torch.float32),
        torch.tensor(np.asarray(y), dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=bool(shuffle))


@torch.no_grad()
def predict_array(model: nn.Module, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    loader = make_loader(x, np.zeros((len(x), model.horizon), dtype=np.float32), batch_size, False)
    preds = []
    for xb, _ in loader:
        preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_one_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    model_config: dict,
    train_config: dict,
    seed: int | None = None,
) -> tuple[nn.Module, dict]:
    """Entraîne avec Huber, AdamW et clipping.

    Avec un bloc de validation, le meilleur modèle est restauré en fin
    d'entraînement. Sans validation, le nombre d'époques est tenu pour fixe :
    c'est le protocole de réentraînement final, une fois l'architecture choisie.
    """
    seed = int(train_config.get("seed", 42) if seed is None else seed)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(input_features=x_train.shape[2], config=model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 1e-3)),
        weight_decay=float(train_config.get("weight_decay", 1e-3)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )
    loss_fn = nn.HuberLoss(delta=float(train_config.get("huber_delta", 1.0)))
    clip = float(train_config.get("gradient_clip", 1.0))
    patience = int(train_config.get("early_stopping_patience", 12))
    max_epochs = int(train_config.get("epochs", 90))

    train_loader = make_loader(
        x_train, y_train, int(train_config.get("batch_size", 32)), shuffle=True
    )
    has_val = x_val is not None and y_val is not None
    if has_val:
        val_x = torch.tensor(np.asarray(x_val), dtype=torch.float32).to(device)
        val_y = torch.tensor(np.asarray(y_val), dtype=torch.float32).to(device)
    else:
        val_x = val_y = None

    history = {"train_loss": [], "val_loss": [], "learning_rate": []}
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        if has_val:
            with torch.no_grad():
                val_pred = model(val_x)
                val_loss = float(loss_fn(val_pred, val_y).detach().cpu())
            scheduler.step(val_loss)
        else:
            val_loss = float(np.mean(train_losses))

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(val_loss)
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))

        if not has_val:
            best_val = val_loss
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_epoch = epoch
        elif val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    history.update(
        {
            "best_epoch": int(best_epoch),
            "epochs_run": int(len(history["train_loss"])),
            "best_val_loss": float(best_val),
            "device": str(device),
            "seed": int(seed),
        }
    )
    return model, history
