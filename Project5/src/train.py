"""Treinamento e avaliacao para o Projeto 5 (CNN vs MLP no CerraData).

Classificacao multiclasse com CrossEntropyLoss e otimizador Adam. A selecao de
modelos usa a acuracia de validacao, com parada antecipada. O conjunto de teste
e reservado para a avaliacao final.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, max_batches: int | None = None) -> tuple[float, float]:
    """Retorna (loss media, acuracia) no conjunto fornecido.

    max_batches limita o numero de lotes avaliados (amostragem) para acelerar o
    monitoramento da metrica de treino sem percorrer todo o conjunto.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    tot_loss = 0.0
    correct = 0
    n = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        tot_loss += criterion(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return tot_loss / n, correct / n


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Retorna (y_true, y_pred) concatenados sobre o loader."""
    model.eval()
    trues, preds = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def train_model(model: nn.Module, train_loader, val_loader, device,
                epochs: int, lr: float = 1e-3, patience: int = 6,
                verbose: bool = True):
    """Treina com Adam e early stopping pela acuracia de validacao."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    best_epoch = -1
    history = []
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        tr_loss, tr_acc = evaluate(model, train_loader, device, max_batches=20)
        va_loss, va_acc = evaluate(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc,
        })
        if verbose:
            print(f"  epoca {epoch:02d} | train acc {tr_acc:.4f} "
                  f"| val acc {va_acc:.4f} (loss {va_loss:.3f})")

        if va_acc > best_acc + 1e-4:
            best_acc = va_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"  early stopping na epoca {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "history": history,
    }
