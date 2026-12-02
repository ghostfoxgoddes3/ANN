"""Treinamento e avaliacao para o Projeto 5 (CNN vs MLP no CerraData).

Classificacao multiclasse com CrossEntropyLoss e otimizador Adam. A selecao de
modelos usa a acuracia de validacao, com parada antecipada. O conjunto de teste
e reservado para a avaliacao final.
"""

from __future__ import annotations

import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device() -> torch.device:
    mode = os.environ.get("P5_DEVICE", "auto")
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError("P5_DEVICE deve ser auto, cuda ou cpu.")
    if mode == "cpu" or (mode == "auto" and not torch.cuda.is_available()):
        print("Dispositivo: CPU")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA indisponível neste terminal. Verifique nvidia-smi e o PyTorch com CUDA."
        )

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"Dispositivo: {props.name} ({device}, {props.total_memory / 2**30:.1f} GiB) "
          f"| PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    return device


def use_amp(device: torch.device) -> bool:
    return device.type == "cuda" and os.environ.get("P5_AMP", "1") == "1"


def input_memory_format(model: nn.Module, device: torch.device) -> torch.memory_format:
    if use_amp(device) and any(isinstance(layer, nn.Conv2d) for layer in model.modules()):
        return torch.channels_last
    return torch.preserve_format


def batch_progress(label: str, batch: int, total: int, started: float,
                   last_update: float) -> float:
    now = monotonic()
    if batch in (1, total) or now - last_update >= 15:
        elapsed = now - started
        remaining = elapsed / batch * (total - batch)
        print(f"  {label} | lote {batch}/{total} ({batch / total:.0%}) "
              f"| {elapsed:.0f}s decorridos | ETA {remaining:.0f}s", flush=True)
        return now
    return last_update


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, max_batches: int | None = None,
             memory_format: torch.memory_format = torch.preserve_format) -> tuple[float, float]:
    """Retorna (loss media, acuracia) no conjunto fornecido.

    max_batches limita o numero de lotes avaliados (amostragem) para acelerar o
    monitoramento da metrica de treino sem percorrer todo o conjunto.
    """
    device = torch.device(device)
    amp = use_amp(device)
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    tot_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    n = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device, non_blocking=True, memory_format=memory_format)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
            tot_loss += criterion(logits, y)
        correct += (logits.argmax(1) == y).sum()
        n += y.size(0)
    return tot_loss.item() / n, correct.item() / n


@torch.no_grad()
def predict(model: nn.Module, loader, device, progress: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Retorna (y_true, y_pred) concatenados sobre o loader."""
    device = torch.device(device)
    amp = use_amp(device)
    memory_format = input_memory_format(model, device)
    model.to(device=device, memory_format=memory_format)
    model.eval()
    trues, preds = [], []
    started = last_update = monotonic()
    for batch, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True, memory_format=memory_format)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.numpy())
        if progress:
            last_update = batch_progress(progress, batch, len(loader), started, last_update)
    return np.concatenate(trues), np.concatenate(preds)


def train_model(model: nn.Module, train_loader, val_loader, device,
                epochs: int, lr: float = 1e-3, patience: int = 6,
                verbose: bool = True):
    """Treina com Adam e early stopping pela acuracia de validacao."""
    device = torch.device(device)
    memory_format = input_memory_format(model, device)
    model.to(device=device, memory_format=memory_format)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    amp = use_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_acc = -1.0
    best_state = None
    best_epoch = -1
    history = []
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        started = last_update = monotonic()
        label = f"Época {epoch}/{epochs} · treino"
        for batch, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True, memory_format=memory_format)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if verbose:
                last_update = batch_progress(label, batch, len(train_loader), started, last_update)

        tr_loss, tr_acc = evaluate(model, train_loader, device, max_batches=20,
                                   memory_format=memory_format)
        va_loss, va_acc = evaluate(model, val_loader, device, memory_format=memory_format)
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc,
        })
        if verbose:
            print(f"  Época {epoch}/{epochs} concluída em {monotonic() - started:.1f}s "
                  f"| acurácia treino {tr_acc:.4f} | acurácia val {va_acc:.4f} "
                  f"| perda val {va_loss:.3f}", flush=True)

        if va_acc > best_acc + 1e-4:
            best_acc = va_acc
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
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
