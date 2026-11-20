"""Busca de topologias CNN (>5) para o CIFAR-10.

Cada topologia do catalogo em models.TOPOLOGIES e treinada por um orcamento
curto de epocas sobre uma subamostra de treino (para viabilizar CPU) e avaliada
pela acuracia de validacao. Os resultados sao gravados em results/search.csv e
servem para selecionar os dois melhores modelos (top-2) re-treinados em main.py.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from src.data import build_splits, make_loader
from src.models import TOPOLOGIES, count_params
from src.train import RESULTS_DIR, evaluate, set_seed, train_model

torch.set_num_threads(6)

SEED = 42
BATCH_SIZE = 128
SEARCH_EPOCHS = 8        # orcamento por candidato (CPU)
SEARCH_SUBSET = 10000    # subamostra de treino usada so na busca
PATIENCE = 3
LR = 1e-3


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    splits = build_splits(seed=SEED, val_fraction=0.1)

    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(splits["x_train"]), size=SEARCH_SUBSET, replace=False)
    x_sub, y_sub = splits["x_train"][sub], splits["y_train"][sub]

    val_loader = make_loader(splits["x_val"], splits["y_val"], BATCH_SIZE, False)

    rows = []
    for name, spec in TOPOLOGIES.items():
        set_seed(SEED)
        model = spec["build"]()
        n_params = count_params(model)
        train_loader = make_loader(
            x_sub, y_sub, BATCH_SIZE, shuffle=True,
            augment=spec["augment"], seed=SEED,
        )
        print(f"\n=== {name} ({n_params:,} params, augment={spec['augment']}) ===")
        info = train_model(
            model, train_loader, val_loader, device,
            epochs=SEARCH_EPOCHS, lr=LR, patience=PATIENCE, verbose=True,
        )
        rows.append({
            "model": name,
            "params": n_params,
            "augment": int(spec["augment"]),
            "best_val_acc": round(info["best_val_acc"], 4),
            "best_epoch": info["best_epoch"],
            "epochs_run": info["epochs_run"],
        })

    rows.sort(key=lambda r: r["best_val_acc"], reverse=True)
    write_csv(RESULTS_DIR / "search.csv", rows)

    print("\n=== Ranking por acuracia de validacao ===")
    for r in rows:
        print(f"  {r['model']:16s} val_acc={r['best_val_acc']:.4f} "
              f"params={r['params']:>9,d}")
    top2 = [r["model"] for r in rows[:2]]
    print(f"\nTop-2 selecionados: {top2}")
    print("Resultados em results/search.csv")


if __name__ == "__main__":
    main()
