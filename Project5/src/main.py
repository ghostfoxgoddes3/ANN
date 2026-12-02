"""Re-treino dos modelos finais do Projeto 5.

Le o ranking de results/search.csv, seleciona os dois melhores CNNs (top-2) e
os re-treina no conjunto de treino completo, com um orcamento maior de epocas.
Treina tambem a MLP de comparacao. Salva checkpoints (.pt), historicos (.csv) e
uma tabela final_models.csv com acuracia de validacao e numero de parametros.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import torch

from src.data import build_splits, make_loader
from src.models import MLP_BUILD, TOPOLOGIES, count_params
from src.train import RESULTS_DIR, evaluate, set_seed, train_model

torch.set_num_threads(int(os.environ.get("P5_THREADS", "6")))

SEED = 42
BATCH_SIZE = int(os.environ.get("P5_BATCH", "128"))
# orcamento de re-treino: default arrojado (GPU). Em CPU, reduza via env.
FINAL_EPOCHS = int(os.environ.get("P5_FINAL_EPOCHS", "40"))
PATIENCE = int(os.environ.get("P5_FINAL_PATIENCE", "8"))
LR = 1e-3


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_top2() -> list[str]:
    """Dois melhores da busca (por acuracia de validacao), lidos de search.csv.

    Na maquina com GPU, todos os modelos sao viaveis no re-treino, entao usamos
    o top-2 real da busca. (Numa execucao anterior so-CPU, cnn_wide_bn foi
    substituido por restricao computacional — ver historico no ROADMAP; na GPU
    isso nao se aplica.)
    """
    path = RESULTS_DIR / "search.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: float(r["best_val_acc"]), reverse=True)
    return [rows[0]["model"], rows[1]["model"]]


def train_one(name: str, build, augment: bool, loaders, device) -> dict:
    train_loader, val_loader = loaders
    set_seed(SEED)
    model = build()
    n_params = count_params(model)
    print(f"\n=== Re-treino {name} ({n_params:,} params, augment={augment}) ===")
    info = train_model(
        model, train_loader, val_loader, device,
        epochs=FINAL_EPOCHS, lr=LR, patience=PATIENCE, verbose=True,
    )
    torch.save({
        "state_dict": model.state_dict(),
        "model_name": name,
    }, RESULTS_DIR / f"{name}.pt")
    write_csv(RESULTS_DIR / f"{name}_history.csv", info["history"])
    return {
        "model": name,
        "params": n_params,
        "best_val_acc": round(info["best_val_acc"], 4),
        "best_epoch": info["best_epoch"],
        "epochs_run": info["epochs_run"],
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    splits = build_splits(seed=SEED, val_fraction=0.1)
    mean, std = splits["mean"], splits["std"]
    val_loader = make_loader(splits["x_val"], splits["y_val"], BATCH_SIZE, False,
                             mean=mean, std=std)

    top2 = read_top2()
    print(f"Top-2 da busca: {top2}")

    final_rows = []

    # dois melhores CNNs
    for name in top2:
        spec = TOPOLOGIES[name]
        train_loader = make_loader(
            splits["x_train"], splits["y_train"], BATCH_SIZE,
            shuffle=True, augment=spec["augment"], seed=SEED, mean=mean, std=std,
        )
        final_rows.append(
            train_one(name, spec["build"], spec["augment"],
                      (train_loader, val_loader), device)
        )

    # MLP de comparacao (sem augmentation)
    train_loader = make_loader(
        splits["x_train"], splits["y_train"], BATCH_SIZE, shuffle=True,
        mean=mean, std=std,
    )
    final_rows.append(
        train_one("mlp", MLP_BUILD, False, (train_loader, val_loader), device)
    )

    write_csv(RESULTS_DIR / "final_models.csv", final_rows)
    print("\nModelos finais salvos em results/.")
    for r in final_rows:
        print(f"  {r['model']:16s} val_acc={r['best_val_acc']:.4f} "
              f"params={r['params']:>9,d}")


if __name__ == "__main__":
    main()
