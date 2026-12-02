"""Busca de topologias CNN (>5) para o CerraData.

Cada topologia do catalogo em models.TOPOLOGIES e treinada por um orcamento
curto de epocas sobre uma subamostra de treino (para viabilizar CPU) e avaliada
pela acuracia de validacao. Os resultados sao gravados em results/search.csv e
servem para selecionar os dois melhores modelos (top-2) re-treinados em main.py.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import torch

from src.data import IMG_SIZE, build_splits, make_loader
from src.models import TOPOLOGIES, count_params
from src.train import RESULTS_DIR, select_device, set_seed, train_model, use_amp

# threads so afetam CPU; em GPU e ignorado. Default 6 (CPU folgada); ajustavel.
torch.set_num_threads(int(os.environ.get("P5_THREADS", "6")))

SEED = 42
BATCH_SIZE = int(os.environ.get("P5_BATCH", "128"))
# orcamento de busca: default arrojado (GPU). Em CPU, reduza via env.
SEARCH_EPOCHS = int(os.environ.get("P5_SEARCH_EPOCHS", "15"))
# subamostra de treino na busca; 0 ou vazio = usar treino completo (GPU).
SEARCH_SUBSET = int(os.environ.get("P5_SEARCH_SUBSET", "0"))
PATIENCE = int(os.environ.get("P5_SEARCH_PATIENCE", "4"))
LR = 1e-3


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_history(name: str, history: list[dict]) -> None:
    """Salva a curva de aprendizado (por epoca) de uma topologia da busca.

    Material didatico: permite plotar as curvas de TODAS as topologias avaliadas
    (nao so dos finalistas), evidenciando sub/sobreajuste e o efeito de cada
    componente arquitetural (BatchNorm, Dropout, augmentation) epoca a epoca.
    """
    if not history:
        return
    path = RESULTS_DIR / f"search_{name}_history.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    loader_options = {"pin_memory": device.type == "cuda"}
    print(f"Busca: {IMG_SIZE}×{IMG_SIZE} | lote {BATCH_SIZE} | até {SEARCH_EPOCHS} épocas "
          f"por modelo | precisão {'mista FP16' if use_amp(device) else 'FP32'}")

    splits = build_splits(seed=SEED, val_fraction=0.1)
    mean, std = splits["mean"], splits["std"]

    # SEARCH_SUBSET=0 (default GPU) -> usa o treino completo; >0 subamostra (CPU).
    if SEARCH_SUBSET and SEARCH_SUBSET < len(splits["x_train"]):
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(splits["x_train"]), size=SEARCH_SUBSET, replace=False)
        x_sub, y_sub = splits["x_train"][sub], splits["y_train"][sub]
        print(f"Busca em subamostra de {SEARCH_SUBSET} imagens.")
    else:
        x_sub, y_sub = splits["x_train"], splits["y_train"]
        print(f"Busca no treino completo ({len(x_sub)} imagens).")

    val_loader = make_loader(splits["x_val"], splits["y_val"], BATCH_SIZE, False,
                             mean=mean, std=std, **loader_options)

    rows = []
    for index, (name, spec) in enumerate(TOPOLOGIES.items(), start=1):
        set_seed(SEED)
        model = spec["build"]()
        n_params = count_params(model)
        train_loader = make_loader(
            x_sub, y_sub, BATCH_SIZE, shuffle=True,
            augment=spec["augment"], seed=SEED, mean=mean, std=std, **loader_options,
        )
        print(f"\n=== Busca {index}/{len(TOPOLOGIES)} · {name} "
              f"({n_params:,} parâmetros, augment={spec['augment']}) ===")
        info = train_model(
            model, train_loader, val_loader, device,
            epochs=SEARCH_EPOCHS, lr=LR, patience=PATIENCE, verbose=True,
        )
        write_history(name, info["history"])
        rows.append({
            "model": name,
            "params": n_params,
            "augment": int(spec["augment"]),
            "best_val_acc": round(info["best_val_acc"], 4),
            "best_epoch": info["best_epoch"],
            "epochs_run": info["epochs_run"],
            "image_size": IMG_SIZE,
            "train_samples": len(x_sub),
            "train_total": len(splits["y_train"]),
        })
        del model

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
