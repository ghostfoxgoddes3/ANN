"""Avaliacao final no conjunto de teste (Projeto 5).

Carrega os modelos finais (top-2 CNN + MLP), avalia no teste reservado e produz:
- results/test_results.csv: acuracia e numero de parametros por modelo;
- results/confusion_<modelo>.csv: matriz de confusao dos dois melhores;
- results/per_class_accuracy.csv: acuracia por classe dos dois melhores;
- results/top2_agreement.csv: concordancia/discordancia entre os top-2.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data import CLASS_NAMES, build_splits, make_loader
from src.models import MLP_BUILD, TOPOLOGIES, count_params
from src.train import RESULTS_DIR, predict, select_device, set_seed

torch.set_num_threads(int(os.environ.get("P5_THREADS", "6")))

SEED = 42
BATCH_SIZE = int(os.environ.get("P5_BATCH", "256"))


def read_top2() -> list[str]:
    with (RESULTS_DIR / "search.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: float(r["best_val_acc"]), reverse=True)
    return [rows[0]["model"], rows[1]["model"]]


def load_model(name: str):
    if name == "mlp":
        model = MLP_BUILD()
    else:
        model = TOPOLOGIES[name]["build"]()
    ckpt = torch.load(RESULTS_DIR / f"{name}.pt", map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_confusion(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    path = RESULTS_DIR / f"confusion_{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\pred", *CLASS_NAMES])
        for i, row in enumerate(cm):
            writer.writerow([CLASS_NAMES[i], *row.tolist()])


def main() -> None:
    device = select_device()
    set_seed(SEED)

    splits = build_splits(seed=SEED, val_fraction=0.1)
    test_loader = make_loader(splits["x_test"], splits["y_test"], BATCH_SIZE, False,
                              mean=splits["mean"], std=splits["std"],
                              pin_memory=device.type == "cuda")

    top2 = read_top2()
    names = [*top2, "mlp"]

    results = []
    preds_by_model = {}
    for index, name in enumerate(names, start=1):
        model = load_model(name)
        y_true, y_pred = predict(model, test_loader, device,
                                 progress=f"Teste {index}/{len(names)} · {name}")
        preds_by_model[name] = (y_true, y_pred)
        acc = float((y_true == y_pred).mean())
        n_params = count_params(model)
        results.append({
            "model": name,
            "params": n_params,
            "test_acc": round(acc, 4),
            # eficiencia parametrica: acuracia por milhao de parametros. Torna
            # explicito o trade-off CNN vs MLP exigido pelo enunciado (uma CNN
            # atinge acuracia maior com ordens de magnitude menos parametros).
            "acc_per_Mparams": round(acc / (n_params / 1e6), 4),
        })
        print(f"{name:16s} test_acc={acc:.4f} params={n_params:>9,d} "
              f"acc/Mparams={acc / (n_params / 1e6):.3f}")
        del model

    write_csv(RESULTS_DIR / "test_results.csv", results)

    # matrizes de confusao e metricas por classe apenas dos top-2
    per_class_rows = []
    for name in top2:
        y_true, y_pred = preds_by_model[name]
        save_confusion(name, y_true, y_pred)
        # precision/recall/F1 por classe: mostram ONDE cada modelo erra (valor
        # didatico — "aprender com os erros"), complementando a confusao.
        prec, rec, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=range(len(CLASS_NAMES)), zero_division=0,
        )
        for c, cname in enumerate(CLASS_NAMES):
            mask = y_true == c
            acc_c = float((y_pred[mask] == c).mean()) if mask.any() else 0.0
            per_class_rows.append({
                "model": name, "class": cname,
                "support": int(support[c]),
                "accuracy": round(acc_c, 4),
                "precision": round(float(prec[c]), 4),
                "recall": round(float(rec[c]), 4),
                "f1": round(float(f1[c]), 4),
            })
    write_csv(RESULTS_DIR / "per_class_accuracy.csv", per_class_rows)

    # concordancia entre os top-2
    (yt_a, yp_a), (_, yp_b) = preds_by_model[top2[0]], preds_by_model[top2[1]]
    both_right = ((yp_a == yt_a) & (yp_b == yt_a)).mean()
    only_a = ((yp_a == yt_a) & (yp_b != yt_a)).mean()
    only_b = ((yp_a != yt_a) & (yp_b == yt_a)).mean()
    both_wrong = ((yp_a != yt_a) & (yp_b != yt_a)).mean()
    agree = (yp_a == yp_b).mean()
    write_csv(RESULTS_DIR / "top2_agreement.csv", [{
        "model_a": top2[0], "model_b": top2[1],
        "both_correct": round(float(both_right), 4),
        "only_a_correct": round(float(only_a), 4),
        "only_b_correct": round(float(only_b), 4),
        "both_wrong": round(float(both_wrong), 4),
        "prediction_agreement": round(float(agree), 4),
    }])

    # exemplos de erro do melhor modelo (top-1), para inspecao visual qualitativa
    # (item didatico: "aprender com os erros" olhando as imagens de satelite que
    # o modelo confundiu). Salvamos ate 16 patches de teste mal classificados.
    best = top2[0]
    y_true_b, y_pred_b = preds_by_model[best]
    wrong = np.where(y_true_b != y_pred_b)[0]
    rng = np.random.default_rng(SEED)
    sel = rng.choice(wrong, size=min(16, len(wrong)), replace=False) if len(wrong) else np.array([], dtype=int)
    np.savez(
        RESULTS_DIR / "error_examples.npz",
        images=splits["x_test"][sel],
        y_true=y_true_b[sel], y_pred=y_pred_b[sel],
        model=np.array(best),
    )
    print(f"Exemplos de erro salvos: {len(sel)} patches ({best}).")

    print("\nAvaliacao concluida. Tabelas em results/.")


if __name__ == "__main__":
    main()
