"""Figuras analiticas do Projeto 5.

Gera, a partir dos CSVs em results/:
- figures/search_val_acc.png     : acuracia de validacao por topologia (busca);
- figures/curves_top2.png        : curvas de treino/val dos dois melhores;
- figures/params_vs_acc.png      : acuracia x numero de parametros (CNN vs MLP);
- figures/confusion_<modelo>.png : mapas de calor das matrizes de confusao top-2;
- figures/per_class_accuracy.png : acuracia por classe dos top-2.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data import CLASS_NAMES
from src.train import RESULTS_DIR

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"


def read_rows(name: str) -> list[dict]:
    with (RESULTS_DIR / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def top2_names() -> list[str]:
    rows = read_rows("search.csv")
    rows.sort(key=lambda r: float(r["best_val_acc"]), reverse=True)
    return [rows[0]["model"], rows[1]["model"]]


def plot_search() -> None:
    rows = read_rows("search.csv")
    rows.sort(key=lambda r: float(r["best_val_acc"]))
    names = [r["model"] for r in rows]
    accs = [float(r["best_val_acc"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, accs, color="steelblue")
    for i, a in enumerate(accs):
        ax.text(a + 0.005, i, f"{a:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Acuracia de validacao")
    ax.set_title("Busca de topologias CNN (CIFAR-10)")
    ax.set_xlim(0, max(accs) * 1.15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "search_val_acc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_curves(top2: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, top2):
        hist = read_rows(f"{name}_history.csv")
        ep = [int(r["epoch"]) for r in hist]
        ax.plot(ep, [float(r["train_acc"]) for r in hist], label="treino")
        ax.plot(ep, [float(r["val_acc"]) for r in hist], label="validacao")
        ax.set_title(name)
        ax.set_xlabel("epoca")
        ax.set_ylabel("acuracia")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Curvas de aprendizagem dos dois melhores modelos")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "curves_top2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_params_vs_acc() -> None:
    rows = read_rows("test_results.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        params = int(r["params"])
        acc = float(r["test_acc"])
        is_mlp = r["model"] == "mlp"
        ax.scatter(params, acc, s=90,
                   color="firebrick" if is_mlp else "steelblue",
                   zorder=3)
        ax.annotate(r["model"], (params, acc),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Numero de parametros (escala log)")
    ax.set_ylabel("Acuracia de teste")
    ax.set_title("Acuracia x parametros: CNN (azul) vs MLP (vermelho)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "params_vs_acc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _read_confusion(name: str) -> np.ndarray:
    rows = read_rows(f"confusion_{name}.csv")
    mat = []
    for r in rows:
        mat.append([int(r[c]) for c in CLASS_NAMES])
    return np.array(mat)


def plot_confusions(top2: list[str]) -> None:
    for name in top2:
        cm = _read_confusion(name)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8)
        ax.set_xlabel("predito")
        ax.set_ylabel("verdadeiro")
        ax.set_title(f"Matriz de confusao normalizada — {name}")
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                v = cm_norm[i, j]
                if v >= 0.01:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color="white" if v > 0.5 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"confusion_{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_per_class(top2: list[str]) -> None:
    rows = read_rows("per_class_accuracy.csv")
    data = {name: {} for name in top2}
    for r in rows:
        if r["model"] in data:
            data[r["model"]][r["class"]] = float(r["accuracy"])
    x = np.arange(len(CLASS_NAMES))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, name in enumerate(top2):
        vals = [data[name].get(c, 0.0) for c in CLASS_NAMES]
        ax.bar(x + (k - 0.5) * width, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("acuracia por classe")
    ax.set_title("Acuracia por classe dos dois melhores modelos")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    top2 = top2_names()
    plot_search()
    plot_curves(top2)
    plot_params_vs_acc()
    plot_confusions(top2)
    plot_per_class(top2)
    print(f"Figuras geradas em figures/ (top-2: {top2})")


if __name__ == "__main__":
    main()
