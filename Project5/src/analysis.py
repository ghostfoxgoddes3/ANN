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
    ax.barh(names, accs, color="#2E8B64")
    for i, a in enumerate(accs):
        ax.text(a + 0.005, i, f"{a:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Acuracia de validacao")
    ax.set_title("Busca de topologias CNN (CerraData)")
    ax.set_xlim(0, max(accs) * 1.15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "search_val_acc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_curves(top2: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, top2):
        hist = read_rows(f"{name}_history.csv")
        ep = [int(r["epoch"]) for r in hist]
        ax.plot(ep, [float(r["train_acc"]) for r in hist], label="treino",
                color="#2E8B64", linewidth=2)
        ax.plot(ep, [float(r["val_acc"]) for r in hist], label="validacao",
                color="#B5452F", linewidth=2)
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
                   color="#B5452F" if is_mlp else "#2E8B64",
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
        im = ax.imshow(cm_norm, cmap="YlOrRd", vmin=0, vmax=1)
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
        ax.bar(x + (k - 0.5) * width, vals, width, label=name,
               color=["#2E8B64", "#C47A3C"][k % 2])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("acuracia por classe")
    ax.set_title("Acuracia por classe dos dois melhores modelos")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_search_curves() -> None:
    """Curvas de aprendizado de TODAS as topologias avaliadas na busca.

    Usa os results/search_<nome>_history.csv gravados pela busca. Material
    didatico: evidencia sub/sobreajuste e o efeito de cada componente
    arquitetural epoca a epoca, nao so o numero final de val_acc.
    """
    hist_files = sorted(RESULTS_DIR.glob("search_*_history.csv"))
    if not hist_files:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for hf in hist_files:
        name = hf.stem.replace("search_", "").replace("_history", "")
        rows = read_rows(hf.name)
        ep = [int(r["epoch"]) for r in rows]
        ax.plot(ep, [float(r["val_acc"]) for r in rows], marker="o",
                markersize=3, label=name)
    ax.set_xlabel("epoca")
    ax.set_ylabel("acuracia de validacao")
    ax.set_title("Curvas de validacao na busca (todas as topologias)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "search_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_examples() -> None:
    """Grade de patches de teste mal classificados pelo melhor modelo.

    Le results/error_examples.npz. As imagens sao NIR+G+B (uint8); exibimos como
    estao (a vegetacao aparece realcada no canal vermelho — ver Secao de dados).
    """
    path = RESULTS_DIR / "error_examples.npz"
    if not path.exists():
        return
    data = np.load(path, allow_pickle=True)
    imgs, yt, yp = data["images"], data["y_true"], data["y_pred"]
    model = str(data["model"])
    k = len(imgs)
    if k == 0:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.axis("off")
        ax.text(0.5, 0.5, f"{model}: nenhum erro observado no conjunto de teste",
                ha="center", va="center")
        fig.savefig(FIG_DIR / "error_examples.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        return
    cols = 4
    rows_n = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.2, rows_n * 2.4))
    axes = np.array(axes).reshape(-1)
    for i in range(len(axes)):
        ax = axes[i]
        ax.axis("off")
        if i < k:
            img = np.transpose(imgs[i], (1, 2, 0))  # (H,W,3) uint8
            ax.imshow(img)
            ax.set_title(f"V:{CLASS_NAMES[yt[i]]}\nP:{CLASS_NAMES[yp[i]]}",
                         fontsize=7, color="firebrick")
    fig.suptitle(f"Erros do melhor modelo ({model}) — V=verdadeiro, P=predito")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    top2 = top2_names()
    plot_search()
    plot_search_curves()
    plot_curves(top2)
    plot_params_vs_acc()
    plot_confusions(top2)
    plot_per_class(top2)
    plot_error_examples()
    print(f"Figuras geradas em figures/ (top-2: {top2})")


if __name__ == "__main__":
    main()
