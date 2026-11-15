"""
Figuras analíticas adicionais para o relatório.

Complementa explore.py com material no nível de detalhe do relatório de
referência: efeito de cada fator de hiperparâmetro sobre a loss de validação,
distribuição das probabilidades previstas por classe real (confiabilidade do
classificador) e as curvas de treino das duas partições lado a lado.

Todas as figuras são derivadas de artefatos já salvos em results/ (buscas,
históricos e modelos), sem retreinar nada.

Uso:
    python -m src.analysis
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.model import RainClassifier
from src.train import apply_scaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

SPLITS = ("chronological", "random")
PT = {"chronological": "Cronológica", "random": "Aleatória"}

# Fatores variados na busca e rótulos legíveis.
FACTORS = [
    ("cell", "Célula recorrente"),
    ("hidden_size", "Tamanho do estado oculto"),
    ("num_layers", "Número de camadas"),
]


def hyperparameter_effects() -> None:
    """Para cada partição, mostra o efeito marginal de cada fator na val_loss.

    Como o grid é fatorial (LSTM/GRU x {32,64} x {1,2}), cada nível de um fator
    aparece em várias configurações. Resumimos por média e desvio da melhor
    loss de validação observada em cada nível.
    """
    fig, axes = plt.subplots(len(SPLITS), len(FACTORS),
                             figsize=(13, 7), squeeze=False)

    for i, split in enumerate(SPLITS):
        df = pd.read_csv(RESULTS_DIR / f"search_{split}.csv")
        for j, (col, label) in enumerate(FACTORS):
            ax = axes[i][j]
            levels = sorted(df[col].unique(), key=lambda v: str(v))
            means, stds, xs = [], [], []
            for k, lvl in enumerate(levels):
                vals = df.loc[df[col] == lvl, "best_val_loss"].to_numpy()
                means.append(vals.mean())
                stds.append(vals.std())
                xs.append(k)
                ax.scatter([k] * len(vals), vals, color="black",
                           s=18, zorder=3)
            ax.errorbar(xs, means, yerr=stds, fmt="o-", color="#4c72b0",
                        capsize=4, zorder=2)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(l) for l in levels])
            ax.set_title(f"{PT[split]} — {label}", fontsize=10)
            if j == 0:
                ax.set_ylabel("Melhor loss de validação")
            ax.grid(alpha=0.3)

    fig.suptitle("Efeito marginal de cada fator na loss de validação "
                 "(pontos: configurações; barra: média ± desvio)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "hyperparameter_effects.png", dpi=200,
                bbox_inches="tight")
    plt.close()


def _load_model(split, input_size):
    ckpt = torch.load(RESULTS_DIR / f"model_{split}.pt",
                      map_location="cpu", weights_only=False)
    model = RainClassifier(
        input_size=input_size,
        cell=ckpt["config"]["cell"],
        hidden_size=ckpt["config"]["hidden_size"],
        num_layers=ckpt["config"]["num_layers"],
        dropout=ckpt["config"].get("dropout", 0.0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _test_probs(split):
    data = np.load(DATA_DIR / "windows.npz", allow_pickle=True)
    idx = np.load(RESULTS_DIR / f"split_{split}.npz")
    x_test = data["x"][idx["test"]]
    y_test = data["y"][idx["test"]]
    model, ckpt = _load_model(split, x_test.shape[-1])
    x_s = apply_scaler(x_test, ckpt["mean"], ckpt["std"])
    with torch.no_grad():
        logits = model(torch.tensor(x_s, dtype=torch.float32)).numpy()
    probs = 1 / (1 + np.exp(-logits))
    return y_test, probs


def probability_distributions() -> None:
    """Distribuição das probabilidades previstas separadas por classe real.

    Um classificador bem calibrado concentra os exemplos 'sem chuva' perto de
    0 e os 'chuva' perto de 1. A sobreposição das duas distribuições em torno
    do limiar 0,5 explica os erros da matriz de confusão.
    """
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(12, 4.5), squeeze=False)
    bins = np.linspace(0, 1, 31)

    for j, split in enumerate(SPLITS):
        y, probs = _test_probs(split)
        ax = axes[0][j]
        ax.hist(probs[y == 0], bins=bins, alpha=0.6, color="#4c72b0",
                label="Real: sem chuva", density=True)
        ax.hist(probs[y == 1], bins=bins, alpha=0.6, color="#c44e52",
                label="Real: chuva", density=True)
        ax.axvline(0.5, ls="--", color="gray", lw=1, label="Limiar 0,5")
        ax.set_title(f"{PT[split]}")
        ax.set_xlabel("Probabilidade prevista de chuva")
        if j == 0:
            ax.set_ylabel("Densidade")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Distribuição das probabilidades previstas no teste, "
                 "por classe real", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGURES_DIR / "probability_distributions.png", dpi=200,
                bbox_inches="tight")
    plt.close()


def training_curves_comparison() -> None:
    """Curvas de loss e F1 das duas partições no mesmo par de eixos.

    Evidencia a diferença de dinâmica: a partição aleatória continua
    reduzindo a loss por dezenas de épocas (porque 'revisita' padrões já
    vistos), enquanto a cronológica satura cedo e com loss mais alta.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"chronological": "#4c72b0", "random": "#dd8452"}

    for split in SPLITS:
        h = pd.read_csv(RESULTS_DIR / f"history_{split}.csv")
        axes[0].plot(h["epoch"], h["val_loss"], color=colors[split],
                     label=f"{PT[split]} (val.)")
        axes[0].plot(h["epoch"], h["train_loss"], color=colors[split],
                     ls="--", alpha=0.6, label=f"{PT[split]} (treino)")
        axes[1].plot(h["epoch"], h["val_f1"], color=colors[split],
                     label=f"{PT[split]} (val.)")

    axes[0].set_title("Loss (BCE) por época")
    axes[0].set_xlabel("Época"); axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].set_title("F1 de validação por época")
    axes[1].set_xlabel("Época"); axes[1].set_ylabel("F1")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    fig.suptitle("Dinâmica de treino: cronológica vs. aleatória", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGURES_DIR / "training_curves_comparison.png", dpi=200,
                bbox_inches="tight")
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hyperparameter_effects()
    probability_distributions()
    training_curves_comparison()
    print("Figuras analíticas salvas em figures/.")


if __name__ == "__main__":
    main()
