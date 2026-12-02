#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figuras complementares para o relatorio (didaticas, autocontidas).

Gera, SEM inventar dados:
- figures/dataset_amostras.png  : amostras REAIS do CerraData por classe
   (extraidas de results/error_examples.npz, que guarda patches reais 128x128
    NIR+G+B com rotulo verdadeiro conhecido). Honesto: sao casos de teste reais.
- figures/dataset_distribuicao.png : balanceamento das classes e dos splits
   (metadados conhecidos: 10.000/classe; split estratificado 70/10/20).
- figures/arquiteturas.png      : diagrama esquematico CNN (convolucional) vs
   MLP (densa), ilustrando o vies indutivo.
- figures/eficiencia.png        : acuracia por milhao de parametros (teste).

Requer matplotlib, numpy. Usa results/ e, se presente, o cache do dataset.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

CLASSES = ("cultivated_area", "forest_formation", "non_forest_area",
           "savanna_formation", "water")
CLASSES_PT = ("area cultivada", "formacao florestal", "area nao-florestal",
              "formacao savanica", "agua")


def read_csv(name):
    p = RESULTS / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------
def fig_amostras():
    """Amostras reais do dataset por classe, lidas direto do zip do CerraData.

    Le alguns .tif de cada classe do data/cerradata_archive.zip (sem reprocessar
    as 50k imagens), monta um mosaico k por classe. Imagens reais, honestas.
    """
    import io
    import zipfile
    import glob
    from PIL import Image

    # 1) tenta o cache .npz (mais rapido), se existir
    caches = sorted(glob.glob(str(ROOT / "data" / "cerradata_*.npz")))
    archive = ROOT / "data" / "cerradata_archive.zip"

    k = 3  # amostras por classe
    picks = {c: [] for c in range(len(CLASSES))}

    if caches:
        data = np.load(caches[-1], mmap_mode="r")
        x, y = data["x"], np.asarray(data["y"])
        rng = np.random.default_rng(42)
        for c in range(len(CLASSES)):
            idx = np.where(y == c)[0]
            for j in rng.choice(idx, size=min(k, len(idx)), replace=False):
                picks[c].append(np.transpose(np.asarray(x[j]), (1, 2, 0)))
    elif archive.exists():
        # le direto do zip: primeiros k .tif de cada pasta de classe
        name_to_idx = {n: i for i, n in enumerate(CLASSES)}
        with zipfile.ZipFile(archive) as zf:
            tifs = [n for n in zf.namelist() if n.lower().endswith(".tif")]
            got = {c: 0 for c in range(len(CLASSES))}
            for n in sorted(tifs):
                parts = n.split("/")
                if len(parts) < 2:
                    continue
                cls = parts[-2]
                c = name_to_idx.get(cls)
                if c is None or got[c] >= k:
                    continue
                img = Image.open(io.BytesIO(zf.read(n))).convert("RGB")
                img = img.resize((128, 128), Image.BILINEAR)
                picks[c].append(np.asarray(img, dtype=np.uint8))
                got[c] += 1
                if all(got[cc] >= k for cc in range(len(CLASSES))):
                    break
    else:
        print("sem cache nem zip do dataset; amostras NAO geradas (honesto).")
        return

    fig, axes = plt.subplots(len(CLASSES), k, figsize=(k * 2.2, len(CLASSES) * 2.3))
    for c in range(len(CLASSES)):
        for j in range(k):
            ax = axes[c, j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < len(picks[c]):
                ax.imshow(picks[c][j])
            if j == 0:
                ax.set_ylabel(CLASSES_PT[c], fontsize=9, rotation=90,
                              va="center", labelpad=10)
    fig.suptitle("Amostras reais do CerraData por classe (NIR+G+B): a vegetacao "
                 "aparece avermelhada", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "dataset_amostras.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("dataset_amostras.png OK (dados reais)")


def fig_distribuicao():
    """Balanceamento das classes e tamanho dos splits (metadados conhecidos)."""
    total_por_classe = 10000
    # split estratificado 70/10/20 por classe
    tr, va, te = 7000, 1000, 2000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    # painel 1: total por classe
    a1.bar(CLASSES_PT, [total_por_classe] * len(CLASSES), color="seagreen")
    a1.set_ylabel("imagens")
    a1.set_title("Dataset balanceado: 10.000 imagens por classe (50.000 total)")
    a1.tick_params(axis="x", rotation=30, labelsize=8)
    for i in range(len(CLASSES)):
        a1.text(i, total_por_classe + 150, "10k", ha="center", fontsize=8)
    # painel 2: splits por classe (empilhado)
    x = np.arange(len(CLASSES))
    a2.bar(x, [tr] * 5, label="treino (70%)", color="#2E8B64")
    a2.bar(x, [va] * 5, bottom=[tr] * 5, label="validacao (10%)", color="#E8A13A")
    a2.bar(x, [te] * 5, bottom=[tr + va] * 5, label="teste (20%)", color="#B5452F")
    a2.set_xticks(x); a2.set_xticklabels(CLASSES_PT, rotation=30, fontsize=8)
    a2.set_ylabel("imagens"); a2.set_title("Particao estratificada por classe (seed 42)")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "dataset_distribuicao.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("dataset_distribuicao.png OK")


def fig_arquiteturas():
    """Diagrama esquematico CNN vs MLP."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6))
    for ax in (a1, a2):
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def bloco(ax, x, w, cor, rotulo, h=50, y=25):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=cor, edgecolor="black",
                               linewidth=1))
        ax.text(x + w / 2, y + h / 2, rotulo, ha="center", va="center",
                fontsize=8, color="white", weight="bold")

    def seta(ax, x):
        ax.add_patch(FancyArrow(x, 50, 4, 0, width=0.8, head_width=4,
                                head_length=2, facecolor="gray", edgecolor="none"))

    # CNN
    a1.set_title("CNN: preserva a estrutura espacial (convolucoes locais + pooling)",
                 fontsize=10, loc="left")
    bloco(a1, 2, 12, "#145A43", "imagem\n3x128x128", h=60, y=20)
    seta(a1, 15)
    bloco(a1, 20, 13, "#2E8B64", "conv+pool\n(32)", h=50, y=25)
    seta(a1, 34)
    bloco(a1, 39, 13, "#2E8B64", "conv+pool\n(64)", h=42, y=29)
    seta(a1, 53)
    bloco(a1, 58, 13, "#2E8B64", "conv+pool\n(128)", h=34, y=33)
    seta(a1, 72)
    bloco(a1, 77, 10, "#E8A13A", "FC", h=26, y=37)
    seta(a1, 88)
    bloco(a1, 90, 8, "#B5452F", "5\nclasses", h=26, y=37)

    # MLP
    a2.set_title("MLP: achata a imagem e descarta a estrutura espacial",
                 fontsize=10, loc="left")
    bloco(a2, 2, 12, "#145A43", "imagem\n3x128x128", h=60, y=20)
    seta(a2, 15)
    bloco(a2, 20, 16, "#6B665C", "vetor achatado\n49.152", h=50, y=25)
    seta(a2, 37)
    bloco(a2, 42, 12, "#E8A13A", "densa\n1024", h=44, y=28)
    seta(a2, 55)
    bloco(a2, 60, 12, "#E8A13A", "densa\n512-256", h=38, y=31)
    seta(a2, 73)
    bloco(a2, 78, 8, "#B5452F", "5\nclasses", h=28, y=36)
    a2.text(28, 12, "ao achatar, pixels vizinhos e distantes viram entradas "
            "igualmente independentes", fontsize=7.5, color="#B5452F", style="italic")

    fig.tight_layout()
    fig.savefig(FIG / "arquiteturas.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("arquiteturas.png OK")


def fig_eficiencia():
    """Acuracia por milhao de parametros (teste)."""
    rows = read_csv("test_results.csv")
    if not rows:
        print("sem test_results.csv; pulando eficiencia")
        return
    nomes = [r["model"] for r in rows]
    eff = [float(r["acc_per_Mparams"]) for r in rows]
    cores = ["#B5452F" if n == "mlp" else "#2E8B64" for n in nomes]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(nomes, eff, color=cores)
    for i, v in enumerate(eff):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("acuracia por milhao de parametros")
    ax.set_title("Eficiencia parametrica: CNN (verde) vs MLP (vermelho)")
    fig.tight_layout()
    fig.savefig(FIG / "eficiencia.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("eficiencia.png OK")


def main():
    fig_amostras()
    fig_distribuicao()
    fig_arquiteturas()
    fig_eficiencia()
    print("Figuras extra geradas em figures/.")


if __name__ == "__main__":
    main()
