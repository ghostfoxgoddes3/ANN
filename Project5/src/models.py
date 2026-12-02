"""Modelos do Projeto 5: CNNs parametrizaveis e MLP de comparacao.

A fabrica build_cnn monta uma CNN a partir de uma lista de canais por bloco
convolucional, com opcoes de BatchNorm e Dropout. Cada bloco e
Conv3x3 -> (BatchNorm) -> ReLU -> Conv3x3 -> (BatchNorm) -> ReLU -> MaxPool.
A classificacao final e um cabecalho totalmente conectado.

A MLP achata a imagem (IN_CHANNELS*IMG_SIZE*IMG_SIZE) e aplica camadas densas,
servindo de linha de base sem vies convolucional para a comparacao exigida pelo
enunciado. Como IMG_SIZE e configuravel (128 por padrao e 48 no baseline CPU; ver
EXECUCAO_GPU.md), a entrada da MLP cresce com a resolucao, acentuando o contraste
de eficiencia parametrica CNN vs MLP no CerraData.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# fonte unica de verdade para dimensoes/classes vem de data.py
from src.data import IMG_SIZE, IN_CHANNELS, NUM_CLASSES

FLAT_DIM = IN_CHANNELS * IMG_SIZE * IMG_SIZE  # depende de IMG_SIZE (ex.: 3*128*128)


class ConvBlock(nn.Module):
    """Dois conv 3x3 seguidos de pooling, com BatchNorm/Dropout opcionais."""

    def __init__(self, in_ch: int, out_ch: int, batchnorm: bool, dropout: float):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, 3, padding=1)]
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNN(nn.Module):
    """CNN parametrizavel por lista de canais, BatchNorm e Dropout."""

    def __init__(self, channels: tuple[int, ...], batchnorm: bool = False,
                 dropout: float = 0.0, fc_dim: int = 256):
        super().__init__()
        self.channels = tuple(channels)
        self.batchnorm = batchnorm
        self.dropout = dropout

        blocks: list[nn.Module] = []
        in_ch = IN_CHANNELS
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch, batchnorm, dropout))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)

        # cada bloco reduz a resolucao pela metade (MaxPool2d(2))
        reduced = IMG_SIZE // (2 ** len(channels))
        flat = channels[-1] * reduced * reduced

        head: list[nn.Module] = [nn.Flatten(), nn.Linear(flat, fc_dim),
                                 nn.ReLU(inplace=True)]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(fc_dim, NUM_CLASSES))
        self.classifier = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class MLP(nn.Module):
    """MLP densa sobre a imagem achatada (linha de base sem convolucao)."""

    def __init__(self, hidden: tuple[int, ...] = (1024, 512, 256),
                 dropout: float = 0.0):
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = [nn.Flatten()]
        prev = FLAT_DIM
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Catalogo de topologias avaliadas na busca (>5, conforme o enunciado).
# Cada entrada e (nome, construtor, usa_augmentation).
# ---------------------------------------------------------------------------

def _build(channels, batchnorm=False, dropout=0.0):
    return lambda: CNN(channels, batchnorm=batchnorm, dropout=dropout)


TOPOLOGIES: dict[str, dict] = {
    "cnn_shallow":     {"build": _build((32, 64)),                               "augment": False},
    "cnn_medium":      {"build": _build((32, 64, 128)),                          "augment": False},
    "cnn_deep":        {"build": _build((32, 64, 128, 128)),                     "augment": False},
    "cnn_bn":          {"build": _build((32, 64, 128), batchnorm=True),          "augment": False},
    "cnn_dropout":     {"build": _build((32, 64, 128), dropout=0.25),            "augment": False},
    "cnn_bn_dropout":  {"build": _build((32, 64, 128), batchnorm=True, dropout=0.25), "augment": False},
    "cnn_wide_bn":     {"build": _build((64, 128, 256), batchnorm=True),         "augment": False},
    "cnn_augment":     {"build": _build((32, 64, 128), batchnorm=True, dropout=0.25), "augment": True},
}

MLP_BUILD = lambda: MLP((1024, 512, 256), dropout=0.25)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    x = torch.randn(2, IN_CHANNELS, IMG_SIZE, IMG_SIZE)
    for name, spec in TOPOLOGIES.items():
        model = spec["build"]()
        out = model(x)
        print(f"{name:16s} params={count_params(model):>9,d}  out={tuple(out.shape)}")
    mlp = MLP_BUILD()
    print(f"{'mlp':16s} params={count_params(mlp):>9,d}  out={tuple(mlp(x).shape)}")
