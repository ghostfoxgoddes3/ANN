"""Carregamento do CIFAR-10 sem dependencia de torchvision.

O arquivo oficial (binario, versao Python) e baixado e cacheado em data/.
As imagens sao retornadas como tensores float32 em [0, 1] no formato
(N, 3, 32, 32). As estatisticas de normalizacao sao calculadas apenas no
conjunto de treino e aplicadas a validacao e teste.
"""

from __future__ import annotations

import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
ARCHIVE = "cifar-10-python.tar.gz"
EXTRACT_DIR = "cifar-10-batches-py"

TRAIN_BATCHES = [f"data_batch_{i}" for i in range(1, 6)]
TEST_BATCH = "test_batch"

CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def _download() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / ARCHIVE
    if not archive.exists():
        print(f"Baixando {ARCHIVE} ...")
        urllib.request.urlretrieve(URL, archive)
    extract_root = DATA_DIR / EXTRACT_DIR
    if not extract_root.exists():
        print("Extraindo CIFAR-10 ...")
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(DATA_DIR)
    return extract_root


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as fh:
        entry = pickle.load(fh, encoding="bytes")
    images = entry[b"data"].astype(np.float32) / 255.0  # (N, 3072)
    images = images.reshape(-1, 3, 32, 32)
    labels = np.array(entry[b"labels"], dtype=np.int64)
    return images, labels


def load_cifar10() -> dict[str, np.ndarray]:
    """Retorna dict com train/test images (N,3,32,32) e labels."""
    root = _download()
    xs, ys = [], []
    for name in TRAIN_BATCHES:
        x, y = _load_batch(root / name)
        xs.append(x)
        ys.append(y)
    x_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    x_test, y_test = _load_batch(root / TEST_BATCH)
    return {
        "train_images": x_train,
        "train_labels": y_train,
        "test_images": x_test,
        "test_labels": y_test,
    }


def _normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def build_splits(seed: int = 42, val_fraction: float = 0.1):
    """Separa treino em treino/validacao e normaliza com estatisticas do treino.

    A normalizacao usa media/desvio por canal, calculados apenas no subconjunto
    de treino (sem vazamento de validacao/teste).
    """
    data = load_cifar10()
    rng = np.random.default_rng(seed)

    n = len(data["train_images"])
    perm = rng.permutation(n)
    n_val = int(n * val_fraction)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    x_train = data["train_images"][train_idx]
    x_val = data["train_images"][val_idx]
    x_test = data["test_images"]

    # media/desvio por canal, so no treino -> shape (1,3,1,1)
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-7

    return {
        "x_train": _normalize(x_train, mean, std),
        "y_train": data["train_labels"][train_idx],
        "x_val": _normalize(x_val, mean, std),
        "y_val": data["train_labels"][val_idx],
        "x_test": _normalize(x_test, mean, std),
        "y_test": data["test_labels"],
        "mean": mean,
        "std": std,
    }


class AugmentedDataset(TensorDataset):
    """TensorDataset com augmentation leve (flip horizontal + crop com padding).

    Aplicada apenas no treino. As transformacoes sao feitas em tensores ja
    normalizados; o padding usa reflexao para nao introduzir bordas artificiais.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, pad: int = 4,
                 seed: int = 42):
        super().__init__(x, y)
        self.pad = pad
        self.rng = np.random.default_rng(seed)

    def __getitem__(self, index):
        img, label = self.tensors[0][index], self.tensors[1][index]
        # flip horizontal com prob 0.5
        if self.rng.random() < 0.5:
            img = torch.flip(img, dims=[2])
        # random crop 32x32 a partir de imagem com padding refletido
        p = self.pad
        padded = torch.nn.functional.pad(
            img.unsqueeze(0), (p, p, p, p), mode="reflect"
        ).squeeze(0)
        top = int(self.rng.integers(0, 2 * p + 1))
        left = int(self.rng.integers(0, 2 * p + 1))
        img = padded[:, top:top + 32, left:left + 32]
        return img, label


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                augment: bool = False, seed: int = 42):
    xt = torch.from_numpy(np.ascontiguousarray(x)).float()
    yt = torch.from_numpy(np.ascontiguousarray(y)).long()
    if augment:
        dataset = AugmentedDataset(xt, yt, seed=seed)
    else:
        dataset = TensorDataset(xt, yt)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    splits = build_splits()
    for key in ("x_train", "x_val", "x_test"):
        print(f"{key}: {splits[key].shape}")
    print(f"classes: {CLASS_NAMES}")
    print(f"mean por canal: {splits['mean'].ravel()}")
    print(f"std por canal:  {splits['std'].ravel()}")
