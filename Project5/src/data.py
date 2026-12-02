"""Carregamento do CerraData v3 (Biome Cerrado Dataset) do INPE.

Dataset de uso e cobertura da terra do bioma Cerrado, gerado a partir do
satelite CBERS-4A (camera WPM). Os canais sao NIR+G+B (infravermelho proximo,
verde, azul) mapeados para R,G,B; a vegetacao aparece realcada no canal
vermelho. As imagens originais sao .tif 257x257 em modo RGBA (o canal alfa e
mascara de borda/no-data e e descartado).

Pipeline de dados (otimizado para pouca RAM):
- as 50.000 imagens rotuladas vem num zip (data/cerradata_archive.zip), com uma
  pasta por classe (10.000 imagens cada, perfeitamente balanceado);
- na primeira execucao lemos o zip em streaming: pre-alocamos um array uint8 em
  disco (np.memmap) e preenchemos imagem por imagem, sem acumular as 50k imagens
  numa lista na RAM. O cache usa uint8 e segue a resolução em
  data/cerradata_<resolucao>.npz (~2,46 GB para 128×128);
- os splits treino/validacao/teste sao estratificados por classe com seed 42
  (o CerraData nao traz particao oficial); mantemos as imagens em uint8 na RAM
  e a normalizacao por canal (float32) e feita por lote,
  dentro do Dataset, usando apenas as estatisticas do treino (sem vazamento e
  sem materializar uma copia float32 do dataset inteiro).

Referencia do dataset:
MIRANDA, M. S. et al. A High-Spatial Resolution Dataset and Few-shot Deep
Learning Benchmark for Image Classification. SIBGRAPI 2022, INPE.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

ARCHIVE = DATA_DIR / "cerradata_archive.zip"
EXTRACTED_DIR = DATA_DIR / "dataset_cerradov3"  # caso o usuario ja tenha extraido

# IMG_SIZE controla a resolucao do redimensionamento (257x257 -> IMG_SIZE).
# Default arrojado = 128 (maquina com GPU). Em CPU usamos 48 por memoria.
# Ajuste via variavel de ambiente: P5_IMG_SIZE=128 python -m src.data
IMG_SIZE = int(os.environ.get("P5_IMG_SIZE", "128"))
IN_CHANNELS = 3          # descartamos o canal alfa do RGBA
# o cache .npz segue a resolucao escolhida (nao mistura resolucoes):
CACHE = DATA_DIR / f"cerradata_{IMG_SIZE}.npz"

# ordem canonica das classes (indice = rotulo inteiro)
CLASS_NAMES = (
    "cultivated_area",
    "forest_formation",
    "non_forest_area",
    "savanna_formation",
    "water",
)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# rotulos legiveis para figuras/relatorio
CLASS_LABELS_PT = {
    "cultivated_area": "area cultivada",
    "forest_formation": "formacao florestal",
    "non_forest_area": "area nao-florestal",
    "savanna_formation": "formacao savanica",
    "water": "agua",
}


def _decode_image(raw: bytes) -> np.ndarray:
    """Le bytes de um .tif, descarta alfa, redimensiona e retorna (3,H,W) uint8.

    Guardamos em uint8 (0..255) no cache para economizar 4x de espaco/RAM frente
    a float32; a conversao para float e a normalizacao sao feitas por lote.
    """
    img = Image.open(io.BytesIO(raw)).convert("RGB")  # descarta alfa
    if img.size != (IMG_SIZE, IMG_SIZE):
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)             # (H,W,3)
    return np.transpose(arr, (2, 0, 1))               # (3,H,W)


def _check_counts(classes) -> None:
    counts = dict.fromkeys(CLASS_NAMES, 0)
    for cls in classes:
        counts[cls] += 1
    print(f"Imagens por classe: {counts}")
    expected = int(os.environ.get("P5_EXPECT_PER_CLASS", "0"))
    if expected and any(count != expected for count in counts.values()):
        raise ValueError(f"Esperadas {expected} imagens por classe no CerraData.")
    if min(counts.values()) < 10:
        raise ValueError("Cada classe precisa de ao menos 10 imagens para o split estratificado.")


def _build_cache_streaming(entries, total: int, temporary: Path) -> None:
    """Preenche um memmap uint8 em disco imagem por imagem (RAM constante).

    Em vez de acumular uma lista de 50k arrays (pico de varios GB), escrevemos
    cada imagem decodificada direto num np.memmap pre-alocado em disco. Ao final
    convertemos para o cache .npz (ainda uint8). Pico de RAM: uma imagem por vez.
    """
    print(f"Lendo CerraData em streaming (primeira execucao) ... {total} imagens")
    x_mm = np.memmap(temporary / "imagens.uint8", dtype=np.uint8, mode="w+",
                     shape=(total, IN_CHANNELS, IMG_SIZE, IMG_SIZE))
    labels = np.empty(total, dtype=np.int64)
    for i, (cls, raw) in enumerate(entries, start=1):
        x_mm[i - 1] = _decode_image(raw)
        labels[i - 1] = CLASS_TO_IDX[cls]
        if i in (1, total) or i % 1000 == 0:
            print(f"  {i}/{total} imagens processadas ({i / total:.0%})")
    x_mm.flush()
    print(f"Salvando cache {CACHE.name}: x={x_mm.shape} (uint8), y={labels.shape}")
    # np.savez le o memmap em blocos ao gravar; nao materializa copia float32
    pending_cache = temporary / CACHE.name
    np.savez(pending_cache, x=np.asarray(x_mm), y=labels)
    del x_mm
    pending_cache.replace(CACHE)


def _ensure_cache() -> None:
    if CACHE.exists():
        return
    with TemporaryDirectory(dir=DATA_DIR, prefix=f".cerradata_{IMG_SIZE}_") as directory:
        temporary = Path(directory)
        if not ARCHIVE.exists() and EXTRACTED_DIR.is_dir():
            files = [(cls, path) for cls in CLASS_NAMES
                     for path in sorted((EXTRACTED_DIR / cls).glob("*.tif"))]
            _check_counts(cls for cls, _ in files)
            entries = ((cls, path.read_bytes()) for cls, path in files)
            _build_cache_streaming(entries, len(files), temporary)
            return
        try:
            with zipfile.ZipFile(ARCHIVE) as zf:
                files = []
                for name in sorted(zf.namelist()):
                    path = PurePosixPath(name)
                    if path.suffix.lower() == ".tif" and path.parent.name in CLASS_TO_IDX:
                        files.append((path.parent.name, name))
                _check_counts(cls for cls, _ in files)
                entries = ((cls, zf.read(name)) for cls, name in files)
                _build_cache_streaming(entries, len(files), temporary)
        except (FileNotFoundError, zipfile.BadZipFile) as error:
            raise SystemExit(
                f"Não foi possível ler {ARCHIVE}: {error}. "
                "Obtenha o ZIP completo do CerraData rotulado no Kaggle."
            ) from error


def load_cerradata() -> tuple[np.ndarray, np.ndarray]:
    """Carrega as imagens uint8 e os rótulos do cache local para a RAM."""
    _ensure_cache()
    print(f"Carregando cache {CACHE.name} ...")
    with np.load(CACHE) as data:
        labels = data["y"]
        _check_counts(CLASS_NAMES[label] for label in labels)
        return data["x"], labels


def build_splits(seed: int = 42, val_fraction: float = 0.1,
                 test_fraction: float = 0.2):
    """Split estratificado treino/val/teste + estatisticas de normalizacao.

    O CerraData nao traz particao oficial, entao separamos de forma estratificada
    por classe (mesma proporcao em cada split) com seed fixa. O teste e reservado
    e nunca participa da selecao. As imagens ficam em uint8 na RAM;
    media/desvio por canal sao calculados apenas no treino, em escala
    [0,1] (float32), e aplicados por lote dentro do Dataset (ver make_loader).
    """
    x, y = load_cerradata()
    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    train_idx, val_idx, test_idx = [], [], []
    for c in range(NUM_CLASSES):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(n * test_fraction)
        n_val = int(n * val_fraction)
        test_idx.append(idx[:n_test])
        val_idx.append(idx[n_test:n_test + n_val])
        train_idx.append(idx[n_test + n_val:])
    train_idx = rng.permutation(np.concatenate(train_idx))
    val_idx = rng.permutation(np.concatenate(val_idx))
    test_idx = rng.permutation(np.concatenate(test_idx))

    # Materializa os splits em uint8 e libera o array original antes das estatísticas.
    x_train = np.ascontiguousarray(x[train_idx])
    x_val = np.ascontiguousarray(x[val_idx])
    x_test = np.ascontiguousarray(x[test_idx])
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    del x

    # estatisticas por canal calculadas so no treino, em [0,1], em blocos para
    # nao materializar uma copia float32 de todo o treino de uma vez (poupa RAM)
    print(f"Calculando normalização sobre {len(train_idx)} imagens de treino ...")
    mean, std = _channel_stats(x_train)

    return {
        "x_train": x_train, "y_train": y_train,
        "x_val": x_val, "y_val": y_val,
        "x_test": x_test, "y_test": y_test,
        "mean": mean, "std": std,
    }


def _channel_stats(x_uint8: np.ndarray, block: int = 256):
    """Media/desvio por canal em [0,1], processando em blocos (RAM baixa).

    Usa somas acumuladas (sum e sum of squares) por canal sobre blocos de
    imagens, convertendo apenas o bloco corrente para float64.
    """
    n = len(x_uint8)
    npix = n * IMG_SIZE * IMG_SIZE                      # pixels por canal
    s = np.zeros(IN_CHANNELS, dtype=np.float64)
    s2 = np.zeros(IN_CHANNELS, dtype=np.float64)
    for start in range(0, n, block):
        blk = x_uint8[start:start + block].astype(np.float64) / 255.0  # (b,3,H,W)
        s += blk.sum(axis=(0, 2, 3))
        s2 += (blk * blk).sum(axis=(0, 2, 3))
    mean = (s / npix)
    var = s2 / npix - mean * mean
    mean = mean.astype(np.float32).reshape(1, IN_CHANNELS, 1, 1)
    std = (np.sqrt(np.maximum(var, 0.0)).astype(np.float32) + 1e-7
           ).reshape(1, IN_CHANNELS, 1, 1)
    return mean, std


class CerraDataset(Dataset):
    """Dataset que normaliza por amostra (uint8 -> float32), com augmentation opcional.

    Mantemos as imagens em uint8 e so convertemos para float32 + normalizamos no
    __getitem__, de modo que apenas o lote corrente existe em float32. A
    augmentation (flip horizontal + crop com padding refletido) vale para imagens
    de satelite, que nao tem orientacao canonica forte, e e aplicada so no treino.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, mean: np.ndarray,
                 std: np.ndarray, augment: bool = False, pad: int = 4,
                 seed: int = 42):
        self.x = x  # uint8 (N,3,H,W)
        self.y = torch.from_numpy(np.ascontiguousarray(y)).long()
        # (3,1,1) para broadcasting por canal
        self.mean = torch.from_numpy(mean.reshape(IN_CHANNELS, 1, 1))
        self.std = torch.from_numpy(std.reshape(IN_CHANNELS, 1, 1))
        self.augment = augment
        self.pad = pad
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index):
        img = torch.from_numpy(np.ascontiguousarray(self.x[index])).float() / 255.0
        img = (img - self.mean) / self.std
        if self.augment:
            if self.rng.random() < 0.5:
                img = torch.flip(img, dims=[2])
            p = self.pad
            padded = torch.nn.functional.pad(
                img.unsqueeze(0), (p, p, p, p), mode="reflect"
            ).squeeze(0)
            top = int(self.rng.integers(0, 2 * p + 1))
            left = int(self.rng.integers(0, 2 * p + 1))
            img = padded[:, top:top + IMG_SIZE, left:left + IMG_SIZE]
        return img, self.y[index]


# estatisticas de normalizacao compartilhadas entre chamadas de make_loader
# (definidas por build_splits; make_loader recebe via parametro para evitar estado global)
def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                augment: bool = False, seed: int = 42,
                mean: np.ndarray | None = None, std: np.ndarray | None = None,
                pin_memory: bool = False):
    """Cria um DataLoader que normaliza por lote a partir de imagens uint8.

    mean/std devem vir de build_splits (estatisticas do treino). Se omitidos
    (compatibilidade), assume dados ja em [0,1] sem normalizacao.
    """
    if mean is None:
        mean = np.zeros(IN_CHANNELS, dtype=np.float32)
    if std is None:
        std = np.ones(IN_CHANNELS, dtype=np.float32)
    dataset = CerraDataset(x, y, mean, std, augment=augment, seed=seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)


if __name__ == "__main__":
    splits = build_splits()
    for key in ("x_train", "x_val", "x_test"):
        print(f"{key}: {splits[key].shape} dtype={splits[key].dtype}")
    for name, key in (("treino", "y_train"), ("val", "y_val"), ("teste", "y_test")):
        counts = np.bincount(splits[key], minlength=NUM_CLASSES)
        print(f"contagem {name}: {dict(zip(CLASS_NAMES, counts.tolist()))}")
    print(f"classes: {CLASS_NAMES}")
    print(f"mean por canal (NIR,G,B): {splits['mean'].ravel()}")
    print(f"std por canal:  {splits['std'].ravel()}")
