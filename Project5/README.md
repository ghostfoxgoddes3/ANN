# Projeto 5 — Redes Convolucionais vs. MLP (CerraData / INPE)

Fecho do portfólio com redes convolucionais (CNN). Classificação de uso e
cobertura de terra no bioma **Cerrado** a partir do dataset **CerraData v3**
(INPE, satélite CBERS-4A; 5 classes, canais NIR+G+B, imagens redimensionadas
para 128×128). O eixo do projeto é a pergunta que motiva a existência das CNNs:
**quanto vale o viés indutivo da convolução?** O trabalho avalia mais de cinco
topologias de CNN, seleciona as duas melhores por validação, calcula suas
matrizes de confusão e as compara com uma **MLP** de referência em **acurácia**
e **número de parâmetros** — quantificando o trade-off entre desempenho e custo
paramétrico que dá sentido à convolução em imagens.

Conecta-se ao fio metodológico do portfólio (P1→P4): dados, partição e critério
de seleção pesam tanto quanto a arquitetura. Aqui a "ablação" é arquitetural —
profundidade, BatchNorm, Dropout e data augmentation.

> **Execução:** o treino foi feito em **GPU (NVIDIA RTX 4050)**, com resolução
> **128×128** e **treino completo** (35.000 imagens) tanto na busca quanto no
> re-treino — sem reduções. O código é parametrizado por variáveis de ambiente
> (`P5_IMG_SIZE`, `P5_FINAL_EPOCHS`, ...), podendo rodar também em hardware mais
> modesto; ver `EXECUCAO_GPU.md`. Não é preciso editar código.

## Estrutura

```
Project5/
├── src/
│   ├── data.py        # CerraData: leitura do zip, resize 128, cache .npz, splits
│   ├── models.py      # CNNs parametrizáveis (>5 topologias) + MLP de comparação
│   ├── train.py       # set_seed, train_model (early stopping), evaluate
│   ├── search.py      # busca das topologias (val acc) -> results/search.csv
│   ├── main.py        # re-treino dos top-2 CNN + MLP -> checkpoints e históricos
│   ├── evaluate.py    # teste: acurácia, matrizes de confusão, métricas por classe, CNN vs MLP
│   └── analysis.py    # figuras: busca, curvas, params×acc, confusão, erros
├── figures/           # figuras do relatório
├── report/            # relatório LaTeX (main.tex) + PDF
├── results/           # CSVs de resultados (search, final, teste, confusão...)
├── gerar_relatorio.py # gera report/main.tex + results_macros.tex a partir dos CSVs
└── requirements.txt
```

Dados brutos (`data/`), cache `.npz` e checkpoints `.pt` não são versionados;
são regenerados ao rodar o código.

## Como executar

**Execução final (GPU):** siga **`EXECUCAO_GPU.md`** — versão completa (resolução
128, busca no treino completo, top-2 real, 40 épocas). Resumo:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch com CUDA; ver pytorch.org

python -m src.data        # resize 128 (default), cache, shapes
python -m src.search      # 8 topologias, treino completo -> results/search.csv
python -m src.main        # re-treina o top-2 real da busca + MLP
python -m src.evaluate    # teste: confusão top-2, métricas por classe, CNN vs MLP
python -m src.analysis    # figuras
python gerar_relatorio.py # monta report/main.tex
```

Parâmetros são ajustáveis por variáveis de ambiente (`P5_IMG_SIZE`, `P5_BATCH`,
`P5_FINAL_EPOCHS`, ...) — ver `EXECUCAO_GPU.md`.

> O dataset CerraData não é baixado automaticamente (Kaggle exige autenticação):
> coloque o zip rotulado em `data/cerradata_archive.zip`.
> Repositório/Kaggle: `kaggle.com/datasets/cerranet/biome-cerrado-dataset-cerradata`.

## Resultados

Treino em GPU (RTX 4050), resolução 128×128, treino completo. Ranking da busca
(acurácia de validação):

| Modelo | Parâmetros | Acurácia (val.) |
|--------|-----------:|----------------:|
| **cnn_deep** | 2.680.869 | **0,9584** |
| **cnn_medium** | 8.677.157 | 0,9578 |
| cnn_dropout | 8.677.157 | 0,9552 |
| cnn_wide_bn | 17.925.957 | 0,9546 |
| cnn_bn | 8.678.053 | 0,9530 |
| cnn_shallow | 16.844.325 | 0,9496 |
| cnn_augment | 8.678.053 | 0,9486 |
| cnn_bn_dropout | 8.678.053 | 0,9358 |

Teste reservado — CNN vs MLP:

| Modelo | Parâmetros | Acurácia (teste) | Acc/milhão params |
|--------|-----------:|-----------------:|------------------:|
| cnn_medium | 8.677.157 | **0,9635** | 0,111 |
| cnn_deep | 2.680.869 | 0,9571 | 0,357 |
| mlp | 50.990.085 | 0,7560 | 0,0148 |

A melhor CNN supera a MLP em ~20 pontos de acurácia usando ~19× menos
parâmetros. Detalhes, figuras e discussão no relatório (`report/main.pdf`).

## Convenções

- Semente fixa (`SEED = 42`); seleção pelo conjunto de validação; teste reservado.
- Otimizador Adam (`lr=1e-3`), `CrossEntropyLoss`, early stopping por acurácia de validação.

## Crédito do dataset

MIRANDA, M. S. et al. *A High-Spatial Resolution Dataset and Few-shot Deep
Learning Benchmark for Image Classification.* SIBGRAPI 2022, INPE.
