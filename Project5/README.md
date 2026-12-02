# Projeto 5 — Redes Convolucionais vs. MLP (CerraData / INPE)

Fecho do portfólio com redes convolucionais (CNN). Classificação de uso e
cobertura da terra no bioma **Cerrado** a partir do dataset **CerraData v3**
(INPE, satélite CBERS-4A; 5 classes, canais NIR+G+B, imagens redimensionadas
para 48×48). O eixo do projeto é a pergunta que motiva a existência das CNNs:
**quanto vale o viés indutivo da convolução?** O trabalho avalia mais de cinco
topologias de CNN, seleciona as duas melhores por validação, calcula suas
matrizes de confusão e as compara com uma **MLP** de referência em **acurácia**
e **número de parâmetros** — quantificando o trade-off entre desempenho e custo
paramétrico que dá sentido à convolução em imagens.

Conecta-se ao fio metodológico do portfólio (P1→P4): dados, partição e critério
de seleção pesam tanto quanto a arquitetura. Aqui a "ablação" é arquitetural —
profundidade, BatchNorm, Dropout e data augmentation.

> **Execução:** o projeto foi desenvolvido numa máquina só-CPU com RAM limitada
> (cortes temporários: 48×48, busca em subamostra, finalistas leves). A
> **execução final, completa e arrojada, é feita em máquina com GPU** — veja
> **`EXECUCAO_GPU.md`** para o passo a passo (resolução 128, treino completo,
> top-2 real incluindo `cnn_wide_bn`, 40 épocas). O código é parametrizado por
> variáveis de ambiente com defaults voltados a GPU; não é preciso editar código.
> Decisões e limitações registradas no `ROADMAP.md` (seções 11–13) e em
> `../PRINCIPIOS.md`.

## Estrutura

```
Project5/
├── src/
│   ├── data.py        # CerraData: leitura do zip, resize 48, cache .npz, splits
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
`P5_FINAL_EPOCHS`, ...) — ver `EXECUCAO_GPU.md`. Em CPU com pouca RAM, reduza-os
(ex.: `P5_IMG_SIZE=48 P5_SEARCH_SUBSET=8000 P5_FINAL_EPOCHS=5`).

> O dataset CerraData não é baixado automaticamente (Kaggle exige autenticação):
> coloque o zip rotulado em `data/cerradata_archive.zip`. Ver `ROADMAP.md`, seção 4.

## Resultados da busca — baseline CPU (48×48)

Ranking da busca na execução de desenvolvimento (CPU, resolução 48×48,
subamostra). **É um baseline** — a execução final na GPU (resolução 128, treino
completo) deve alterar os números; os resultados abaixo ficam em
`results/_cpu_48px/`.

| Modelo | Parâmetros | Acurácia (val., 48px) |
|--------|-----------:|----------------------:|
| **cnn_wide_bn** | 3.508.037 | **0,939** |
| **cnn_shallow** | 2.426.405 | 0,930 |
| cnn_bn | 1.469.093 | 0,929 |
| cnn_medium | 1.468.197 | 0,928 |
| cnn_dropout | 1.468.197 | 0,924 |
| cnn_bn_dropout | 1.469.093 | 0,921 |
| cnn_deep | 878.629 | 0,916 |
| cnn_augment | 1.469.093 | 0,909 |

Na GPU, o top-2 real (incluindo `cnn_wide_bn`) é re-treinado no conjunto
completo; os resultados de **teste** (acurácia, parâmetros, eficiência, matrizes
de confusão, CNN vs MLP) vão para `results/` e o relatório (`report/main.pdf`).

## Convenções

- Semente fixa (`SEED = 42`); seleção pelo conjunto de validação; teste reservado.
- Otimizador Adam (`lr=1e-3`), `CrossEntropyLoss`, early stopping por acurácia de validação.

## Crédito do dataset

MIRANDA, M. S. et al. *A High-Spatial Resolution Dataset and Few-shot Deep
Learning Benchmark for Image Classification.* SIBGRAPI 2022, INPE.
