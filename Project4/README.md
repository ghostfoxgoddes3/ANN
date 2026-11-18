# Projeto 4 — Classificação de Chuva em Série Temporal (LSTM / GRU)

Projeto final do portfólio e introdução às redes recorrentes. Classificação
binária de séries temporais meteorológicas: dada uma janela de observações
horárias recentes, o modelo recorrente prevê se **vai chover nas próximas
K horas**. Os dados vêm da estação automática A701 (São Paulo – Mirante) do
INMET, enriquecidos com o índice **ONI** (El Niño / La Niña) como variável
exógena.

Fechando o fio metodológico do portfólio, o eixo central aqui é a honestidade da
avaliação: comparar duas estratégias de partição — **cronológica** (honesta) e
**aleatória** (com vazamento temporal) — para medir quanto o vazamento infla o
desempenho aparente. É a mesma lição do Projeto 1 sobre o peso da partição,
agora levada ao caso em que a ordem dos dados não pode ser ignorada.

## Estrutura

```
Project4/
├── src/
│   ├── data.py          # download INMET + ONI, features e janelas rotuladas
│   ├── split_data.py    # partição cronológica (com embargo) e aleatória
│   ├── model.py         # RainClassifier (LSTM ou GRU selecionável)
│   ├── train.py         # laço de treino, scaler só-treino, early stopping
│   ├── search.py        # busca de hiperparâmetros por loss de validação
│   ├── main.py          # treino final + curvas de aprendizagem
│   ├── evaluate.py      # métricas no teste + matriz de confusão + comparação
│   ├── explore.py       # figuras de contexto climático (ONI) e vazamento
│   ├── analysis.py      # efeito dos hiperparâmetros, probabilidades, curvas
│   └── report_macros.py # gera os números do relatório a partir dos CSVs
├── figures/         # curvas, matrizes de confusão e figuras de clima
├── report/          # relatório LaTeX (main.tex) e PDF compilado
└── requirements.txt # dependências Python
```

Os dados brutos (cache do INMET/ONI em `data/`), as janelas (`.npz`) e os
checkpoints (`.pt`) são regenerados ao rodar o código e não são versionados.

## Como executar

O pipeline deve ser rodado na ordem abaixo, pois cada etapa consome os
artefatos da anterior. A partir da pasta `Project4`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) dados: baixa INMET (2022-2024) + ONI e monta as janelas rotuladas
python -m src.data

# 2) partições cronológica e aleatória
python -m src.split_data

# 3) busca de hiperparâmetros (LSTM/GRU, tamanho oculto, camadas)
python -m src.search            # ou: python -m src.search chronological

# 4) treino final dos modelos selecionados + curvas
python -m src.main

# 5) avaliação no teste e comparação entre partições
python -m src.evaluate

# 6) figuras de exploração (clima/El Niño e vazamento temporal)
python -m src.explore

# 7) figuras analíticas (hiperparâmetros, probabilidades, curvas)
python -m src.analysis

# 8) números do relatório e compilação
python -m src.report_macros
cd report && latexmk -pdf main.tex
```

Os dados do INMET e o índice ONI são baixados automaticamente na primeira
execução e cacheados em `data/raw/` (formato Parquet, via `pyarrow`).

## Decisões de projeto

- **Tarefa:** classificação binária "chove ≥ 0,2 mm nas próximas 6 h?", a
  partir de uma janela de 24 h.
- **Variáveis (13):** 8 meteorológicas + 4 cíclicas (hora/dia do ano) + ONI.
- **Desbalanceamento:** ~17 % de classe positiva, tratado com `pos_weight` na
  `BCEWithLogitsLoss`; avaliação por F1 e AUC além da acurácia.
- **Partição cronológica:** blocos contíguos 70/15/15 com *embargo* entre eles
  para evitar sobreposição de janelas na fronteira.
- **Partição aleatória:** mantida apenas como experimento didático, para
  quantificar o vazamento temporal.
- **Reprodutibilidade:** `SEED = 42`; padronização ajustada só no treino.

## Contexto climático

O período 2022–2024 inclui o El Niño forte de 2023–2024. O índice ONI entra
como variável de contexto e embasa a discussão ecológico-social do relatório: a
não estacionariedade da série (regimes de chuva que se deslocam com o clima) é
justamente o que torna a avaliação cronológica mais difícil — e mais honesta —
que a aleatória.

O relatório amplia essa leitura para o risco sistêmico: a floresta amazônica
aproxima-se de limiares críticos (*tipping points*), com possível transição
abrupta de regime de umidade que alimenta as chuvas do Centro-Sul, mudanças
apenas parcialmente reversíveis após um *overshoot*. A discussão ancora-se em
Flores et al. (Nature, 2024) sobre transições críticas na Amazônia e em
trabalhos sobre reversibilidade de *overshoot* climático.
