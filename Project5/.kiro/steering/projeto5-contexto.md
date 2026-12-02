---
inclusion: always
---

# Projeto 5 (RNA/UNIFESP) — Contexto de trabalho

## O que é

Projeto 5 da disciplina de Redes Neurais Artificiais: comparação **CNN vs MLP**
em classificação de imagens. O enunciado (`instructions.md`) pede: dataset de
imagens, **>5 topologias** de CNN, **matriz de confusão dos 2 melhores**,
análise da **diferença entre o top-2**, e uma **MLP** comparada à CNN em
**acurácia e número de parâmetros**.

## Decisão de originalidade (ver `ROADMAP.md`)

Em vez de CIFAR-10, usa o **CerraData v3** (INPE) — imagens de satélite CBERS-4A
do bioma **Cerrado**, **5 classes** de uso/cobertura da terra (`cultivated_area`,
`forest_formation`, `non_forest_area`, `savanna_formation`, `water`), 50.000
imagens balanceadas, canais **NIR+G+B**, redimensionadas de 257×257 para
**64×64**. Tese do projeto: quantificar "quanto vale o viés indutivo da
convolução" — a CNN deve vencer a MLP com muito menos parâmetros.
Referência obrigatória: **Miranda et al., SIBGRAPI 2022** (créditos no ROADMAP §10).

## Estrutura do código (`src/`, rodar via `python -m src.<modulo>`, SEED=42)

- `data.py` — lê o zip do CerraData, descarta alfa, resize 64×64, cache `.npz`,
  split estratificado treino/val/teste (70/10/20), normaliza por canal só no
  treino; augmentation opcional (flip+crop).
- `models.py` — fábrica de CNNs parametrizáveis (BatchNorm/Dropout opcionais) +
  MLP. `TOPOLOGIES` tem **8 arquiteturas** (atende ">5").
- `train.py` — `set_seed`, `train_model` (Adam, CrossEntropy, early stopping por
  val acc), `evaluate`, `predict`.
- `search.py` — treina as 8 topologias em subamostra (8k) → `results/search.csv`.
- `main.py` — re-treina top-2 CNN + MLP → checkpoints `.pt` + históricos.
- `evaluate.py` — teste final: acurácia, confusões top-2, acc por classe,
  concordância top-2.
- `analysis.py` — figuras.

## Estado atual (atualizar conforme avança)

- ✅ Código dos 7 módulos completo e migrado para o CerraData (5 classes, 64×64).
- ✅ Resíduos de "CIFAR-10" nas docstrings limpos (restou só a comparação
  didática de tamanho de entrada em `models.py`, que é intencional).
- ✅ Dataset baixado: `data/cerradata_archive.zip` (~8,8 GB).
- ✅ `data.py` adaptado para RAM baixa: cache uint8 (587 MB) via memmap em
  streaming; normalizacao por lote no Dataset; stats por canal em blocos.
  `make_loader` agora recebe mean/std (search/main/evaluate atualizados).
- ✅ Cache `cerradata_64.npz` gerado e validado (35k/5k/10k, balanceado,
  mean NIR,G,B = [0.424,0.161,0.219]).
- ⬜ `results/` sem treinos ainda (so data_build.log).
- ⬜ `report/` (LaTeX) e `README.md` ainda nao existem.

## Embargos conhecidos do ambiente

- ⚠️ **RAM crítica (~3,6 GB total).** O `data.py` carrega as 50k imagens de uma
  vez (~2,4 GB só o array; ~5 GB no pico). Há 7,6 GB de swap, mas depender dele
  deixa o treino lentíssimo. **Decisão pendente:** adaptar `data.py` para
  construir/carregar o cache em streaming/`mmap` (opção A) antes de rodar o
  pipeline.
- ⚠️ **CUDA indisponível** (driver NVIDIA antigo) → treino em **CPU** (8 threads).

## Decisões/pendências em aberto

- **Memória:** implementar leitura segura em `data.py` (streaming + mmap) —
  recomendado antes de `python -m src.data`.
- **LaTeX:** o relatório deve espelhar o layout dos Projetos 1–4. Esses projetos
  **não estão neste workspace**; o usuário vai migrá-los para a pasta-mãe. Obter
  um `main.tex` anterior como referência de estilo, ou criar layout acadêmico do
  zero.
- **Migração de pastas:** se a pasta `Project5` inteira for movida (com `.kiro/`
  dentro), nada quebra — os caminhos no código são relativos a
  `Path(__file__).parents[1]`. Se a raiz do workspace mudar, reconfirmar paths.

## Ordem do pipeline (quando a RAM estiver resolvida)

```
python -m src.data       # gera cache cerradata_64.npz
python -m src.search     # busca 8 topologias → search.csv
python -m src.main       # re-treina top-2 + MLP
python -m src.evaluate   # teste + confusões
python -m src.analysis   # figuras
```
