# ANN — Redes Neurais Artificiais

Portfólio dos quatro projetos da disciplina **Introdução às Redes Neurais
Artificiais** (UNIFESP). O conjunto percorre, em ordem crescente de
complexidade, as principais famílias de redes: de uma MLP supervisionada a
modelos não supervisionados, generativos e recorrentes. Cada projeto é
autocontido — com código, dependências, figuras e relatório — e segue o mesmo
rigor metodológico (seleção por validação, teste reservado para o fim e semente
fixa), de modo que os resultados sejam comparáveis e reproduzíveis entre si.

**Autora:** Gabriely Di Folco Rocha (RA: 188892)

## Projetos

| # | Tema | Aprendizado | Modelos | Pasta |
|---|------|-------------|---------|-------|
| 1 | Regressão e estudo de ablação | Supervisionado | MLP (PyTorch) | [`Project1/`](Project1/README.md) |
| 2 | Quantização de cores | Não supervisionado | SOM e GNG | [`Project2/`](Project2/README.md) |
| 3 | Modelo generativo | Generativo | VAE (Fashion-MNIST) | [`Project3/`](Project3/README.md) |
| 4 | Classificação de série temporal | Supervisionado (sequencial) | LSTM / GRU | [`Project4/`](Project4/README.md) |

**Projeto 1 — Regressão com MLP.** Ponto de partida supervisionado: ajuste de
topologia e taxa de aprendizado de uma MLP para uma função não linear, seguido
de um estudo de ablação (momentum, L1, L2, Dropout) sob duas estratégias de
partição. Introduz o protocolo de seleção pelo MSE de validação que os demais
projetos reutilizam.

**Projeto 2 — Quantização de cores.** Passa ao aprendizado não supervisionado:
SOM e GNG reduzem a paleta de cores de imagens, avaliados por erro de
quantização e erro topológico. Mostra como protótipos aprendidos organizam o
espaço de cores sem rótulos.

**Projeto 3 — VAE generativo.** Combina reconstrução e amostragem: Autoencoders
Variacionais no Fashion-MNIST com espaços latentes de 2D e 8D, explorando o
*trade-off* entre um latente legível e um latente com melhor reconstrução.

**Projeto 4 — Classificação de série temporal.** Fecha com redes recorrentes
(LSTM/GRU) para prever chuva a partir de dados meteorológicos. O foco
metodológico é o vazamento temporal: comparar uma partição cronológica honesta
com uma aleatória para medir quanto o vazamento infla o desempenho aparente.

O fio condutor é metodológico: cada projeto reforça que a escolha de dados,
partição e critério de seleção pesa tanto quanto a arquitetura da rede.

## Estrutura de cada projeto

```
ProjectN/
├── src/              # código-fonte, executável via python -m src.<modulo>
├── figures/          # figuras usadas no relatório
├── report/           # relatório LaTeX e PDF compilado
└── requirements.txt  # dependências Python
```

Os artefatos pesados e reproduzíveis — dados brutos, modelos treinados (`.pt`) e
arrays intermediários (`.npz`) — não são versionados; são regenerados ao rodar o
código. O README de cada projeto traz os comandos exatos.

## Convenções comuns

- Código executável como módulo a partir da pasta do projeto: `python -m src.<modulo>`.
- Semente aleatória fixa (`SEED = 42`) para reprodutibilidade.
- Seleção de modelos sempre pelo conjunto de validação, com o teste reservado
  para a avaliação final.

## Como reproduzir

Cada projeto tem o próprio ambiente e dependências. A partir da pasta do projeto:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Em seguida, siga os comandos de execução no `README.md` do projeto.
