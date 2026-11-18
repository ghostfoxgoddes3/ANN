# Projeto 1 — Regressão com MLP e Estudo de Ablação

Primeiro projeto do portfólio e ponto de partida supervisionado. Ajusta um
Perceptron Multicamadas (MLP) em PyTorch para regredir uma função não linear
($x \mapsto y$, 300 observações). O modelo *baseline* é treinado com SGD puro e
depois submetido a um estudo de ablação — momentum, L2, L1, Dropout e a
combinação deles — sempre selecionando configurações pelo MSE de validação.
Todo o experimento é repetido sob duas estratégias de partição (aleatória e
sistemática) para separar o efeito do método do efeito da composição dos dados.

Este projeto define o protocolo metodológico reaproveitado nos demais:
pré-processamento ajustado só no treino, seleção por validação e teste
reservado para a avaliação final.

## Estrutura

```
Project1/
├── src/
│   ├── inspect_data.py     # estatísticas descritivas e figura do dataset
│   ├── split_data.py       # partições aleatória e sistemática (10/10/80)
│   ├── preprocess_data.py  # StandardScaler ajustado só no treino -> .npz
│   ├── baseline_search.py  # busca de topologia, taxa e batch (val MSE)
│   ├── baseline.py         # treino do baseline (SGD puro) + curvas
│   ├── ablation.py         # ablação de momentum (β=0,9) + curvas
│   ├── l2.py / l1.py / dropout.py / combined.py  # demais ablações
│   ├── final_models.py     # treino das configurações selecionadas
│   ├── final_test.py       # avaliação final no conjunto de teste
│   └── analysis.py         # paridade e análise de resíduos
├── figures/         # curvas de aprendizagem, paridade e resíduos
├── report/          # relatório LaTeX (main.tex) e PDF compilado
└── requirements.txt # dependências Python
```

Os checkpoints (`.pt`) e os arrays pré-processados (`.npz`) são regenerados ao
rodar o código e não são versionados.

## Como executar

A partir da pasta `Project1`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) inspeção e partição dos dados
python -m src.inspect_data
python -m src.split_data
python -m src.preprocess_data

# 2) busca de hiperparâmetros e treino do baseline
python -m src.baseline_search
python -m src.baseline

# 3) estudo de ablação
python -m src.ablation   # momentum (β=0,9)
python -m src.l2
python -m src.l1
python -m src.dropout
python -m src.combined

# 4) modelos finais e avaliação no teste
python -m src.final_models
python -m src.final_test
python -m src.analysis

# 5) compilação do relatório
cd report && latexmk -pdf main.tex
```

## Decisões experimentais

- **Partições:** aleatória (seed 42) e sistemática (por resto da divisão do
  índice por 30), ambas com 30 treino / 30 validação / 240 teste.
- **Pré-processamento:** `StandardScaler` ajustado apenas no treino e aplicado
  a validação e teste; as métricas finais são reportadas na escala original.
- **Seleção:** sempre pelo menor MSE de validação, com o conjunto de teste
  mantido intocado até a avaliação final.
- **Treino:** `SEED = 42`, até 1000 épocas, *early stopping* com `patience = 20`.

## Resumo dos resultados

Topologia selecionada em ambas as partições: `(128, 64)` com ReLU, $\eta = 0{,}01$.

| Partição    | Modelo final | MSE teste | RMSE   | MAE    | $R^2$   |
|-------------|--------------|----------:|-------:|-------:|--------:|
| Aleatória   | Momentum     | 0,4471    | 0,6687 | 0,5561 | 0,1127  |
| Sistemática | Baseline     | 0,4195    | 0,6477 | 0,5254 | 0,1909  |

(Métricas na escala original da variável resposta.)

- No split aleatório, adicionar *momentum* reduziu o MSE de validação (~14 %);
  no sistemático, não houve ganho.
- L1 e L2 ($\lambda = 10^{-4}$) tiveram efeito discreto; Dropout ($p = 0{,}2$)
  piorou o desempenho, compatível com regularização excessiva para o número
  reduzido de amostras de treino.
