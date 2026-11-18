# Projeto 3 — Modelo Generativo (VAE) para Fashion-MNIST

Terceiro projeto do portfólio e passagem ao aprendizado generativo. Treina
Autoencoders Variacionais (VAE) sobre o Fashion-MNIST, ajustando a topologia
por *loss* de validação para dois espaços latentes — 2D e 8D — e explorando o
espaço latente resultante (clusters, separação de rótulos e PCA).

O projeto une os dois fios anteriores: como no Projeto 1, a seleção é guiada
pela validação; como no Projeto 2, há uma representação latente aprendida sem
supervisão direta. O eixo da análise é o *trade-off* entre um latente **legível**
(2D, fácil de visualizar) e um latente com **melhor reconstrução** (8D).

## Estrutura

```
Project3/
├── src/
│   ├── data.py      # download/leitura do Fashion-MNIST (IDX) e splits
│   ├── vae.py       # modelo VAE (MLP) e função de custo (ELBO)
│   ├── train.py     # laço de treino com early stopping
│   ├── main.py      # busca de topologia + treino final
│   └── explore.py   # visualizações do espaço latente
├── figures/         # reconstruções, histórico e projeções do latente
├── report/          # relatório LaTeX (main.tex) e PDF compilado
└── requirements.txt # dependências Python
```

Os dados do Fashion-MNIST (baixados em `data/`) e os checkpoints (`.pt`) são
gerados ao rodar o código e não são versionados.

## Como executar

A partir da pasta `Project3`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) busca de topologia + treino dos modelos finais (2D e 8D)
python -m src.main

# 2) figuras de exploração do espaço latente
python -m src.explore

# 3) compilação do relatório
cd report && latexmk -pdf main.tex
```

Os dados do Fashion-MNIST são baixados automaticamente na primeira execução.

## Resumo dos resultados

| Latente | Topologia      | Loss teste | Recon. | KL    | Var. PCA 2D |
|---------|----------------|-----------:|-------:|------:|------------:|
| 2D      | (512,256,128)  | 258,2      | 251,5  | 6,7   | — (direta)  |
| 8D      | (512,256)      | 240,7      | 227,9  | 12,7  | 34,5 %      |

- O VAE 2D gera clusters legíveis; o VAE 8D reconstrói melhor — o *trade-off*
  central do projeto.
- No espaço 2D há clusters claros para calçados, calças e bolsas; peças da
  parte superior do corpo se sobrepõem.
- A projeção PCA do espaço 8D cobre apenas 34,5 % da variância (PC1 18,0 % +
  PC2 16,6 %), o que explica por que ele não é diretamente visualizável.
