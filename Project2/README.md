# Projeto 2 — Quantização de Cores com SOM e GNG

Segundo projeto do portfólio e primeira incursão no aprendizado não
supervisionado. Quantiza as cores de imagens com dois modelos neurais sem
rótulos: um **Mapa Auto-Organizável (SOM)** e um **Growing Neural Gas (GNG)**.
Cada pixel vira um ponto RGB normalizado, e os protótipos aprendidos pela rede
reconstroem a imagem com uma paleta reduzida. Onde o Projeto 1 ajustava um
modelo supervisionado a uma função conhecida, aqui a rede precisa descobrir
sozinha a estrutura do espaço de cores.

A avaliação combina **erro de quantização** (fidelidade da paleta) e **erro
topológico** (preservação da vizinhança no mapa), além da comparação visual das
reconstruções.

## Estrutura

```
Project2/
├── src/
│   ├── data.py                   # leitura de imagens e reconstrução
│   ├── som.py                    # Self-Organizing Map
│   ├── gng.py                    # Growing Neural Gas
│   ├── metrics.py                # erro de quantização e erro topológico
│   ├── resize_images.py          # pré-processamento (redimensionamento)
│   ├── main.py                   # execução dos experimentos
│   ├── generate_mosaics.py       # mosaicos comparativos
│   ├── palette_visualization.py  # visualização das paletas
│   └── plot_som_palettes.py      # figuras das paletas do SOM
├── figures/         # imagens de entrada originais
├── report/          # relatório LaTeX (report.tex)
└── requirements.txt # dependências Python
```

As cópias redimensionadas (`figures/resized/`), as reconstruções e as tabelas
são geradas ao rodar o código e não são versionadas.

## Como executar

A partir da pasta `Project2`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) pré-processamento: cópias redimensionadas das imagens
python -m src.resize_images

# 2) experimentos (reconstruções e tabelas)
python -m src.main

# 3) figuras complementares
python -m src.generate_mosaics
python -m src.palette_visualization
python -m src.plot_som_palettes

# 4) compilação do relatório
cd report && latexmk -pdf report.tex
```

As imagens originais são preservadas; apenas as cópias redimensionadas são
geradas em `figures/resized/`.

## Configurações experimentais

- **SOM:** grades bidimensionais de $4 \times 4$, $8 \times 8$ e $16 \times 16$.
- **GNG:** redes com no máximo 16, 64 e 256 neurônios.
- Amostragem de 5000 pixels para treino, repetida com seeds 42, 43 e 44.

A comparação final cruza erro de quantização e erro topológico com a análise
visual das imagens reconstruídas, evidenciando o compromisso entre tamanho da
paleta e fidelidade.
