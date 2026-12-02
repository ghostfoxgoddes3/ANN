# Execução na máquina com GPU — versão completa e arrojada

Este projeto foi **desenvolvido e testado numa máquina só-CPU com RAM limitada**
(3,6 GB), o que forçou cortes temporários (resolução 48×48, subamostra na busca,
poucas épocas, finalistas leves). **Na máquina com GPU e mais espaço, rode a
versão completa** — o código já está parametrizado por variáveis de ambiente,
com **defaults arrojados** voltados para GPU. Não é preciso editar código.

## 0. Pré-requisitos

```bash
cd Project5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# instale o torch com suporte CUDA adequado a GPU/driver da maquina:
#   ver https://pytorch.org/get-started/locally/  (ex.: cu121)
python -c "import torch; print('CUDA disponivel:', torch.cuda.is_available())"
```
Coloque o dataset em `data/cerradata_archive.zip` (zip rotulado do CerraData v3).
O código detecta GPU automaticamente (`torch.cuda.is_available()`), sem flags.

## 1. Defaults arrojados (já configurados) e como ajustar

| Variável de ambiente | Default (GPU) | O que controla |
|----------------------|:-------------:|----------------|
| `P5_IMG_SIZE`        | **128**       | resolução das imagens (257→N). Pode subir p/ 224/256 |
| `P5_BATCH`           | 128           | batch size (suba p/ 256/512 se a VRAM permitir) |
| `P5_SEARCH_EPOCHS`   | 15            | épocas por topologia na busca |
| `P5_SEARCH_SUBSET`   | 0 (= completo)| 0 usa o treino inteiro na busca; >0 subamostra |
| `P5_SEARCH_PATIENCE` | 4             | early stopping da busca |
| `P5_FINAL_EPOCHS`    | 40            | épocas do re-treino dos finalistas |
| `P5_FINAL_PATIENCE`  | 8             | early stopping do re-treino |
| `P5_THREADS`         | 6             | threads CPU (ignorado quando usa GPU) |

> O cache `.npz` segue a resolução: `P5_IMG_SIZE=128` gera `data/cerradata_128.npz`.
> Trocar a resolução regenera o cache (não mistura resoluções).

## 2. Pipeline completo (ordem)

```bash
# resolucao alta + treino completo na busca (defaults ja fazem isso):
python -m src.data        # lê o zip, resize 128, cache, imprime shapes
python -m src.search      # 8 topologias, treino completo, 15 épocas -> results/search.csv
python -m src.main        # re-treina o TOP-2 REAL (inclui cnn_wide_bn) + MLP, 40 épocas
python -m src.evaluate    # teste: confusão top-2, métricas por classe, CNN vs MLP
python -m src.analysis    # figuras
python gerar_relatorio.py # monta report/main.tex a partir dos resultados
cd report && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && cd ..
```

Na GPU, o `src.main` volta a usar o **top-2 real da busca** (o código lê
`search.csv`); provavelmente `cnn_wide_bn` (a mais arrojada, 3,5M params) entra —
ela foi excluída APENAS na execução CPU por inviabilidade de tempo.

## 3. Para ir ainda mais arrojado (opcional)

- **Resolução maior:** `P5_IMG_SIZE=224` (exige mais VRAM/tempo; mais fiel ao
  dataset original 257×257).
- **Batch maior:** `P5_BATCH=256` ou `512` (acelera na GPU).
- **Mais épocas:** `P5_FINAL_EPOCHS=60 P5_FINAL_PATIENCE=12`.
- **Topologias adicionais:** `src/models.py` tem o catálogo `TOPOLOGIES`; dá para
  acrescentar redes mais profundas/largas (ex.: blocos 64/128/256/512) e um
  bloco residual, já que a GPU comporta. Mantenha >5 topologias (requisito).
- Exemplo de execução "máxima":
  ```bash
  P5_IMG_SIZE=224 P5_BATCH=256 P5_SEARCH_EPOCHS=25 P5_FINAL_EPOCHS=60 \
  P5_FINAL_PATIENCE=12 python -m src.search && python -m src.main && \
  python -m src.evaluate && python -m src.analysis && python gerar_relatorio.py
  ```

## 4. O que NÃO precisa refazer

- A lógica do pipeline, as figuras, o gerador de relatório e os MDs já estão
  prontos — só reexecutar com os dados em resolução alta.
- Os resultados da execução CPU (48×48) ficam preservados em
  `results/_cpu_48px/` como histórico/comparação (não são sobrescritos pela
  busca da GPU, que grava em `results/search.csv`).

## 5. Checklist de entrega (após rodar na GPU)

- [ ] `results/search.csv` com as 8 topologias (resolução alta).
- [ ] `src.main` re-treinou o top-2 real + MLP (checkpoints `.pt`).
- [ ] `src.evaluate` gerou confusões, métricas por classe, CNN vs MLP.
- [ ] `src.analysis` gerou as figuras.
- [ ] `report/main.pdf` compilado — **revisar a narrativa** (rascunho).
- [ ] Zip de submissão: só `report/main.pdf` + `src/` (ver abaixo).
- [ ] Commit + push (ver `COMO_FAZER_PUSH.md`).

### Zip de submissão
```bash
cd Project5
zip -r Project5_submissao.zip src report/main.pdf -x "src/__pycache__/*"
```
