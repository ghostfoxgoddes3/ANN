---
inclusion: always
---

# Projeto 5 (RNA/UNIFESP) — Contexto de trabalho

## Enunciado e objetivo

O projeto compara CNN e MLP na classificação de uso e cobertura da terra no
Cerrado. O enunciado exige mais de cinco topologias CNN, matrizes de confusão
para as duas primeiras colocadas, análise das diferenças entre elas e a
comparação com uma MLP em acurácia e número de parâmetros. O eixo do relatório
é o efeito da convolução no compromisso entre essas duas métricas.
[Enunciado no ROADMAP](../../ROADMAP.md#1-enunciado-incorporado--fonte-exógena-já-removida)

## Protocolo da execução final

- CerraData/INPE, satélite CBERS-4A, 50.000 imagens, cinco classes balanceadas
  e canais NIR+G+B. Imagens redimensionadas para 128×128 e armazenadas no
  cache `data/cerradata_128.npz`.
- Divisão estratificada 70/10/20 com semente 42. Normalização calculada nas
  35.000 imagens de treino e aplicada aos três conjuntos.
- RTX 4050 Laptop, PyTorch com CUDA 13.2, precisão mista FP16, lote 128, Adam
  com `lr=1e-3` e `CrossEntropyLoss`.
- Busca de oito CNNs no treino completo, até 15 épocas por modelo e parada
  após quatro épocas sem melhora. Treino final das duas primeiras da
  validação e da MLP, até 40 épocas e parada após oito épocas sem melhora.
- O conjunto de teste é reservado para acurácia, matrizes de confusão,
  métricas por classe, concordância e exemplos de erro.

[Protocolo e histórico da CPU](../../ROADMAP.md) · [Comando e guia da RTX](../../EXECUCAO_GPU.md)

## Relatório e estado da execução

A execução completa de 1º de dezembro de 2026 terminou e gerou o PDF e o ZIP
de submissão. A `cnn_deep` liderou na validação (95,84%), seguida da
`cnn_medium` (95,78%). No teste, a `cnn_medium` obteve 96,35%, a
`cnn_deep` obteve 95,71% e a MLP obteve 75,60%. A `cnn_deep` teve a maior
acurácia por milhão de parâmetros entre os três modelos.
[Validação](../../results/search.csv) · [Teste](../../results/test_results.csv)

O PDF segue a ordem de objetivo, dados e método, busca, comparação CNN/MLP,
diferenças entre as finalistas e conclusão. As matrizes normalizadas, a
acurácia por classe e a concordância sustentam a análise das diferenças. Os
exemplos de erro são da `cnn_deep`, primeira na validação. A revisão da
narrativa deve interpretar os erros e a diferença de acurácia e parâmetros
observada no teste, com apoio dos CSVs.
[Roteiro da revisão](../../ROADMAP.md#14-estrutura-e-revisão-do-relatório) · [PDF](../../report/main.pdf) · [ZIP](../../Project5_submissao.zip)

`./run_pipeline.sh` executa as etapas de dados, busca, treino final, avaliação,
figuras, relatório e empacotamento. O progresso é registrado em
`results/pipeline_run.log`. `gerar_relatorio.py` preenche as tabelas com os
CSVs e inclui as figuras geradas por `src.analysis`.
