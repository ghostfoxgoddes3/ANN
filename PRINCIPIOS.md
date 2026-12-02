# Princípios de trabalho — Introdução às Redes Neurais

Definição de propósito que vale para **todos os projetos** deste repositório.
Ler e levar em conta em qualquer tarefa (código, relatório, análise).

## Contexto

Atividades da disciplina **Introdução às Redes Neurais** (UNIFESP). O objetivo
não é entregar um projeto visualmente impecável, e sim aprender de verdade.

## Dois objetivos centrais

1. **Compreender e aprender com os erros.**
   - O foco é entender *como* as redes funcionam, não só obter uma métrica alta.
   - Erros, becos sem saída e decisões que não deram certo têm valor didático:
     **devem aparecer no relatório**, explicados (o que se esperava, o que
     aconteceu, por que, o que se aprendeu), em vez de serem escondidos.
   - Melhorar o treinamento é parte do aprendizado: documentar o diagnóstico
     (ex.: estouro de memória, overfitting, vazamento) e a correção aplicada.

2. **Gerar portfólio de trabalho/Academia.**
   - O material deve servir como portfólio profissional e acadêmico:
     reprodutível, bem documentado e honesto quanto a limitações.
   - Rigor metodológico do portfólio: seleção por validação, teste reservado
     para o fim, semente fixa (`SEED = 42`), resultados comparáveis entre
     projetos.

## Implicações práticas

- Preferir a decisão **explicada e medida** à decisão por impressão: registrar
  números (ex.: pico de RAM, acurácia, nº de parâmetros) que justifiquem as
  escolhas.
- Quando uma restrição do ambiente forçar uma mudança (memória, CPU), tratá-la
  como conteúdo de aprendizado e registrá-la no relatório, não apagá-la.
- O relatório conta a *história* do projeto — incluindo o que falhou — não só o
  resultado final polido.
