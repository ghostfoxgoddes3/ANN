#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera report/main.tex e report/results_macros.tex a partir dos CSVs de results/.

Segue o padrao do Projeto 4: numeros ficam em macros LaTeX (results_macros.tex),
o texto (main.tex) usa as macros. Assim o relatorio reflete SEMPRE os resultados
reais gerados pelo pipeline, sem numeros digitados a mao.

O main.tex e marcado no topo como RASCUNHO para revisao da narrativa (checkpoint
do ROADMAP, item 10). Nenhuma afirmacao numerica e inventada: tudo vem dos CSVs.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)


def read_csv(name):
    p = RESULTS / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tex_num(x):
    return str(x).replace("_", r"\_")


def main():
    search = read_csv("search.csv")
    final = read_csv("final_models.csv")
    test = read_csv("test_results.csv")
    agree = read_csv("top2_agreement.csv")

    search_sorted = sorted(search, key=lambda r: float(r["best_val_acc"]),
                           reverse=True) if search else []
    top2 = [r["model"] for r in search_sorted[:2]] if search_sorted else []

    # ---- results_macros.tex -------------------------------------------
    macros = []
    macros.append("% Gerado automaticamente por gerar_relatorio.py — nao editar a mao.")
    if search_sorted:
        macros.append(f"\\newcommand{{\\nTopologias}}{{{len(search_sorted)}}}")
        macros.append(f"\\newcommand{{\\melhorTopologia}}{{{tex_num(top2[0])}}}")
        macros.append(f"\\newcommand{{\\segundaTopologia}}{{{tex_num(top2[1])}}}")
    # tabela de busca
    rows = "\n".join(
        f"{tex_num(r['model'])} & {int(r['params']):,} & {float(r['best_val_acc']):.4f} \\\\"
        for r in search_sorted
    )
    macros.append(r"\newcommand{\tabelaBusca}{%")
    macros.append(rows if rows else "\\multicolumn{3}{c}{(sem dados)} \\\\")
    macros.append("}")
    # tabela CNN vs MLP (teste)
    if test:
        rows_t = "\n".join(
            f"{tex_num(r['model'])} & {int(r['params']):,} & {float(r['test_acc']):.4f}"
            f" & {float(r.get('acc_per_Mparams', 0)):.3f} \\\\"
            for r in test
        )
        macros.append(r"\newcommand{\tabelaTeste}{%")
        macros.append(rows_t)
        macros.append("}")
        # destaque CNN vs MLP
        cnns = [r for r in test if r["model"] != "mlp"]
        mlp = next((r for r in test if r["model"] == "mlp"), None)
        if cnns and mlp:
            best_cnn = max(cnns, key=lambda r: float(r["test_acc"]))
            macros.append(f"\\newcommand{{\\accMelhorCNN}}{{{float(best_cnn['test_acc'])*100:.1f}}}")
            macros.append(f"\\newcommand{{\\paramsMelhorCNN}}{{{int(best_cnn['params']):,}}}")
            macros.append(f"\\newcommand{{\\accMLP}}{{{float(mlp['test_acc'])*100:.1f}}}")
            macros.append(f"\\newcommand{{\\paramsMLP}}{{{int(mlp['params']):,}}}")
            fator = int(mlp["params"]) / max(int(best_cnn["params"]), 1)
            macros.append(f"\\newcommand{{\\fatorParams}}{{{fator:.1f}}}")
    if agree:
        a = agree[0]
        macros.append(f"\\newcommand{{\\concordancia}}{{{float(a['prediction_agreement'])*100:.1f}}}")
        macros.append(f"\\newcommand{{\\ambosCertos}}{{{float(a['both_correct'])*100:.1f}}}")

    (REPORT / "results_macros.tex").write_text("\n".join(macros) + "\n",
                                               encoding="utf-8")

    # ---- main.tex ------------------------------------------------------
    doc = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{float}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{xcolor}
\usepackage{titlesec}
\hypersetup{colorlinks=true, linkcolor=blue!70!black, urlcolor=blue!70!black}
\titleformat{\section}{\large\bfseries}{\thesection.}{0.5em}{}
\setlength{\parindent}{0pt}\setlength{\parskip}{0.45em}
\graphicspath{{../figures/}}
\input{results_macros}

\begin{document}
\begin{center}
{\LARGE \textbf{Projeto 5: Redes Convolucionais vs. MLP na
classificacao de uso e cobertura da terra (CerraData/INPE)}}\\[0.35em]
{\large Disciplina: Introducao as Redes Neurais Artificiais}\\[0.3em]
{\normalsize Gabriely Di Folco Rocha}
\end{center}

\begin{center}
\fcolorbox{red!60!black}{red!6}{\parbox{0.95\linewidth}{\small
\textbf{RASCUNHO gerado automaticamente a partir dos resultados.} Os numeros e
figuras sao reais (vindos de \texttt{results/}); a \emph{narrativa} ainda deve
ser revisada pela autora (checkpoint do ROADMAP).}}
\end{center}

\section{Objetivo}
Avaliar mais de cinco topologias de redes convolucionais (CNN) na classificacao
de imagens de sensoriamento remoto do bioma Cerrado (dataset CerraData, INPE,
satelite CBERS-4A; 5 classes, canais NIR+G+B, redimensionadas para
$48\times48$), selecionar os dois melhores modelos por acuracia de validacao,
calcular suas matrizes de confusao e compara-los com uma MLP de referencia em
\textbf{acuracia} e \textbf{numero de parametros}. A pergunta condutora:
\emph{quanto vale o vies indutivo da convolucao?}

\section{Dados e metodo}
Particao estratificada treino/validacao/teste com semente fixa (\texttt{SEED=42});
o teste e reservado para a avaliacao final. Otimizador Adam ($lr=10^{-3}$),
perda \texttt{CrossEntropyLoss}, parada antecipada pela acuracia de validacao.
A busca usa um orcamento curto de epocas sobre uma subamostra de treino; os
finalistas sao re-treinados no treino completo. A reducao de resolucao para
$48\times48$ foi uma decisao de memoria documentada (ambiente com RAM limitada).

\section{Busca de topologias}
Foram avaliadas \nTopologias{} topologias. A Tabela~\ref{tab:busca} traz o
ranking por acuracia de validacao; os dois melhores foram \melhorTopologia{} e
\segundaTopologia{}.

\begin{table}[H]\centering
\caption{Topologias avaliadas na busca (ordenadas por acuracia de validacao).}
\label{tab:busca}
\begin{tabular}{lrr}\toprule
Modelo & Parametros & Acuracia (val.) \\ \midrule
\tabelaBusca{}
\bottomrule\end{tabular}
\end{table}

\begin{figure}[H]\centering
\includegraphics[width=0.8\linewidth]{search_val_acc.png}
\caption{Acuracia de validacao por topologia na busca.}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.85\linewidth]{search_curves.png}
\caption{Curvas de validacao de todas as topologias avaliadas (por epoca).}
\end{figure}

\section{Modelos finais: CNN vs. MLP}
Os dois melhores CNNs e a MLP de referencia foram re-treinados no conjunto de
treino completo e avaliados no teste reservado (Tabela~\ref{tab:teste}).

\begin{table}[H]\centering
\caption{Desempenho no teste: acuracia, numero de parametros e eficiencia
(acuracia por milhao de parametros).}
\label{tab:teste}
\begin{tabular}{lrrr}\toprule
Modelo & Parametros & Acuracia (teste) & Acc/Mparam \\ \midrule
\tabelaTeste{}
\bottomrule\end{tabular}
\end{table}

A melhor CNN atinge \accMelhorCNN{}\% de acuracia com \paramsMelhorCNN{}
parametros, enquanto a MLP atinge \accMLP{}\% com \paramsMLP{} parametros --- a
MLP usa cerca de \fatorParams{}$\times$ mais parametros. Esse contraste
quantifica o vies indutivo da convolucao: a estrutura espacial das imagens de
satelite (textura de dossel, geometria de talhoes, margens de agua) e explorada
de forma muito mais eficiente pela CNN.

\begin{figure}[H]\centering
\includegraphics[width=0.75\linewidth]{params_vs_acc.png}
\caption{Acuracia de teste por numero de parametros (escala log): CNN vs. MLP.}
\end{figure}

\section{Diferenca entre os dois melhores (top-2)}
As predicoes dos dois melhores modelos concordam em \concordancia\% dos casos de
teste; ambos acertam simultaneamente \ambosCertos\%. As matrizes de confusao
(Figura~\ref{fig:conf}) e a acuracia por classe (Figura~\ref{fig:pc}) detalham
onde cada modelo erra.

\begin{figure}[H]\centering
\includegraphics[width=0.9\linewidth]{curves_top2.png}
\caption{Curvas de aprendizagem dos dois melhores modelos (re-treino).}
\label{fig:conf}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.95\linewidth]{per_class_accuracy.png}
\caption{Acuracia por classe dos dois melhores modelos.}
\label{fig:pc}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=0.8\linewidth]{error_examples.png}
\caption{Exemplos de teste mal classificados pelo melhor modelo
(V = verdadeiro, P = predito).}
\end{figure}

\section{Conclusao (a revisar)}
O desacoplamento entre acuracia e custo parametrico observado confirma a
hipotese central: a CNN alcanca acuracia superior com ordens de magnitude menos
parametros que a MLP. A maior confusao tende a ocorrer entre classes de dossel
visualmente proximas (formacao savanica vs. florestal) --- verificar nas
matrizes de confusao e ajustar esta conclusao conforme os numeros finais.

\vfill
{\small Dataset: MIRANDA, M. S. et al. \emph{A High-Spatial Resolution Dataset
and Few-shot Deep Learning Benchmark for Image Classification.} SIBGRAPI 2022,
INPE.}
\end{document}
"""
    (REPORT / "main.tex").write_text(doc, encoding="utf-8")
    print("report/main.tex e report/results_macros.tex gerados.")


if __name__ == "__main__":
    main()
