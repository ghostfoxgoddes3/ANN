#!/usr/bin/env bash
# Mantem um inibidor de suspensao (sleep + tampa) ativo enquanto o pipeline
# estiver rodando. NAO precisa de sudo. Encerra sozinho quando o pipeline acaba.
# O que esta --what cobre: idle (inatividade), sleep (suspend) e
# handle-lid-switch (fechar a tampa) — os tres gatilhos do logind.
exec systemd-inhibit \
    --what=idle:sleep:handle-lid-switch \
    --who="pipeline-projeto5" \
    --why="Treino/relatorio CNN em andamento; nao suspender" \
    --mode=block \
    bash -c '
        # segura o inibidor enquanto o orquestrador OU qualquer passo do
        # pipeline estiver vivo; checa a cada 20s.
        while pgrep -f "run_pipeline.sh" >/dev/null \
           || pgrep -f "src.search\|src.main\|src.evaluate\|src.analysis" >/dev/null; do
            sleep 20
        done
    '
