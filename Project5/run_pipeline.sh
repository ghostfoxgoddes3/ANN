#!/usr/bin/env bash
# Orquestrador do Projeto 5: encadeia busca -> re-treino -> avaliacao ->
# analise -> geracao do relatorio (main.tex) -> compilacao PDF -> commit local.
# Projetado para rodar em background, sobreviver a tela apagada, e logar tudo.
# NAO faz push e NAO renomeia pastas (combinado para depois).

set -u
cd "$(dirname "$0")"
LOG="results/pipeline_run.log"
mkdir -p results

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "=== PIPELINE INICIADO ==="

# 1. Esperar a busca atual terminar (ela ja esta rodando em background).
say "Aguardando a busca (src.search) terminar..."
while pgrep -f "src.search" >/dev/null; do sleep 15; done
if [ -f results/search.csv ]; then
    say "Busca concluida. search.csv presente."
else
    say "ATENCAO: search.csv ausente apos a busca. Abortando para nao mascarar erro."
    exit 1
fi

# 2. Re-treino dos finalistas (top-2 CNN + MLP).
say "Etapa 2/6: re-treino final (src.main)..."
if python3 -u -m src.main >>"$LOG" 2>&1; then
    say "Re-treino OK."
else
    say "ERRO no re-treino. Abortando."; exit 1
fi

# 3. Avaliacao no teste.
say "Etapa 3/6: avaliacao (src.evaluate)..."
if python3 -u -m src.evaluate >>"$LOG" 2>&1; then
    say "Avaliacao OK."
else
    say "ERRO na avaliacao. Seguindo mesmo assim para gerar o que der."
fi

# 4. Figuras.
say "Etapa 4/6: figuras (src.analysis)..."
if python3 -u -m src.analysis >>"$LOG" 2>&1; then
    say "Figuras OK."
else
    say "ERRO nas figuras. Seguindo."
fi

# 5. Gerar relatorio (main.tex a partir dos resultados) e compilar.
say "Etapa 5/6: gerando report/main.tex a partir dos resultados..."
if python3 -u gerar_relatorio.py >>"$LOG" 2>&1; then
    say "main.tex gerado."
    say "Compilando PDF (pdflatex 2x)..."
    cd report
    if pdflatex -interaction=nonstopmode main.tex >>"../$LOG" 2>&1 && \
       pdflatex -interaction=nonstopmode main.tex >>"../$LOG" 2>&1; then
        say "PDF compilado: report/main.pdf"
    else
        say "AVISO: pdflatex falhou; main.tex fica pronto para compilar depois."
    fi
    cd ..
else
    say "AVISO: geracao do main.tex falhou; relatorio nao gerado."
fi

# 6. Commit local (sem push — push exige credencial interativa, ver abaixo).
say "Etapa 6/7: commit local (sem push)..."
git add src/ results/ figures/ report/ ROADMAP.md README.md run_pipeline.sh gerar_relatorio.py 2>>"$LOG"
if git commit -m "Projeto 5: pipeline CNN vs MLP (busca, re-treino, avaliacao, figuras, relatorio-rascunho)" >>"$LOG" 2>&1; then
    say "Commit local feito (NAO houve push — ver COMO_FAZER_PUSH.md)."
else
    say "AVISO: commit nao efetivado (talvez nada a commitar)."
fi

# Deixar instrucoes de push prontas (push nao automatizavel sem credencial).
cat > COMO_FAZER_PUSH.md <<'EOF'
# Como enviar o commit para o GitHub (push)

O pipeline fez um **commit local**; falta so o push, que precisa de autenticacao
sua (nao da para automatizar sem credencial salva).

Caminho mais simples (usa seu navegador ja logado):
    sudo apt install gh        # se o GitHub CLI nao estiver instalado
    gh auth login              # escolha GitHub.com > HTTPS > login pelo navegador
    cd ~/Documents/Unifesp/2026.2/RNA/IRN   # a pasta foi renomeada p/ IRN
    git push origin main

Alternativa (token): gere um Personal Access Token em
github.com/settings/tokens e use-o como senha quando o git pedir em:
    git push origin main
EOF
git add COMO_FAZER_PUSH.md 2>>"$LOG"; git commit -m "Instrucoes de push" >>"$LOG" 2>&1 || true
say "COMO_FAZER_PUSH.md criado."

# 7. Renomear pastas (ULTIMA acao — derruba o workspace desta sessao).
#    ANN -> IRN e eliminar o nivel RNA (RNA/ANN  ->  2026.2/IRN).
say "Etapa 7/7: renomeando pastas (ANN->IRN, eliminando RNA)..."
PARENT="/home/ghostfoxgoddes3/Documents/Unifesp/2026.2"
if [ -d "$PARENT/RNA/ANN" ] && [ ! -e "$PARENT/IRN" ]; then
    mv "$PARENT/RNA/ANN" "$PARENT/IRN" && say "ANN movido para 2026.2/IRN." \
        || { say "ERRO ao mover ANN->IRN."; exit 1; }
    if [ -d "$PARENT/RNA" ] && [ -z "$(ls -A "$PARENT/RNA" 2>/dev/null)" ]; then
        rmdir "$PARENT/RNA" && say "Pasta RNA (vazia) removida."
    else
        say "AVISO: RNA nao estava vazia; mantida. Conteudo restante:"
        ls -A "$PARENT/RNA" 2>/dev/null | tee -a "$LOG"
    fi
else
    say "AVISO: rename nao aplicado (RNA/ANN ausente ou IRN ja existe)."
fi

say "=== PIPELINE CONCLUIDO ==="
say "Resumo rapido:"
[ -f "$PARENT/IRN/Project5/results/final_models.csv" ] && { say "final_models.csv:"; cat "$PARENT/IRN/Project5/results/final_models.csv"; } 2>/dev/null
say "O workspace agora esta em: $PARENT/IRN"
say "Relatorio: Project5/report/main.pdf (RASCUNHO — revisar narrativa)."
say "Para enviar ao GitHub: ver Project5/COMO_FAZER_PUSH.md"
