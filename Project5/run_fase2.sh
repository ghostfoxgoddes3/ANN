#!/usr/bin/env bash
# Fase 2 do pipeline: a busca JA terminou (search.csv pronto). Este script
# roda re-treino -> avaliacao -> figuras -> relatorio -> commit -> rename.
# Corrige o bug do run_pipeline.sh (loop de espera com auto-match no pgrep):
# aqui nao ha espera; comeca direto no re-treino.
set -u
cd "$(dirname "$0")"
LOG="results/pipeline_run.log"
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "=== FASE 2 INICIADA (busca ja concluida; top-2 = cnn_wide_bn, cnn_shallow) ==="

say "Etapa 1/5: re-treino final (src.main)..."
if python3 -u -m src.main >>"$LOG" 2>&1; then say "Re-treino OK."
else say "ERRO no re-treino. Abortando."; exit 1; fi

say "Etapa 2/5: avaliacao (src.evaluate)..."
python3 -u -m src.evaluate >>"$LOG" 2>&1 && say "Avaliacao OK." || say "AVISO: avaliacao falhou; seguindo."

say "Etapa 3/5: figuras (src.analysis)..."
python3 -u -m src.analysis >>"$LOG" 2>&1 && say "Figuras OK." || say "AVISO: figuras falharam; seguindo."

say "Etapa 4/5: relatorio (main.tex + PDF)..."
if python3 -u gerar_relatorio.py >>"$LOG" 2>&1; then
    say "main.tex gerado. Compilando (pdflatex 2x)..."
    ( cd report && pdflatex -interaction=nonstopmode main.tex >>"../$LOG" 2>&1 \
        && pdflatex -interaction=nonstopmode main.tex >>"../$LOG" 2>&1 ) \
        && say "PDF: report/main.pdf" || say "AVISO: pdflatex falhou; main.tex pronto."
else say "AVISO: gerar_relatorio.py falhou."; fi

say "Etapa 5/6: commit local + instrucoes de push..."
git add src/ results/ figures/ report/ ROADMAP.md README.md *.sh gerar_relatorio.py 2>>"$LOG"
git commit -m "feat(Project5): CNN vs MLP no CerraData/INPE (busca, re-treino, avaliacao, figuras, relatorio)" >>"$LOG" 2>&1 \
    && say "Commit local OK (sem push)." || say "AVISO: nada a commitar."

cat > COMO_FAZER_PUSH.md <<'EOF'
# Enviar ao GitHub (push)
Commit local feito; falta o push (precisa de autenticacao sua).
    sudo apt install gh && gh auth login   # GitHub.com > HTTPS > navegador
    cd ~/Documents/Unifesp/2026.2/RNA/IRN  # pasta renomeada p/ IRN
    git push origin main
Alternativa: token em github.com/settings/tokens, usado como senha no push.
EOF
git add COMO_FAZER_PUSH.md 2>>"$LOG"; git commit -m "docs(Project5): instrucoes de push" >>"$LOG" 2>&1 || true

# Zip de submissao: APENAS report/main.pdf + src/ (pedido da usuaria).
say "Etapa 6a: gerando zip de submissao (so main.pdf + src/)..."
SUBZIP="Project5_submissao.zip"
rm -f "$SUBZIP"
if [ -f report/main.pdf ]; then
    # zip com estrutura limpa: src/ e main.pdf na raiz do zip
    zip -r "$SUBZIP" src report/main.pdf -x "src/__pycache__/*" >>"$LOG" 2>&1 \
        && say "Zip de submissao criado: Project5/$SUBZIP" \
        || say "AVISO: falha ao criar o zip."
    git add "$SUBZIP" 2>>"$LOG"; git commit -m "chore(Project5): zip de submissao (main.pdf + src)" >>"$LOG" 2>&1 || true
else
    say "AVISO: report/main.pdf ausente; zip de submissao NAO criado."
fi

# Rename de pastas: REMOVIDO do automatico (a usuaria quer ser avisada antes;
# derruba a sessao). Sera feito manualmente ao final, apos aviso.
say "Etapa 6b: rename ADIADO — sera feito manualmente apos aviso a usuaria."

say "=== FASE 2 CONCLUIDA (sem rename) ==="
say "Workspace ainda em: 2026.2/RNA/ANN (rename pendente)"
say "Relatorio: Project5/report/main.pdf (RASCUNHO). Zip: Project5/Project5_submissao.zip"
say "Push: Project5/COMO_FAZER_PUSH.md"
