#!/usr/bin/env bash
# Build PAPER.tex (a standalone LaTeX source) and PAPER.pdf from PAPER.md.
#   Requires pandoc + a LaTeX distribution with xelatex (MacTeX / TinyTeX).
#     brew install pandoc        # and MacTeX/TinyTeX for xelatex
# Regenerate the figures first if results changed:
#   python scripts/run_decisive_experiment.py --figures
#   python scripts/make_real_agent_figure.py
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TITLE="Patient Zero: A Topology-Dependent Epidemic Threshold for Prompt-Injection Contagion in Multi-Agent LLM Systems"
AUTHOR="scar09-22"
PDATE="$(date +%Y-%m-%d)"

PREAMBLE="/tmp/pz_preamble.tex"
BODY="/tmp/pz_body.md"

cat > "$PREAMBLE" <<'TEX'
\usepackage{booktabs}
\usepackage{microtype}
\setkeys{Gin}{width=0.82\linewidth,keepaspectratio}
\renewcommand{\arraystretch}{1.15}
\setcounter{secnumdepth}{0}   % PAPER.md carries its own section numbers; don't double-number
TEX

# Strip the leading title/author/draft block (everything up to and including the
# first horizontal rule); title/author/date are passed as metadata so pandoc emits
# a proper \maketitle instead of a duplicated section heading.
awk 'seen{print} /^---$/ && !seen {seen=1}' PAPER.md > "$BODY"

# 1) Generate the standalone LaTeX source.
pandoc "$BODY" \
  -o "$ROOT/PAPER.tex" \
  --standalone \
  --resource-path="$ROOT" \
  --include-in-header="$PREAMBLE" \
  --metadata title="$TITLE" \
  --metadata author="$AUTHOR" \
  --metadata date="$PDATE" \
  -V geometry:margin=1in \
  -V fontsize=11pt \
  -V mainfont="Helvetica Neue" \
  -V monofont="Menlo" \
  -V colorlinks=true -V linkcolor=RoyalBlue -V urlcolor=RoyalBlue

# 2) Compile the generated source to PDF (twice so links/refs settle).
xelatex -interaction=nonstopmode -halt-on-error PAPER.tex >/dev/null
xelatex -interaction=nonstopmode -halt-on-error PAPER.tex >/dev/null

# 3) Clean LaTeX build artifacts (keep PAPER.tex + PAPER.pdf).
rm -f PAPER.aux PAPER.log PAPER.out PAPER.toc "$PREAMBLE" "$BODY"
echo "wrote $ROOT/PAPER.tex and $ROOT/PAPER.pdf"
