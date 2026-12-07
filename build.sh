#!/usr/bin/env bash
# Build all deliverables of the OpenVLA review. Requires TeX Live (pdflatex, biber, latexmk)
# and, only if you want to regenerate the plots, Python 3 with matplotlib + numpy.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == "--plots" ]]; then python3 scripts/make_plots.py; fi
LMK="latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet"
# 1) complete review: page-1 summary + Appendices A-F
$LMK -jobname=OpenVLA_Complete_Scientific_Review main.tex
# 2) one-page summary only (same source, appendices skipped)
$LMK -jobname=OpenVLA_One_Page_Summary -usepretex='\def\SUMMARYONLY{}' main.tex
# 3) Appendix G: presentation Q&A (separate from the formal submission)
$LMK OpenVLA_Presentation_QA.tex
for f in OpenVLA_Complete_Scientific_Review OpenVLA_One_Page_Summary OpenVLA_Presentation_QA; do
  printf '%-38s %s pages\n' "$f.pdf" "$(pdfinfo "$f.pdf" 2>/dev/null | awk '/^Pages/{print $2}')"
done
