#!/usr/bin/env bash
# Build a self-contained, Overleaf-ready & IOP J. Phys. B submission-ready .zip archive.
# Rewrites `../figures/` -> `figures/` inside the staging copy of manuscript_jphysb.tex
# and verifies the staged bundle compiles cleanly with pdflatex + bibtex before zipping!
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT}/dist"
OUT_ZIP="${1:-${DIST_DIR}/lineshine-jphysb-overleaf.zip}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/figures" "$DIST_DIR"
cp "${ROOT}/paper/iopjournal.cls" "$STAGE/"
cp "${ROOT}/paper/orcid.pdf" "$STAGE/"
cp "${ROOT}/paper/refs.bib" "$STAGE/"
sed 's|\.\./figures/|figures/|g' "${ROOT}/paper/manuscript_jphysb.tex" > "$STAGE/manuscript_jphysb.tex"

# Copy every PDF figure actually referenced by manuscript_jphysb.tex
while IFS= read -r fig; do
  base="$(basename "$fig")"
  cp "${ROOT}/figures/${base}" "$STAGE/figures/${base}"
done < <(grep -oE 'figures/[A-Za-z0-9_.-]+\.pdf' "$STAGE/manuscript_jphysb.tex" | sort -u)

# Verify standalone compilation inside the staged bundle (mirrors Overleaf exactly!)
(
  cd "$STAGE"
  pdflatex -interaction=nonstopmode -halt-on-error manuscript_jphysb.tex >/dev/null
  bibtex manuscript_jphysb >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error manuscript_jphysb.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error manuscript_jphysb.tex >/dev/null
  rm -f *.aux *.bbl *.blg *.log *.out *.toc *Notes.bib manuscript_jphysb.pdf
)

rm -f "$OUT_ZIP"
(cd "$STAGE" && zip -qr "$OUT_ZIP" .)
echo "Verified & built Overleaf/IOP submission bundle: $OUT_ZIP ($(du -h "$OUT_ZIP" | awk '{print $1}'))"
unzip -l "$OUT_ZIP"
