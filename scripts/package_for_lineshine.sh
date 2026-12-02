#!/usr/bin/env bash
set -euo pipefail

# Package minimal clean source tarball for offline transfer (scp/sftp) to NSCCSZ LineShine.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT="$(dirname "$ROOT")"
BASE="$(basename "$ROOT")"
DIST_DIR="${ROOT}/dist"
OUT_TAR="${1:-${DIST_DIR}/lineshine-tdse-upload.tar.gz}"

mkdir -p "$(dirname "$OUT_TAR")"

tar -czf "$OUT_TAR" -C "$PARENT" \
  --exclude='.git' \
  --exclude='bin' \
  --exclude='build' \
  --exclude='dist' \
  --exclude='results' \
  --exclude='figures' \
  --exclude='checkpoints' \
  --exclude='lineshine_logs' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='*.pyc' \
  --exclude='*.o' \
  --exclude='*.ckpt' \
  --exclude='*.tmp' \
  "${BASE}/Makefile" \
  "${BASE}/README.md" \
  "${BASE}/include" \
  "${BASE}/src" \
  "${BASE}/tests" \
  "${BASE}/scripts"

SIZE_HUMAN="$(du -h "$OUT_TAR" | awk '{print $1}')"
SHA256="$(sha256sum "$OUT_TAR" | awk '{print $1}')"

echo "Created tarball: $OUT_TAR ($SIZE_HUMAN)"
echo "SHA-256: $SHA256"
echo ""
echo "Next steps (after connecting NSCCSZ VPN and closing Clash TUN mode):"
echo "  1. Upload:  scp $OUT_TAR <USER>@<LINESHINE_HOST>:~/"
echo "  2. Unpack:  tar -xzf $(basename "$OUT_TAR") && cd ${BASE}"
echo "  3. Inspect: bash scripts/lineshine_preflight.sh"
echo "  4. Build:   bash scripts/lineshine_build.sh"
