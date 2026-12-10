#!/usr/bin/env bash
set -euo pipefail

# Package minimal clean source tarball for offline transfer (scp/sftp) to NSCCSZ LineShine ("灵晟").
# Explicitly excludes any local credentials, .env*, keys, git history, binaries, and large local outputs.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT="$(dirname "$ROOT")"
BASE="$(basename "$ROOT")"
DIST_DIR="${ROOT}/dist"
OUT_TAR="${1:-${DIST_DIR}/lineshine-tdse-upload.tar.gz}"

mkdir -p "$(dirname "$OUT_TAR")"

tar -czf "$OUT_TAR" -C "$PARENT" \
  --exclude='.git' \
  --exclude='.env' \
  --exclude='.env.*' \
  --exclude='*.env' \
  --exclude='*.pem' \
  --exclude='*.key' \
  --exclude='*.ovpn' \
  --exclude='*credentials*' \
  --exclude='*secret*' \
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
echo "Next steps on NSCCSZ LineShine (Topsec VPN connected to gmvpn.nsccsz.cn:44443):"
echo "  1. Upload:  source ~/.config/lineshine/.env && scp -P \"\${LS_PORT:-22}\" $OUT_TAR \"\${LS_USER}@\${LS_HOST}:~/\""
echo "  2. Login:   ssh -p \"\${LS_PORT:-22}\" \"\${LS_USER}@\${LS_HOST}\"   # e.g. 10.39.0.1..8"
echo "  3. Auth:    dlogin && dqueue                                    # required Donau CLI token!"
echo "  4. Unpack:  tar -xzf $(basename "$OUT_TAR") && cd ${BASE}"
echo "  5. Check:   bash scripts/lineshine_preflight.sh && bash scripts/lineshine_build.sh"
echo "  6. Run:     bash scripts/lineshine_donau_trial_1216c.sh --submit-marcelo <YOUR_QUEUE>"
