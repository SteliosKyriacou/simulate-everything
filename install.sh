#!/usr/bin/env bash
# Install simulate once and use it from any folder (like `claude`).
#
#   ./install.sh                 # venv in <repo>/.venv, editable install, Lean 4 + Mathlib, launcher in ~/.local/bin
#   ./install.sh --no-lean       # skip the Lean toolchain (proofs are then written but not checked)
#   ./install.sh --venv DIR --bin-dir DIR
#
# Editable install: `git pull` in this repo updates the `simulate` command. Re-run to repair/upgrade.
# Uninstall: rm ~/.local/bin/simulate (and <repo>/.venv, <repo>/lean/.lake, ~/.elan if you like).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$REPO/.venv"
BIN_DIR="$HOME/.local/bin"
LEAN=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --no-lean) LEAN=0; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
say() { printf '\033[1;34m[simulate-install]\033[0m %s\n' "$*"; }

# ---- python >= 3.10
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$(command -v "$c")"; break; fi
done
[[ -n "$PY" ]] || { echo "need Python >= 3.10"; exit 1; }

# ---- venv + package
if [[ ! -x "$VENV/bin/python" ]]; then
  say "creating venv $VENV ($("$PY" --version))"
  "$PY" -m venv "$VENV"
fi
VPY="$VENV/bin/python"
"$VPY" -m pip install -q --upgrade pip
if ! "$VPY" -c 'import torch' 2>/dev/null; then
  if command -v nvidia-smi >/dev/null; then
    say "installing PyTorch (CUDA 12.6 wheels)"
    "$VPY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cu126
  else
    say "installing PyTorch (CPU wheels)"
    "$VPY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  fi
fi
say "installing simulate (editable) from $REPO"
"$VPY" -m pip install -q -e "$REPO[dev,fem]"

# ---- Lean 4 + Mathlib (proof checking)
if [[ $LEAN == 1 ]]; then
  export PATH="$HOME/.elan/bin:$PATH"
  if ! command -v lake >/dev/null; then
    say "installing elan (Lean toolchain manager) into ~/.elan"
    curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o /tmp/elan-init-$$.sh
    sh /tmp/elan-init-$$.sh -y --default-toolchain none --no-modify-path
    rm -f /tmp/elan-init-$$.sh
  fi
  cd "$REPO/lean"
  if [[ ! -f lean-toolchain ]]; then
    say "pinning the Lean toolchain to Mathlib's current one"
    curl -sSfL https://raw.githubusercontent.com/leanprover-community/mathlib4/master/lean-toolchain -o lean-toolchain
  fi
  say "Lean toolchain: $(cat lean-toolchain)"
  [[ -f lake-manifest.json ]] || lake update
  say "downloading the prebuilt Mathlib cache (several GB, once)"
  lake exe cache get
  say "building the simulate Lean library (core theorems + verified solver library)"
  lake build 2>&1 | { grep -v "designed for use with the module system" || true; }
  cd "$REPO"
fi

# ---- launcher on PATH
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/simulate" <<EOF
#!/usr/bin/env bash
# simulate launcher (installed by $REPO/install.sh)
export PATH="\$HOME/.elan/bin:\$PATH"
exec "$VENV/bin/simulate" "\$@"
EOF
chmod +x "$BIN_DIR/simulate"
say "launcher: $BIN_DIR/simulate"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) say "add to your shell rc:  export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
"$BIN_DIR/simulate" doctor || true
say "done — try:  cd /anywhere && simulate new my-sim --prompt \"2-D heat equation in a fin, gradients w.r.t. the profile\""
