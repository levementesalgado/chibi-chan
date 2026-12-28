#!/usr/bin/env bash
# Fluxo de execução na máquina remota (Muse: Linux x86_64, 4 cores AVX-512, 7,8 GiB).
#
# Uso:
#   bash train/scripts/muse.sh setup          # cria .venv + baixa/prepara corpus + tokenizer + tokens
#   bash train/scripts/muse.sh bench          # roda 20 steps de poc/mid/large e imprime tok/s
#   bash train/scripts/muse.sh train --preset mid --steps 2000 --batch-size 2 --grad-accum 16 --grad-checkpointing --out artifacts/mid
set -euo pipefail
cd "$(dirname "$0")/../.."

PY="${PYTHON:-python3}"
VENV=".venv"
VPY="$VENV/bin/python"

setup() {
  if [ ! -x "$VPY" ]; then
    echo "== criando venv com $PY =="
    "$PY" -m venv "$VENV"
    "$VPY" -m pip install --upgrade pip >/dev/null
  fi
  if ! "$VPY" -c "import torch, tokenizers, numpy" >/dev/null 2>&1; then
    echo "== instalando dependências (requirements.txt) =="
    "$VPY" -m pip install -r train/requirements.txt
  fi
  if [ ! -f artifacts/tokenizer/tokenizer-16384.json ]; then
    echo "== dados: Carolina (amostra) =="
    "$VPY" train/scripts/fetch_carolina.py
    "$VPY" train/scripts/prepare_corpus.py
    "$VPY" train/scripts/train_tokenizer.py --vocab 16384
    "$VPY" train/scripts/tokenize_corpus.py
  else
    echo "== dados/tokenizer já prontos =="
  fi
}

require_ready() {
  if [ ! -x "$VPY" ] || [ ! -f artifacts/data/tokens.bin ]; then
    echo "rode primeiro: bash train/scripts/muse.sh setup" >&2
    exit 1
  fi
}

cmd="${1:-bench}"
case "$cmd" in
  setup)
    setup
    ;;
  bench)
    require_ready
    for preset in poc mid large; do
      echo "===== bench preset=$preset ====="
      "$VPY" train/scripts/train_lm.py --preset "$preset" --steps 20 \
        --batch-size 2 --grad-accum 4 --grad-checkpointing \
        --out "artifacts/bench_$preset"
    done
    ;;
  train)
    require_ready
    shift
    exec "$VPY" train/scripts/train_lm.py "$@"
    ;;
  *)
    echo "uso: $0 {setup|bench|train [args...]}" >&2
    exit 2
    ;;
esac
