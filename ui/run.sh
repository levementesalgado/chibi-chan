#!/usr/bin/env bash
# Compila a cdylib Rust + o protótipo Swing e roda com C2 + ZGC e FFM (Panama).
# Uso:
#   bash ui/run.sh                       # abre a janela
#   SMOKE=1 bash ui/run.sh               # só testa a ponte FFM e imprime JSON (sem GUI)
#   bash ui/run.sh /caminho/do/modelo   # diretório com model.safetensors + config.json + tokenizer.json
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
LIB="$ROOT/infer/target/release/libchibi_infer.so"
MODEL="${1:-}"
if [ -z "$MODEL" ]; then
  # prefere sempre o modelo de conversa mais novo; nunca o corpus antigo de texto geral
  for cand in "$ROOT/artifacts/chat_model" "$ROOT/artifacts/chat_poc_v2" "$ROOT/artifacts/chat_poc"; do
    if [ -f "$cand/model.safetensors" ]; then MODEL="$cand"; break; fi
  done
fi
if [ -z "$MODEL" ]; then
  echo "nenhum modelo de conversa exportado encontrado; rode train/scripts/export_model.py" >&2
  exit 1
fi

echo "== cargo build (cdylib) =="
cargo build --release --manifest-path "$ROOT/infer/Cargo.toml"

echo "== javac =="
mkdir -p "$ROOT/ui/build"
javac -d "$ROOT/ui/build" "$ROOT"/ui/src/*.java

JVM_FLAGS=(-XX:+UseZGC -XX:+TieredCompilation --enable-native-access=ALL-UNNAMED)
if [ "${SMOKE:-0}" = "1" ]; then
  java "${JVM_FLAGS[@]}" -cp "$ROOT/ui/build" ChibiUI --smoke "$LIB" "$MODEL"
else
  exec java "${JVM_FLAGS[@]}" -cp "$ROOT/ui/build" ChibiUI "$LIB" "$MODEL"
fi
