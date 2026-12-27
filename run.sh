#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
PHASE="${PHASE:-all}"
PRESET="${PRESET:-small}"
CONFIG="${CONFIG:-}"
MODEL="${MODEL:-output/zydra-v2-full}"
EXTRA_ARGS=(${EXTRA_ARGS:-})

if [[ "$PHASE" == "install" || "$PHASE" == "all" ]]; then
  echo "[run.sh] Memasang dependensi..."
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install -r requirements.txt
fi

COMMON=()
[[ -n "$CONFIG" ]] && COMMON+=(--config "$CONFIG")
[[ -n "$PRESET" && -z "$CONFIG" ]] && COMMON+=(--preset "$PRESET")

case "$PHASE" in
  install) ;;
  download)
    "$PYTHON" -m zydra ${COMMON[@]+"${COMMON[@]}"} download ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    ;;
  prepare)
    "$PYTHON" -m zydra ${COMMON[@]+"${COMMON[@]}"} prepare ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    ;;
  train)
    "$PYTHON" -m zydra ${COMMON[@]+"${COMMON[@]}"} train ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    ;;
  all)
    "$PYTHON" -m zydra ${COMMON[@]+"${COMMON[@]}"} train ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    ;;
  eval)
    "$PYTHON" -m zydra ${COMMON[@]+"${COMMON[@]}"} eval --model "$MODEL" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    ;;
  chat)
    "$PYTHON" chat.py --model "$MODEL" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    ;;
  *)
    echo "PHASE tidak dikenal: $PHASE (install|download|prepare|train|all|eval|chat)" >&2
    exit 1
    ;;
esac
