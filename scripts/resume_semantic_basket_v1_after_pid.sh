#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 TRAINING_PID" >&2
  exit 2
fi

training_pid="$1"
while kill -0 "${training_pid}" 2>/dev/null; do
  sleep 60
done

exec bash /data/xsh/TIGER-main/scripts/run_semantic_basket_v1.sh
