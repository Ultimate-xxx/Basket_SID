#!/usr/bin/env bash
set -euo pipefail

run_root=/data/xsh/tiger_runs/dual_component_v1.4
mkdir -p "${run_root}/logs"
nohup bash /data/xsh/TIGER-main/scripts/run_dual_component_v1_4.sh \
  > "${run_root}/logs/launcher.log" 2>&1 < /dev/null &
echo $!
