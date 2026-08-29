#!/usr/bin/env bash
set -euo pipefail

artifact="${1:?artifact path required}"
process_id="${2:?process id required}"
while [[ ! -f "${artifact}" ]]; do
  sleep 5
done
if kill -0 "${process_id}" 2>/dev/null; then
  kill -INT "${process_id}"
fi
