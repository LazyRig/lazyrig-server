#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  printf 'Run ./setup.sh first.\n'
  exit 1
fi
if [ -f .app-update/pending.json ]; then
  .venv/bin/python -B -m lazyrig.app_install --recover
fi
printf 'Starting LazyRig Server...\n'
.venv/bin/python -m lazyrig.mcp_runtime || printf 'Continuing with limited dashboard features.\n' >&2
exec .venv/bin/python -u -m lazyrig --mode openvino --open-browser "$@"
