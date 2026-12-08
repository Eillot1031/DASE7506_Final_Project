#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$DASE_ROOT"
bash scripts/setup.sh cuda
.venv-cuda/bin/python -m src.cli download
.venv-cuda/bin/python -m src.cli run --split test --out runs/reproduced
.venv-cuda/bin/python -m src.analyze runs/reproduced --out runs/recomputed
