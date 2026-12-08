#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$DASE_ROOT"
device="${1:-cuda}"
case "$device" in cuda|cpu) ;; *) printf 'Expected cuda or cpu\n' >&2; exit 2;; esac
bootstrap_python="${BOOTSTRAP_PYTHON:-python3}"
if [[ ! -x .runtime/bootstrap/bin/uv ]]; then
    "$bootstrap_python" -m pip install --target .runtime/bootstrap uv==0.13.13
fi
uv=.runtime/bootstrap/bin/uv
if [[ ! -x ".venv-$device/bin/python" ]]; then
    "$uv" venv ".venv-$device" --python 3.12
fi
".venv-$device/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Expected Python 3.12"'
if [[ "$device" == cuda ]] && ! ".venv-cuda/bin/python" - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    matches = version("nvidia-cublas-cu12") == "12.8.3.14" and version("nvidia-cudnn-cu12") == "9.7.1.26"
except PackageNotFoundError:
    matches = False
raise SystemExit(0 if matches else 1)
PY
then
    # Fetch these two large locked wheels directly from PyPI to avoid a slow mirror.
    mkdir -p .runtime/wheels
    wheels=()
    pids=()
    while read -r digest url; do
        wheel=".runtime/wheels/${url##*/}"
        wheels+=("$wheel")
        (
            if ! printf '%s  %s\n' "$digest" "$wheel" | sha256sum -c --status; then
                if ! printf '%s  %s\n' "$digest" "$wheel.part" | sha256sum -c --status; then
                    curl -fLsS --retry 3 --continue-at - "$url" --output "$wheel.part"
                    printf '%s  %s\n' "$digest" "$wheel.part" | sha256sum -c
                fi
                mv "$wheel.part" "$wheel"
            fi
        ) &
        pids+=("$!")
    done < config/cuda-wheels.txt
    for pid in "${pids[@]}"; do wait "$pid"; done
    "$uv" pip install --python ".venv-$device/bin/python" --no-deps "${wheels[@]}"
fi
"$uv" pip sync --index-strategy unsafe-best-match --python ".venv-$device/bin/python" "requirements-$device.lock"
