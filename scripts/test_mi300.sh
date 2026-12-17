#!/usr/bin/env bash
# Build and compare both native AMD programs in the current GPU allocation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DARTUNIFRAC_GPU_ARCH="${DARTUNIFRAC_GPU_ARCH:-gfx942}"
blas="${DARTUNIFRAC_BLAS:-openblas-system}"
if [[ -z "${HIPCC:-}" ]]; then
    if [[ -x "${ROCM_PATH:-/opt/rocm}/bin/hipcc" ]]; then
        HIPCC="${ROCM_PATH:-/opt/rocm}/bin/hipcc"
    else
        HIPCC="$(command -v hipcc || true)"
    fi
fi
if [[ -z "$HIPCC" ]] || ! command -v "$HIPCC" >/dev/null; then
    echo "Missing hipcc. Load the ROCm development module or set ROCM_PATH." >&2
    exit 1
fi
export HIPCC
if [[ -z "${ROCM_PATH:-}" ]]; then
    ROCM_PATH="$(cd "$(dirname "$(command -v "$HIPCC")")/.." && pwd)"
fi
export ROCM_PATH
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
echo "Building for $DARTUNIFRAC_GPU_ARCH with $HIPCC and $blas"
cargo +"${DARTUNIFRAC_TOOLCHAIN:-nightly}" build --release --locked --bins \
    --features "stdsimd,rocm,$blas"
args=(--bin-dir "$CARGO_TARGET_DIR/release")
if command -v zstd >/dev/null; then
    args+=(--streaming)
else
    echo "No zstd CLI found. Skipping compressed streaming checks." >&2
fi
python3 scripts/validate_rocm.py "${args[@]}"
