#!/usr/bin/env bash
# A/B test the two ROCm kernels using the same v2 executable and CPU reference.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: bash $0 TREE BIOM CPU_MATRIX" >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bin="${CARGO_TARGET_DIR:-$root/target}/release/dartunifrac-rocm"
if [[ ! -x "$bin" ]]; then
    echo "Build dartunifrac-rocm first. Could not find $bin" >&2
    exit 1
fi
for path in "$@"; do
    if [[ ! -f "$path" || ! -r "$path" ]]; then
        echo "Cannot read $path" >&2
        exit 1
    fi
done
if [[ -n "${ROCM_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
out="$(mktemp -d ./mi300-compare.XXXXXXXX)"
echo "Saving results in $out"
export RUST_LOG=info DARTUNIFRAC_ROCM_BLOCK_X=32
unset DARTUNIFRAC_ROCM_TILE_ROWS
for variant in legacy auto; do
    expected=hamming_tile_u16_packed
    if [[ "$variant" == auto ]]; then
        expected=hamming_tile_u16_4x4_2048
    fi
    echo "Running $variant ($expected)"
    DARTUNIFRAC_ROCM_KERNEL="$variant" "$bin" \
        -t "$1" -b "$2" --weighted -m dmh -s 2048 --bbits 16 --seed 1337 \
        -o "$out/$variant.txt" 2>&1 | tee "$out/$variant.log"
    if ! grep -Fq "ROCm HIP completed $expected on device " "$out/$variant.log"; then
        echo "No completion marker for $expected" >&2
        exit 1
    fi
    cmp "$out/$variant.txt" "$3"
    echo "PASS $variant matches the CPU reference byte for byte"
    # Remove only our own verified baseline before creating the new matrix.
    if [[ "$variant" == legacy ]]; then
        rm "$out/legacy.txt"
    fi
done
echo "Pairwise stage timings (including setup, transfers and matrix assembly)"
grep -HF 'pairwise distances (GPU) in ' "$out/legacy.log" "$out/auto.log"
echo "Verified matrix saved in $out/auto.txt"
