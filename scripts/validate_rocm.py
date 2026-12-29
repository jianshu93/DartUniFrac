#!/usr/bin/env python3
"""Compare ROCm and automatic CPU fallback results from the same DartUniFrac build."""

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DART = "dartunifrac-rocm"
STRIPED = "striped_unifrac-rocm"


def boundary_table(path, n):
    """Give each sample a distinct, nonempty presence mask across tile boundaries."""
    with path.open("w") as table:
        samples = range(1, n + 1)
        print("#OTUID", *(f"S{i}" for i in samples), sep="\t", file=table)
        for bit in range(n.bit_length()):
            counts = ((i + bit + 1) if i & (1 << bit) else 0 for i in samples)
            print(f"T{bit + 1}", *counts, sep="\t", file=table)


def read_matrix(path, n):
    if path.suffix == ".zst":
        data = subprocess.check_output(["zstd", "-dc", str(path)]).decode()
    else:
        data = path.read_text()
    rows = [line.split("\t") for line in data.splitlines()]
    if len(rows) != n + 1 or any(len(row) != n + 1 for row in rows):
        raise ValueError(f"{path.name} expected a {n} by {n} matrix with labels")
    names = rows[0][1:]
    if len(set(names)) != n or names != [row[0] for row in rows[1:]]:
        raise ValueError(f"{path.name} has duplicate or inconsistent sample labels")
    matrix = [list(map(float, row[1:])) for row in rows[1:]]
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if not math.isfinite(value) or not -1e-5 <= value <= 1.00001:
                raise ValueError(f"{path.name} invalid distance [{i},{j}] = {value}")
            if value != matrix[j][i] or (i == j and value != 0):
                raise ValueError(f"{path.name} symmetry or diagonal error at [{i},{j}]")
    return names, matrix


def run(binary, args, path, n, cpu=False, kernel="auto"):
    cmd = [str(binary), *args, "-T", "2", "-o", str(path)]
    env = dict(os.environ, RUST_LOG="info", DARTUNIFRAC_ROCM_KERNEL=kernel)
    if cpu:
        # Hide GPUs only in the reference subprocess. Preserve the job allocation.
        env["HIP_VISIBLE_DEVICES"] = "-1"
    # Exercise multi-tile assembly without allocating a large matrix.
    if binary.name == DART and args[args.index("-s") + 1] == "2048":
        env["DARTUNIFRAC_ROCM_TILE_ROWS"] = "65"
    else:
        env.pop("DARTUNIFRAC_ROCM_TILE_ROWS", None)
    result = subprocess.run(cmd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, timeout=180)
    log = result.stderr
    if result.returncode:
        raise RuntimeError(f"{' '.join(cmd)} exited {result.returncode}\n{log}")
    if cpu:
        if binary.name == STRIPED:
            marker = "Using CPU striped implementation"
        elif "--gpu-streaming" in args:
            marker = "Falling back to CPU streaming"
        else:
            marker = "pairwise distances (CPU)"
        if marker not in log or "ROCm HIP completed " in log:
            raise RuntimeError(f"Could not verify CPU fallback for {' '.join(cmd)}\n{log}")
    if not cpu and ("ROCm HIP completed " not in log or "falling back" in log.lower()):
        raise RuntimeError(f"Could not verify ROCm execution for {' '.join(cmd)}\n{log}")
    if not cpu:
        if binary.name == DART:
            bits = args[args.index("--bbits") + 1]
            k = args[args.index("-s") + 1]
            if kernel == "auto" and bits == "16" and k == "2048":
                kernels = ["hamming_tile_u16_4x4_2048"]
            else:
                kernels = ["hamming_tile" + (f"_u{bits}_packed" if bits != "64" else "")]
        elif "--weighted" in args:
            kernels = ["unifrac_weighted_diag_accum_minsum_bitset_f32",
                       "unifrac_weighted_diag_normalize_f32"]
        else:
            kernels = ["unifrac_unweighted_tile_u64"]
        for name in kernels:
            if f"ROCm HIP completed {name} on device " not in log:
                raise RuntimeError(f"Missing execution of {name}\n{log}")
    return read_matrix(path, n)


def compare(label, expected, actual, atol):
    names, cpu = expected
    if names != actual[0]:
        raise ValueError(f"{label} changed sample order or names")
    gpu = actual[1]
    error, i, j = max((abs(value - gpu[i][j]), i, j)
                      for i, row in enumerate(cpu) for j, value in enumerate(row))
    if error > atol:
        raise ValueError(f"{label} {names[i]} vs {names[j]} CPU={cpu[i][j]} "
                         f"GPU={gpu[i][j]} exceeds absolute tolerance {atol}")
    print(f"PASS {label}   max |GPU - CPU| = {error:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "target" / "release",
                        help="directory containing both ROCm executables")
    parser.add_argument("--streaming", action="store_true",
                        help="also check compressed GPU tiles (requires zstd CLI)")
    opts = parser.parse_args()
    if opts.streaming and not shutil.which("zstd"):
        parser.error("--streaming requires the zstd executable")
    for binary in (DART, STRIPED):
        if not (opts.bin_dir / binary).is_file():
            parser.error(f"missing {opts.bin_dir / binary}")

    with tempfile.TemporaryDirectory(prefix="dartunifrac-") as temp:
        tmp = Path(temp)
        boundary_table(tmp / "boundary.tsv", 67)
        boundary_table(tmp / "large.tsv", 133)
        # Add T8 for the eighth bit of the larger fixture's presence masks.
        tree8 = tmp / "eight.nwk"
        tree7 = (DATA / "test.nwk").read_text().strip().rstrip(";")
        tree8.write_text(f"({tree7}:0.1,T8:0.2);\n")
        biom = (6, DATA / "ASVs_aligned.tre", "--biom", DATA / "ASVs_counts.biom")
        boundary = (67, DATA / "test.nwk", "--input", tmp / "boundary.tsv")
        large = (133, tree8, "--input", tmp / "large.tsv")
        all_widths = (16, 32, 64, None)
        fixtures = [
            (biom, 3072, all_widths),
            (boundary, 3073, all_widths),
            (biom, 2048, (16,)),
            (boundary, 2048, (16,)),
            (large, 2048, (16,)),
        ]
        comparisons = 0
        for (n, tree, flag, table), k, widths in fixtures:
            for mode in ("unweighted", "weighted"):
                inputs = ["-t", str(tree), flag, str(table)]
                if mode == "weighted":
                    inputs.append("--weighted")
                for bits in widths:
                    if bits:
                        binary = opts.bin_dir / DART
                        label = f"DMH {mode} n={n} k={k} u{bits}"
                        args = inputs + ["-m", "dmh", "-s", str(k), "--bbits", str(bits),
                                         "--seed", "1337"]
                        # Mismatch counts divided by 2048 are exactly representable.
                        atol = 0.0 if k == 2048 else 1e-6
                    else:
                        binary = opts.bin_dir / STRIPED
                        label = f"striped {mode} n={n}"
                        args = inputs
                        atol = 1e-5  # GPU f32 accumulation vs CPU f64.
                    prefix = tmp / label.replace(" ", "_")
                    cpu = run(binary, args, prefix.with_suffix(".cpu.tsv"), n, cpu=True)
                    if opts.streaming and bits:
                        path = prefix.with_suffix(".cpu.tsv.zst")
                        fallback = run(binary, args + ["--gpu-streaming"], path, n, cpu=True)
                        if fallback != cpu:
                            raise ValueError(f"{label} CPU streaming fallback changed the matrix")
                    variants = ("auto", "legacy") if k == 2048 and bits == 16 else ("auto",)
                    for kernel in variants:
                        case = f"{label} {kernel}" if bits else label
                        path = prefix.with_suffix(f".{kernel}.tsv")
                        gpu = run(binary, args, path, n, kernel=kernel)
                        compare(case, cpu, gpu, atol)
                        comparisons += 1
                        if opts.streaming and bits:
                            rows, cols = ("65", "71") if k == 2048 else ("5", "17")
                            tiles = ["--gpu-streaming", "--tile-rows", rows, "--tile-cols", cols]
                            path = prefix.with_suffix(f".{kernel}.tsv.zst")
                            streamed = run(binary, args + tiles, path, n, kernel=kernel)
                            compare(case + " streaming", cpu, streamed, atol)
                            comparisons += 1

    print(f"All {comparisons} matrix comparisons passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"FAIL {exc}")
