# DartUniFrac for AMD Instinct MI300A

The optional `rocm` feature builds `dartunifrac-rocm` and `striped_unifrac-rocm` on Linux. Both programs use native HIP kernels. The default GPU target is `gfx942`.

Both programs automatically use the CPU when HIP reports no visible GPUs or device discovery fails. The ROCm runtime (`libamdhip64`) must still be installed for these binaries to start. Once a GPU is selected, computation errors are reported to the caller.

## Build and check on the MI300A node

Use a GPU allocation with ROCm development tools, Rust nightly, GCC and G++, Git, CMake, pkg-config and Python 3.8 or newer. Run these commands from the root of the `DartUniFrac-GPU` checkout. Adjust the module name and path for your cluster.

```bash
module load rocm/7.0.0
export ROCM_PATH=/opt/rocm-7.0.0
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
DARTUNIFRAC_BLAS=intel-mkl-static bash scripts/test_mi300.sh
```

The BLAS feature is for the host PCoA dependency. Use the same BLAS feature as your working build. The script defaults to `openblas-system` if you have system OpenBLAS development files. You can also use `openblas-static`. For a different ROCm installation, set `ROCM_PATH` or `HIPCC`. If needed, run `rustup toolchain install nightly --profile minimal` first. The first build needs access to the pinned Git and Cargo dependencies or a populated cache.

The script builds both programs and checks each HIP run against a CPU reference. It sets `HIP_VISIBLE_DEVICES=-1` only for the reference subprocess and checks that the program selected the CPU automatically. It verifies kernel completion after synchronization, sample order, symmetry, diagonal, finite values and numerical agreement. Expect **52 GPU comparisons** with the `zstd` executable installed or **28 GPU comparisons** without it. With `zstd`, the script also checks that CPU streaming fallback exactly matches the in-memory CPU matrix. The tests include 6, 67 and 133 samples, 65-row host tiles, rectangular streaming tiles, weighted and unweighted distances, all three sketch widths, lengths 2048, 3072 and 3073, and both striped modes. The 2048-element u16 cases require exact numeric equality in the output. Other tolerances are 1e-6 for DartUniFrac and 1e-5 for striped distances.

For separate build and compute nodes, run the build on a compatible Linux machine with HIP development tools and run validation inside the GPU allocation.

```bash
DARTUNIFRAC_GPU_ARCH=gfx942 cargo +nightly build --release --locked --bins \
  --features intel-mkl-static,stdsimd,rocm
python3 scripts/validate_rocm.py --streaming
```

Omit `--streaming` if the zstd CLI is unavailable. The executable embeds HIP code objects at build time. Rebuild after changing `DARTUNIFRAC_GPU_ARCH`. Build the `rocm`, `cuda` and `metal` features separately.

## Compare both kernels on the AG/EMP data

From the repository root, substitute the paths to your tree, BIOM table and saved CPU reference. The reference should use the same parameters as the comparison script.

```bash
bash scripts/compare_mi300.sh \
  ag_emp.tre ag_emp_even500.biom ag_emp_dart_cpu.txt
```

This uses the newly built executable in the source tree. It runs legacy 32×8 and automatic 4×4 register tiling with the same host code, weighted DMH, 2048 elements, 16-bit IDs and seed 1337. Both results must match the supplied CPU file byte for byte. The script creates a fresh directory in the working directory and keeps both logs and the new matrix as `auto.txt`. It deletes its temporary legacy matrix once verified. Allow space for one additional full text matrix. If a check fails, the failed output stays in that directory for inspection.

To run only the new path with your preferred output name, use

```bash
RUST_LOG=info DARTUNIFRAC_ROCM_KERNEL=auto \
  ./target/release/dartunifrac-rocm \
  -t ag_emp.tre -b ag_emp_even500.biom --weighted -m dmh \
  -s 2048 --bbits 16 --seed 1337 -o ag_emp_dart_rocm_4x4.txt
cmp ag_emp_dart_cpu.txt ag_emp_dart_rocm_4x4.txt
```

Look for `ROCm HIP completed hamming_tile_u16_4x4_2048` with `block 16x16, LDS 17408 bytes`. Each active GPU prints accumulated wall times for setup, launches including HIP synchronization, downloads and host assembly. Workers run concurrently. Use `pairwise distances (GPU) in ... ms` as the overall stage time. File formatting and writing happen afterwards. Repeat representative runs before drawing performance conclusions.

## Implementation

- For u16 sketches of length 2048 the new HIP kernel computes 4×4 distances per thread. A 16×16 workgroup covers a 64×64 output tile. Each slab holds 16 packed 64-bit words per sample with one padding word in shared memory. Partial tiles have guarded loads and stores. In-memory launches skip workgroups wholly below the strict upper triangle. Streaming launches compute both halves.
- In-memory workers borrow the input sketches, process larger jobs first and reuse scratch buffers. Each job owns nonoverlapping matrix segments. Rayon normalizes weighted distances and mirrors the upper triangle with a blocked 32×32 CPU transpose. Partial tiles transfer only the used part of the device buffer. These host changes are shared by the ROCm and CUDA paths. The CUDA kernels and launch geometry are unchanged.
- The base Hamming kernels remain available for u16, u32 and u64 sketches. The original CPU tree traversal, sketching, weighted transformation and output formats are retained. With `--gpu-streaming`, a missing GPU selects the CPU streaming writer and keeps the compressed `.zst` output. The `--streaming` option uses this writer without probing HIP.
- The included `striped_unifrac-rocm` handles unweighted and normalized weighted striped distances. The weighted path uses one device with a full f32 matrix. Generalized, variance-adjusted and raw-count weighted modes use the CPU.

## Runtime settings

| Variable | Effect |
| --- | --- |
| `DARTUNIFRAC_ROCM_KERNEL=auto` | Default. Select the optimized kernel only for u16 and length 2048. |
| `DARTUNIFRAC_ROCM_KERNEL=legacy` | Select the old Hamming kernel with the same host code. |
| `DARTUNIFRAC_ROCM_BLOCK_X=32` or `64` | Controls only the legacy kernels. Defaults to 32 for u16 and 64 for other widths. The new kernel always uses 16×16. |
| `DARTUNIFRAC_ROCM_TILE_ROWS` | Reduce the in-memory host tile side for testing or memory limits. Range 1 through 8192, capped at 4096 for one device and 8192 for several devices. Avoid very small values on large matrices because the number of tile jobs grows quadratically. Streaming has its own `--tile-rows` and `--tile-cols`. |
| `UNIFRAC_ROCM_BRANCH_BATCH` | Weighted striped branch batch size, default 2048. |

## Standalone benchmark

The original isolated benchmark is in `bench/mi300a_tile_bench.hip`. From the source directory run

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx942 bench/mi300a_tile_bench.hip -o tilebench
./tilebench 8192 7
```

The benchmark times full off-diagonal panels on one device. The application also processes diagonal and partial tiles, transfers the results and assembles the matrix on the host. Use the application logs to measure that full stage.

A weighted DMH run on four MI300A devices using ROCm 7.0.0, 50,085 samples, 2,048 sketch elements, 16-bit IDs and seed 1337 produced byte-identical text matrices for the tiled kernel, the original packed kernel and the CPU reference.
