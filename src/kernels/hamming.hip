// Shared by hipcc at build time and CUDA NVRTC at run time.
#ifdef __HIP__
#include <hip/hip_runtime.h>
#endif

#ifndef BK
#define BK 64   // for generic kernel: elements per slab
#endif

#ifndef STRIDE
#define STRIDE (BK + 1)   // padding to reduce bank conflicts for 32/64-bit
#endif

#ifndef ELEM_T
#define ELEM_T unsigned long long
#endif

// Generic kernel: ELEM_T compare
extern "C" __global__
void hamming_tile(
    const ELEM_T* __restrict__ sketches, // [n*k], row-major
    int n, int k,
    int i0, int j0,
    int bw, int bh,
    float* __restrict__ out, // [bw*bh], row-major, ldo = bh
    int only_upper // 1 => only write j>i, 0 => write full tile (including diagonal=0)
){
    const int jj = blockIdx.x * blockDim.x + threadIdx.x; // 0..bh-1
    const int ii = blockIdx.y * blockDim.y + threadIdx.y; // 0..bw-1

    const int i = i0 + ii;
    const int j = j0 + jj;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    ELEM_T* As = reinterpret_cast<ELEM_T*>(smem_raw);
    ELEM_T* Bs = As + (size_t)blockDim.y * (size_t)STRIDE;

    unsigned int diff = 0u;

    const int tpb = blockDim.x * blockDim.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    for (int t0 = 0; t0 < k; t0 += BK) {
        const int bk = min(BK, k - t0);

        // Load A slab: blockDim.y rows × bk cols
        const int totalA = blockDim.y * bk;
        for (int idx = tid; idx < totalA; idx += tpb) {
            const int r = idx / bk;
            const int t = idx - r*bk;

            const int tile_row_base = i0 + (int)blockIdx.y * (int)blockDim.y;
            const int gi = tile_row_base + r;

            ELEM_T val = (ELEM_T)0;
            if ((gi >= i0) && (gi < i0 + bw) && (t0 + t) < k && gi < n) {
                val = sketches[(size_t)gi * (size_t)k + (size_t)(t0 + t)];
            }
            As[(size_t)r * (size_t)STRIDE + (size_t)t] = val;
        }

        // Load B slab: blockDim.x cols × bk rows
        const int totalB = blockDim.x * bk;
        for (int idx = tid; idx < totalB; idx += tpb) {
            const int c = idx / bk;
            const int t = idx - c*bk;

            const int tile_col_base = j0 + (int)blockIdx.x * (int)blockDim.x;
            const int gj = tile_col_base + c;

            ELEM_T val = (ELEM_T)0;
            if ((gj >= j0) && (gj < j0 + bh) && (t0 + t) < k && gj < n) {
                val = sketches[(size_t)gj * (size_t)k + (size_t)(t0 + t)];
            }
            Bs[(size_t)c * (size_t)STRIDE + (size_t)t] = val;
        }

        __syncthreads();

        if (ii < bw && jj < bh) {
            if (!(only_upper && j <= i) && (i != j)) {
                const size_t arow = (size_t)threadIdx.y * (size_t)STRIDE;
                const size_t brow = (size_t)threadIdx.x * (size_t)STRIDE;
                #pragma unroll
                for (int t = 0; t < bk; ++t) {
                    diff += (As[arow + (size_t)t] != Bs[brow + (size_t)t]);
                }
            }
        }

        __syncthreads();
    }

    if (ii < bw && jj < bh) {
        if (!(only_upper && j <= i)) {
            out[(size_t)ii * (size_t)bh + (size_t)jj] =
                (i == j) ? 0.0f : ((float)diff / (float)k);
        }
    }
}

// u16 packed helpers

__device__ __forceinline__ unsigned long long pack_u16x4(const unsigned short* p) {
    return  (unsigned long long)p[0]
         | ((unsigned long long)p[1] << 16)
         | ((unsigned long long)p[2] << 32)
         | ((unsigned long long)p[3] << 48);
}

// counts the nonzero 16-bit lanes of x, i.e. the mismatching sketch ids.
// clearing each lane's top bit first caps the addends at 0x7fff, so the add can never
// carry out of a lane; a byte-wise zero test instead lets a borrow cross the lane
// boundary and report a 0x01 byte as zero, undercounting mismatches.
__device__ __forceinline__ unsigned mismatch_u16x4_from_xor(unsigned long long x) {
    unsigned long long t =
        ((x & 0x7fff7fff7fff7fffULL) + 0x7fff7fff7fff7fffULL) | x;
    return (unsigned)__popcll(t & 0x8000800080008000ULL);
}

#ifndef BK16
#define BK16 64  // number of packed u64 words per slab
#endif

#ifndef STRIDE16
#define STRIDE16 (BK16 + 1)
#endif

extern "C" __global__
void hamming_tile_u16_packed(
    const unsigned short* __restrict__ sketches, // [n*k] u16, row-major
    int n, int k,                                // k in u16 elements
    int i0, int j0,
    int bw, int bh,
    float* __restrict__ out, // [bw*bh], row-major, ldo = bh
    int only_upper
){
    const int jj = blockIdx.x * blockDim.x + threadIdx.x;
    const int ii = blockIdx.y * blockDim.y + threadIdx.y;

    const int i = i0 + ii;
    const int j = j0 + jj;

    const int k4   = (k >> 2);
    const int krem = (k & 3);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned long long* As = reinterpret_cast<unsigned long long*>(smem_raw);
    unsigned long long* Bs = As + (size_t)blockDim.y * (size_t)STRIDE16;

    unsigned int diff = 0u;

    const int tpb = blockDim.x * blockDim.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    for (int t0 = 0; t0 < k4; t0 += BK16) {
        const int bk = min(BK16, k4 - t0);

        const int totalA = blockDim.y * bk;
        for (int idx = tid; idx < totalA; idx += tpb) {
            const int r  = idx / bk;
            const int t  = idx - r*bk;

            const int tile_row_base = i0 + (int)blockIdx.y * (int)blockDim.y;
            const int gi = tile_row_base + r;

            unsigned long long v = 0ULL;
            if ((gi >= i0) && (gi < i0 + bw) && gi < n) {
                const int off = ((t0 + t) << 2);
                const unsigned short* base = sketches + (size_t)gi*(size_t)k + (size_t)off;
                v = pack_u16x4(base);
            }
            As[(size_t)r*(size_t)STRIDE16 + (size_t)t] = v;
        }

        const int totalB = blockDim.x * bk;
        for (int idx = tid; idx < totalB; idx += tpb) {
            const int c  = idx / bk;
            const int t  = idx - c*bk;

            const int tile_col_base = j0 + (int)blockIdx.x * (int)blockDim.x;
            const int gj = tile_col_base + c;

            unsigned long long v = 0ULL;
            if ((gj >= j0) && (gj < j0 + bh) && gj < n) {
                const int off = ((t0 + t) << 2);
                const unsigned short* base = sketches + (size_t)gj*(size_t)k + (size_t)off;
                v = pack_u16x4(base);
            }
            Bs[(size_t)c*(size_t)STRIDE16 + (size_t)t] = v;
        }

        __syncthreads();

        if (ii < bw && jj < bh) {
            if (!(only_upper && j <= i) && (i != j)) {
                const size_t arow = (size_t)threadIdx.y * (size_t)STRIDE16;
                const size_t brow = (size_t)threadIdx.x * (size_t)STRIDE16;

                #pragma unroll
                for (int t = 0; t < bk; ++t) {
                    unsigned long long x = As[arow + (size_t)t] ^ Bs[brow + (size_t)t];
                    diff += mismatch_u16x4_from_xor(x);
                }
            }
        }

        __syncthreads();
    }

    if (krem && ii < bw && jj < bh) {
        if (!(only_upper && j <= i) && (i != j)) {
            const int base = (k4 << 2);
            const unsigned short* ai = sketches + (size_t)i*(size_t)k + (size_t)base;
            const unsigned short* bj = sketches + (size_t)j*(size_t)k + (size_t)base;
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                if (t < krem) diff += (ai[t] != bj[t]);
            }
        }
    }

    if (ii < bw && jj < bh) {
        if (!(only_upper && j <= i)) {
            out[(size_t)ii * (size_t)bh + (size_t)jj] =
                (i == j) ? 0.0f : ((float)diff / (float)k);
        }
    }
}

#ifdef __HIP__
// MI300A, k = 2048. A 16x16 workgroup computes a 64x64 output tile.
// Each slab holds 16 packed words per sample (64 u16 sketch elements).
// Dynamic LDS: 2 panels * 64 rows * 17 words * 8 bytes = 17,408 bytes.
extern "C" __global__
void hamming_tile_u16_4x4_2048(
    const unsigned short* __restrict__ sketches,
    int n, int k,
    int i0, int j0,
    int bw, int bh,
    float* __restrict__ out,
    int only_upper
) {
    using Word = unsigned long long;
    constexpr int K = 2048, B = 16, R = 4, TILE = B * R;
    constexpr int SLAB = 16, S = SLAB + 1;
    const int row = blockIdx.y * TILE, col = blockIdx.x * TILE;
    const int rows = min(TILE, min(bw, n - i0) - row);
    const int cols = min(TILE, min(bh, n - j0) - col);
    // All lanes must reach each barrier, including in partial workgroups.
    if (k != K || rows <= 0 || cols <= 0) return;
    const int gi = i0 + row, gj = j0 + col;
    if (only_upper && gj + cols - 1 <= gi) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    Word* sh = reinterpret_cast<Word*>(smem_raw);
    const int x = threadIdx.x, y = threadIdx.y;
    unsigned diff[R][R] = {};
    #pragma unroll 1
    for (int slab = 0; slab < K / 4; slab += SLAB) {
        // Issue all eight independent loads before writing either panel to LDS.
        Word la[R], lb[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            // Repeat the final valid sample for padding. Only stores are masked.
            const int a = y + r * B;
            const int i = gi + min(a, rows - 1), j = gj + min(a, cols - 1);
            la[r] = pack_u16x4(sketches + (size_t)i * K + 4 * (slab + x));
            lb[r] = pack_u16x4(sketches + (size_t)j * K + 4 * (slab + x));
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int a = y + r * B;
            sh[a * S + x] = la[r];
            sh[(TILE + a) * S + x] = lb[r];
        }
        __syncthreads();
        #pragma unroll 4
        for (int t = 0; t < SLAB; ++t) {
            Word av[R], bv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) av[r] = sh[(y + r * B) * S + t];
            #pragma unroll
            for (int c = 0; c < R; ++c) bv[c] = sh[(TILE + x + c * B) * S + t];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                #pragma unroll
                for (int c = 0; c < R; ++c)
                    diff[r][c] += mismatch_u16x4_from_xor(av[r] ^ bv[c]);
            }
        }
        __syncthreads();
    }

    // An unmasked streaming tile includes the diagonal, where XOR gives zero.
    const bool full = rows == TILE && cols == TILE && (!only_upper || gi + TILE <= gj);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = y + r * B;
        #pragma unroll
        for (int c = 0; c < R; ++c) {
            const int j = x + c * B;
            if (full || (i < rows && j < cols && (!only_upper || gi + i < gj + j)))
                out[(size_t)(row + i) * bh + col + j] = (float)diff[r][c] * (1.0f / K);
        }
    }
}
#endif

// u32 packed
__device__ __forceinline__ unsigned long long pack_u32x2(const unsigned int* p) {
    return  (unsigned long long)p[0]
         | ((unsigned long long)p[1] << 32);
}

__device__ __forceinline__ unsigned mismatch_u32x2_from_xor(unsigned long long x) {
    unsigned mism = 0u;
    mism += ((unsigned int)(x & 0xffffffffULL)) != 0u;
    mism += ((unsigned int)(x >> 32)) != 0u;
    return mism;
}

#ifndef BK32
#define BK32 64  // number of packed u64 words per slab (each word = 2 x u32)
#endif

#ifndef STRIDE32
#define STRIDE32 (BK32 + 1)
#endif

extern "C" __global__
void hamming_tile_u32_packed(
    const unsigned int* __restrict__ sketches, // [n*k] u32, row-major
    int n, int k,                              // k in u32 elements
    int i0, int j0,
    int bw, int bh,
    float* __restrict__ out, // [bw*bh], row-major, ldo = bh
    int only_upper
){
    const int jj = blockIdx.x * blockDim.x + threadIdx.x;
    const int ii = blockIdx.y * blockDim.y + threadIdx.y;

    const int i = i0 + ii;
    const int j = j0 + jj;

    const int k2   = (k >> 1); // k/2 packed words
    const int krem = (k & 1);  // remainder 0..1

    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned long long* As = reinterpret_cast<unsigned long long*>(smem_raw);
    unsigned long long* Bs = As + (size_t)blockDim.y * (size_t)STRIDE32;

    unsigned int diff = 0u;

    const int tpb = blockDim.x * blockDim.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    for (int t0 = 0; t0 < k2; t0 += BK32) {
        const int bk = min(BK32, k2 - t0);

        const int totalA = blockDim.y * bk;
        for (int idx = tid; idx < totalA; idx += tpb) {
            const int r = idx / bk;
            const int t = idx - r * bk;

            const int tile_row_base = i0 + (int)blockIdx.y * (int)blockDim.y;
            const int gi = tile_row_base + r;

            unsigned long long v = 0ULL;
            if ((gi >= i0) && (gi < i0 + bw) && gi < n) {
                const int off = ((t0 + t) << 1); // *2 u32
                const unsigned int* base = sketches + (size_t)gi * (size_t)k + (size_t)off;
                v = pack_u32x2(base);
            }
            As[(size_t)r * (size_t)STRIDE32 + (size_t)t] = v;
        }

        const int totalB = blockDim.x * bk;
        for (int idx = tid; idx < totalB; idx += tpb) {
            const int c = idx / bk;
            const int t = idx - c * bk;

            const int tile_col_base = j0 + (int)blockIdx.x * (int)blockDim.x;
            const int gj = tile_col_base + c;

            unsigned long long v = 0ULL;
            if ((gj >= j0) && (gj < j0 + bh) && gj < n) {
                const int off = ((t0 + t) << 1); // *2 u32
                const unsigned int* base = sketches + (size_t)gj * (size_t)k + (size_t)off;
                v = pack_u32x2(base);
            }
            Bs[(size_t)c * (size_t)STRIDE32 + (size_t)t] = v;
        }

        __syncthreads();

        if (ii < bw && jj < bh) {
            if (!(only_upper && j <= i) && (i != j)) {
                const size_t arow = (size_t)threadIdx.y * (size_t)STRIDE32;
                const size_t brow = (size_t)threadIdx.x * (size_t)STRIDE32;

                #pragma unroll
                for (int t = 0; t < bk; ++t) {
                    unsigned long long x = As[arow + (size_t)t] ^ Bs[brow + (size_t)t];
                    diff += mismatch_u32x2_from_xor(x);
                }
            }
        }

        __syncthreads();
    }

    if (krem && ii < bw && jj < bh) {
        if (!(only_upper && j <= i) && (i != j)) {
            const int base = (k2 << 1); // 2*k2
            const unsigned int* ai = sketches + (size_t)i * (size_t)k + (size_t)base;
            const unsigned int* bj = sketches + (size_t)j * (size_t)k + (size_t)base;
            diff += (ai[0] != bj[0]);
        }
    }

    if (ii < bw && jj < bh) {
        if (!(only_upper && j <= i)) {
            out[(size_t)ii * (size_t)bh + (size_t)jj] =
                (i == j) ? 0.0f : ((float)diff / (float)k);
        }
    }
}
