// Standalone HIP microbenchmark for DartUniFrac (DartUniFrac-GPU ed75077).
// Build on the MI300A node:
// hipcc -O3 -std=c++17 --offload-arch=gfx942 mi300a_tile_bench.hip -o tilebench
// Run: ./tilebench 8192 7     (or ./tilebench 1024 3 for a quick check)
// Uses visible GPU 0 only. Does not access data files or modify DartUniFrac.
// Kernel times exclude copies, weighted transform, scattering and TSV output.
// Fixed-size variants cover only full off-diagonal panels at k = 2048.
// Compile-time BK is the number of packed 64-bit words, each containing 4 IDs.
// The baseline and packed helpers come from the project under this license.
/*
BSD 3-Clause License

Copyright (c) 2025, biocore
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#include <hip/hip_runtime.h>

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

// Fixed-k fast path for full off-diagonal panels only. There are two disjoint
// panels of n sample sketches each. n must be divisible by BX*C and BY*R.
// Neighboring x lanes own consecutive output columns for each register.
template<int BX, int BY, int R, int C, int BK>
__global__ void tiled(const unsigned short* __restrict__ sketches,
                      float* __restrict__ out, int n) {
    using Word = unsigned long long;
    constexpr int K = 2048;
    constexpr int H = BY * R, W = BX * C, S = BK + 1, NT = BX * BY;
    static_assert(K % (4 * BK) == 0 && (H + W) * BK % NT == 0,
                  "slabs must divide evenly");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Word* sh = reinterpret_cast<Word*>(smem_raw);
    const int x = threadIdx.x, y = threadIdx.y, tid = y * BX + x;
    const int row = blockIdx.y * H, col = blockIdx.x * W;
    unsigned diff[R][C] = {};
    #pragma unroll 1
    for (int slab = 0; slab < K / 4; slab += BK) {
        #pragma unroll
        for (int p = tid; p < (H + W) * BK; p += NT) {
            const int a = p / BK, t = p % BK;
            const int sample = a < H ? row + a : n + col + a - H;
            sh[a * S + t] = pack_u16x4(sketches + (size_t)sample * K + 4 * (slab + t));
        }
        __syncthreads();
        #pragma unroll 4
        for (int t = 0; t < BK; ++t) {
            Word av[R], bv[C];
            #pragma unroll
            for (int r = 0; r < R; ++r) av[r] = sh[(y + r * BY) * S + t];
            #pragma unroll
            for (int c = 0; c < C; ++c) bv[c] = sh[(H + x + c * BX) * S + t];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                #pragma unroll
                for (int c = 0; c < C; ++c)
                    diff[r][c] += mismatch_u16x4_from_xor(av[r] ^ bv[c]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int c = 0; c < C; ++c)
            out[(size_t)(row + y + r * BY) * n + col + x + c * BX] =
                (float)diff[r][c] * (1.0f / K);
    }
}
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define HIP_CHECK(call) do { hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "%s failed at line %d: %s\n", #call, __LINE__, hipGetErrorString(status_)); \
        std::exit(1); \
    } } while (0)

using LaunchFn = void (*)(const unsigned short*, float*, int);
struct Test {
    const char* label;
    int bx, by, rows, cols, bk, lds;
    LaunchFn launch;
    std::vector<float> times;
};

// Match the current DartUniFrac packed kernel on a full tile above the diagonal.
static void original(const unsigned short* in, float* out, int n) {
    hamming_tile_u16_packed<<<dim3(n / 32, n / 8), dim3(32, 8), 20800>>>(
        in, 2 * n, 2048, 0, n, n, n, out, 1);
}

template<int BX, int BY, int R, int C, int BK>
static Test candidate() {
    constexpr int shared = (BX * C + BY * R) * (BK + 1) * 8;
    static_assert(shared <= 65536 && (64 % (BX * C)) == 0 && (64 % (BY * R)) == 0);
    return {"fixed-k", BX, BY, R, C, BK, shared,
            [](const unsigned short* in, float* out, int n) {
                tiled<BX,BY,R,C,BK><<<dim3(n / (BX * C), n / (BY * R)), dim3(BX, BY), shared>>>(in, out, n);
            }, {}};
}

static int positive(const char* s, int maxval) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (*s && !*end && v >= 1 && v <= maxval) return int(v);
    std::fprintf(stderr, "Expected an integer in [1,%d], got '%s'\n", maxval, s);
    std::exit(2);
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? positive(argv[1], 8192) : 8192;
    const int repeats = argc > 2 ? positive(argv[2], 101) : 7;
    if (argc > 3 || n % 64 || repeats % 2 == 0) {
        std::fprintf(stderr, "Usage: %s [panel size 64..8192 divisible by 64] [odd repeats 1..101]\n", argv[0]);
        return 2;
    }
    std::vector<Test> tests = {
        {"original",32,8,1,1,64,20800,original,{}},
        candidate<32,8,1,1,64>(),
        candidate<32,8,1,1,32>(),
        candidate<32,8,2,1,32>(),
        candidate<32,8,4,1,32>(),
        candidate<32,8,2,2,32>(),
        candidate<16,16,2,2,64>(),
        candidate<16,16,2,2,32>(),
        candidate<16,16,2,2,16>(),
        candidate<32,8,4,2,32>(),
        candidate<16,16,4,2,32>(),
        candidate<32,8,8,2,16>(),
        candidate<16,16,4,4,16>(),
        candidate<16,16,4,4,32>(),
    };
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)   n=%d x %d   k=2048   repeats=%d\n", prop.name, prop.gcnArchName, n, n, repeats);
    std::printf("Synthetic disjoint panels, packed u16, raw Hamming distance. Kernel time only.\n");

    constexpr int k = 2048;
    const size_t pairs = size_t(n) * n;
    std::vector<unsigned short> sketches(size_t(2) * n * k);
    std::vector<float> ref(pairs), got(pairs);
    std::mt19937 rng(1337);
    // A shared value at some positions produces a range of match frequencies.
    // Include exact duplicate sketches and high bits to test all packed lanes.
    for (int i = 0; i < 2*n; ++i) {
        for (int j = 0; j < k; ++j) {
            const unsigned v = rng();
            sketches[size_t(i)*k+j] = (v >> 24) < unsigned(32+i%192)
                ? static_cast<unsigned short>(j*317) : static_cast<unsigned short>(v);
        }
    }
    std::copy_n(sketches.begin(), k, sketches.begin() + size_t(n)*k);
    unsigned short* d_in = nullptr;
    float* d_out = nullptr;
    HIP_CHECK(hipMalloc((void**)&d_in, sketches.size()*sizeof(unsigned short)));
    HIP_CHECK(hipMalloc((void**)&d_out, pairs*sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, sketches.data(), sketches.size()*sizeof(unsigned short), hipMemcpyHostToDevice));
    for (size_t index = 0; index < tests.size(); ++index) {
        auto& test = tests[index];
        HIP_CHECK(hipMemset(d_out, 0xff, pairs*sizeof(float)));
        test.launch(d_in, d_out, n);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        auto& dest = index == 0 ? ref : got;
        HIP_CHECK(hipMemcpy(dest.data(), d_out, pairs*sizeof(float), hipMemcpyDeviceToHost));
        if (index == 0) {
            for (float v : ref) if (!(v >= 0 && v <= 1)) {
                std::fprintf(stderr, "Invalid baseline output\n");
                return 1;
            }
            for (int trial = 0; trial < 1024; ++trial) {
                int i = trial == 0 ? 0 : int(rng() % n);
                int j = trial == 0 ? 0 : int(rng() % n);
                unsigned count = 0;
                for (int t = 0; t < k; ++t)
                    count += sketches[size_t(i)*k+t] != sketches[size_t(n+j)*k+t];
                if (ref[size_t(i)*n+j] != float(count)/k) {
                    std::fprintf(stderr, "CPU check failed at (%d,%d)\n", i, j);
                    return 1;
                }
            }
        } else if (std::memcmp(got.data(),ref.data(),pairs*sizeof(float))) {
            std::fprintf(stderr, "Mismatch: %dx%d threads, %dx%d registers, BK=%d\n",
                         test.bx, test.by, test.rows, test.cols, test.bk);
            return 1;
        }
    }
    std::printf("PASS: 1024 CPU probes, all variants match every baseline result.\n");
    std::fflush(stdout);
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    std::vector<int> order(tests.size());
    std::iota(order.begin(), order.end(), 0);
    // Interleave shapes to reduce clock and temperature bias. Discard round 0.
    for (int round = 0; round <= repeats; ++round) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int index : order) {
            Test& test = tests[index];
            HIP_CHECK(hipEventRecord(start, nullptr));
            test.launch(d_in, d_out, n);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipEventRecord(stop, nullptr));
            HIP_CHECK(hipEventSynchronize(stop));
            float ms = 0;
            HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
            if (!(ms > 0)) {
                std::fprintf(stderr,"Timing resolution insufficient. Use a larger panel.\n");
                return 1;
            }
            if (round) test.times.push_back(ms);
        }
    }
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_in));
    for (auto& t : tests) std::sort(t.times.begin(),t.times.end());
    auto median = [repeats](const Test& t){ return t.times[repeats/2]; };
    const float baseline = median(tests[0]);
    std::sort(tests.begin(), tests.end(), [&](const Test& a, const Test& b){return median(a) < median(b);});
    std::puts("name      threads  reg_RxC  BK   LDS_B    min_ms   median_ms    max_ms  vs_orig");
    for (const auto& t : tests)
        std::printf("%-8s  %2dx%-2d    %dx%d    %2d   %5d  %9.4f  %10.4f %9.4f   %5.2fx\n",
                    t.label, t.bx,t.by,t.rows,t.cols,t.bk,t.lds,
                    t.times.front(),median(t),t.times.back(),baseline/median(t));
    std::puts("Sorted by median. Recheck close results and measure the full application before choosing a default.");
    return 0;
}
