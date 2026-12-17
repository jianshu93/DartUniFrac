// Shared by hipcc at build time and CUDA NVRTC at run time.
#ifdef __HIP__
#include <hip/hip_runtime.h>
#endif

extern "C" __global__
void unifrac_unweighted_tile_u64(
    const unsigned long long* __restrict__ bitsA,
    const unsigned long long* __restrict__ bitsB,
    const float* __restrict__ lens,
    int num_nodes,
    int wordsA,
    int wordsB,
    int n,
    int i0,
    int j0,
    int bw,
    int bh,
    int only_upper,
    float* __restrict__ out
){
    int jj = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int ii = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ii >= bw || jj >= bh) return;

    int gi = i0 + ii;
    int gj = j0 + jj;
    if (gi >= n || gj >= n) return;

    if (only_upper && gj <= gi) return;
    if (gi == gj) return;

    int wi = ii >> 6;
    int wj = jj >> 6;
    unsigned long long mi = 1ULL << (ii & 63);
    unsigned long long mj = 1ULL << (jj & 63);

    float u = 0.0f;
    float s = 0.0f;

    for (int v = 0; v < num_nodes; ++v) {
        float len = lens[v];
        if (len <= 0.0f) continue;

        unsigned long long a = bitsA[(size_t)v * (size_t)wordsA + (size_t)wi];
        unsigned long long b = bitsB[(size_t)v * (size_t)wordsB + (size_t)wj];

        int a_set = ((a & mi) != 0ULL);
        int b_set = ((b & mj) != 0ULL);

        if (a_set | b_set) {
            u += len;
            if (a_set & b_set) s += len;
        }
    }

    float d = 0.0f;
    if (u > 0.0f) d = 1.0f - (s / u);
    out[(size_t)ii * (size_t)bh + (size_t)jj] = d;
}

extern "C" __global__
void unifrac_weighted_tile_minsum_f32(
    const float* __restrict__ rowsA,
    const float* __restrict__ rowsB,
    const float* __restrict__ lens_all,
    const float* __restrict__ sample_sums,
    const unsigned int* __restrict__ common_nodes,
    const int* __restrict__ mapA,
    const int* __restrict__ mapB,
    int num_common,
    int bw,
    int bh,
    int i0,
    int j0,
    int only_upper,
    float* __restrict__ out
){
    int jj = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int ii = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ii >= bw || jj >= bh) return;

    int gi = i0 + ii;
    int gj = j0 + jj;

    if (only_upper && gj <= gi) return;
    if (gi == gj) return;

    float den = sample_sums[(size_t)gi] + sample_sums[(size_t)gj];
    float minsum = 0.0f;

    for (int k = 0; k < num_common; ++k) {
        unsigned int nid = common_nodes[k];
        float len = lens_all[(size_t)nid];
        if (len <= 0.0f) continue;

        int ra = mapA[k];
        int rb = mapB[k];

        float a = rowsA[(size_t)ra * (size_t)bw + (size_t)ii];
        float b = rowsB[(size_t)rb * (size_t)bh + (size_t)jj];
        float m = a < b ? a : b;
        if (m > 0.0f) minsum += len * m;
    }

    float d = 0.0f;
    if (den > 0.0f) {
        d = 1.0f - (2.0f * minsum / den);
        if (d < 0.0f) d = 0.0f;
        if (d > 1.0f) d = 1.0f;
    }
    out[(size_t)ii * (size_t)bh + (size_t)jj] = d;
}


extern "C" __global__
void unifrac_weighted_diag_accum_minsum_bitset_f32(
    const float* __restrict__ emb,          // [num_nodes * n], branch-major
    const float* __restrict__ lens_batch,   // [num_nodes]
    const unsigned long long* __restrict__ masks, // [n * words_per_sample], bit r set iff emb[r,n] > 0
    int num_nodes,
    int words_per_sample,
    int n,
    float* __restrict__ shared              // [n * n], upper triangle accumulated min-sum
){
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int d = (int)(blockIdx.y * blockDim.y + threadIdx.y) + 1;
    if (k >= n || d >= n) return;

    int l = k + d;
    if (l >= n) return;

    const unsigned long long* mk = masks + (size_t)k * (size_t)words_per_sample;
    const unsigned long long* ml = masks + (size_t)l * (size_t)words_per_sample;

    float acc = 0.0f;
    for (int w = 0; w < words_per_sample; ++w) {
        unsigned long long common = mk[w] & ml[w];
        while (common != 0ULL) {
            int bit = __ffsll((long long)common) - 1;
            int r = (w << 6) + bit;
            if (r < num_nodes) {
                float len = lens_batch[(size_t)r];
                if (len > 0.0f) {
                    size_t base = (size_t)r * (size_t)n;
                    float a = emb[base + (size_t)k];
                    float b = emb[base + (size_t)l];
                    float m = a < b ? a : b;
                    // Since r is in the intersection bitset, m should be >0;
                    // keep the check for numerical/defensive safety.
                    if (m > 0.0f) acc += len * m;
                }
            }
            common &= (common - 1ULL);
        }
    }

    shared[(size_t)k * (size_t)n + (size_t)l] += acc;
}

extern "C" __global__
void unifrac_weighted_diag_accum_minsum_f32(
    const float* __restrict__ emb,          // [num_nodes * n], branch-major
    const float* __restrict__ lens_batch,   // [num_nodes]
    const unsigned char* __restrict__ sample_has_batch, // [n], 1 if sample has any nonzero in this branch batch
    int num_nodes,
    int n,
    float* __restrict__ shared              // [n * n], upper triangle accumulated min-sum
){
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int d = (int)(blockIdx.y * blockDim.y + threadIdx.y) + 1;
    if (k >= n || d >= n) return;

    int l = k + d;
    if (l >= n) return;
    if (sample_has_batch[(size_t)k] == 0 || sample_has_batch[(size_t)l] == 0) return;

    float acc = 0.0f;
    for (int r = 0; r < num_nodes; ++r) {
        float len = lens_batch[(size_t)r];
        if (len <= 0.0f) continue;
        size_t base = (size_t)r * (size_t)n;
        float a = emb[base + (size_t)k];
        float b = emb[base + (size_t)l];
        float m = a < b ? a : b;
        if (m > 0.0f) acc += len * m;
    }

    shared[(size_t)k * (size_t)n + (size_t)l] += acc;
}

extern "C" __global__
void unifrac_weighted_diag_normalize_f32(
    const float* __restrict__ sample_sums,
    int n,
    float* __restrict__ shared_as_dist      // input: shared min-sum, output: distance
){
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int d = (int)(blockIdx.y * blockDim.y + threadIdx.y) + 1;
    if (k >= n || d >= n) return;

    int l = k + d;
    if (l >= n) return;

    size_t idx = (size_t)k * (size_t)n + (size_t)l;
    float den = sample_sums[(size_t)k] + sample_sums[(size_t)l];
    float val = 0.0f;
    if (den > 0.0f) {
        val = 1.0f - (2.0f * shared_as_dist[idx] / den);
        if (val < 0.0f) val = 0.0f;
        if (val > 1.0f) val = 1.0f;
    }
    shared_as_dist[idx] = val;
}
