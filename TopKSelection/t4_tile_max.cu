#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace {
using U = unsigned;
using R = unsigned long long;
constexpr int B = 1024, W = 128, T = 256;

inline int up(int n, int d) { return (n + d - 1) / d; }

// Reversible order: numbers descend normally, +0 precedes -0, NaNs last.
__device__ __forceinline__ U key(float x) {
    U u = __float_as_uint(x);
    return (u ^ (U(__float_as_int(x) >> 31) | 0x80000000u)) + 0x007fffffu;
}

__device__ __forceinline__ float value(U k) {
    U u = k - 0x007fffffu;
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

__device__ __forceinline__ float mx(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// A warp scans 1,024 values and emits only the maximum and its tile ID.
__global__ void tile_max(const float* p, R* ranks, int n) {
    int tile = (blockIdx.x * T + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31, base = tile * B;
    if (base >= n) return;

    U x = 0;
    if (base + B <= n && !(uintptr_t(p) & 15u)) {
        auto v = reinterpret_cast<const float4*>(p + base);
        float4 saved[B / 128];
        float best = __uint_as_float(0x7fc00000u);

        #pragma unroll
        for (int i = 0; i < B / 128; ++i) {
            float4 a = saved[i] = __ldcg(v + i * 32 + lane);
            float m = mx(mx(a.x, a.y), mx(a.z, a.w));
            best = i ? mx(best, m) : m;
        }
        x = key(best);

        if ((__float_as_uint(best) & 0x7fffffffu) > 0x7f800000u) {
            // All values in this lane were NaNs: rank their original bits.
            x = 0;
            #pragma unroll
            for (int i = 0; i < B / 128; ++i) {
                float4 a = saved[i];
                x = max(x, max(max(key(a.x), key(a.y)),
                               max(key(a.z), key(a.w))));
            }
        }
    } else {
        for (int i = base + lane; i < n && i < base + B; i += 32)
            x = max(x, key(p[i]));
    }

    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x = max(x, __shfl_xor_sync(0xffffffffu, x, d));

    if (!lane) ranks[tile] = (R(x) << 32) | U(tile + 1);
}

// Compare with a partner. Within a warp, exchange registers directly.
template<class K>
__device__ __forceinline__ K exchange(K x, K* s, int t, int d, bool high) {
    K y;
    if (d < 32) {
        y = __shfl_xor_sync(0xffffffffu, x, d);
    } else {
        s[t] = x; __syncthreads();
        y = s[t ^ d]; __syncthreads();
    }
    return high ? (x > y ? x : y) : (x < y ? x : y);
}

template<int FIRST, class K>
__device__ __forceinline__ K network(K x, K* s, int t) {
    #pragma unroll
    for (int span = FIRST; span <= B; span <<= 1) {
        #pragma unroll
        for (int d = span >> 1; d; d >>= 1)
            x = exchange(x, s, t, d, ((t & span) == 0) == ((t & d) == 0));
    }
    return x;
}

// Each block keeps its best 128 entries. Later passes merge sorted lists.
template<bool sorted>
__global__ void shortlist(const R* in, R* out, int n) {
    __shared__ R s[B];
    int t = threadIdx.x;
    int j = sorted && (t & W) ? (t ^ (W - 1)) : t;
    int i = blockIdx.x * B + j;
    R x = i < n ? in[i] : 0;
    x = network<sorted ? 2 * W : 2>(x, s, t);
    if (t < W) out[blockIdx.x * W + t] = x;
}

// The winners list already contains one maximum from each retained tile.
__global__ void refine(const float* p, int n, int k, const R* winners,
                       U* extra, int* count) {
    __shared__ U s[B];
    int g = blockIdx.x, t = threadIdx.x;
    U cut = U(winners[k - 1] >> 32);
    R r = winners[g];

    if (U(r >> 32) == cut) {
        if (!t) count[g] = 0;
        return;
    }

    int i = int(U(r) - 1) * B + t;
    U x = i < n ? key(p[i]) : 0;
    int h = min(k, __syncthreads_count(x > cut)) - 1;
    if (!t) count[g] = h;
    if (!h) return;

    // More than one winner is possible here. Skip the maximum already kept.
    x = network<2>(x, s, t);
    if (t > 0 && t <= h) extra[g * W + t - 1] = x;
}

__global__ void finish(const R* winners, const U* extra, const int* count,
                       float* out, int k) {
    __shared__ U s[W];
    __shared__ int active[W], used;
    int t = threadIdx.x;
    if (!t) used = 0;
    __syncthreads();

    int h = t < k ? count[t] : 0;
    if (h) active[atomicAdd(&used, 1)] = (t << 8) | h;
    __syncthreads();

    U x = t < k ? U(winners[t] >> 32) : 0;
    for (int a = 0; a < used; ++a) {
        int z = active[a], j = W - 1 - t;
        U y = j < (z & 255) ? extra[(z >> 8) * W + j] : 0;
        x = max(x, y);
        #pragma unroll
        for (int d = W / 2; d; d >>= 1)
            x = exchange(x, s, t, d, (t & d) == 0);
    }
    if (t < k) out[t] = value(x);
}

// General path for other sizes: sort runs, then merge them on the GPU.
template<bool direct>
__global__ void sort_runs(const float* p, U* tmp, float* out, int n, int k) {
    __shared__ U s[B];
    int t = threadIdx.x, i = blockIdx.x * B + t;
    U x = i < n ? key(p[i]) : 0;
    x = network<2>(x, s, t);
    if (direct) { if (i < k) out[i] = value(x); }
    else if (i < n) tmp[i] = x;
}

__global__ void merge_runs(const U* src, U* dst, float* out, int n,
                           int k, int width, bool last) {
    int i = (blockIdx.x * T + threadIdx.x) * 8;
    int limit = last ? k : n;
    if (i >= limit) return;

    int base = (i / (2 * width)) * (2 * width), d = i - base;
    int na = min(width, n - base), nb = min(width, n - base - na);
    const U* a = src + base;
    const U* b = a + na;

    int l = max(0, d - nb), h = min(d, na);
    while (l < h) {
        int m = (l + h) >> 1;
        if (a[m] >= b[d - m - 1]) l = m + 1;
        else h = m;
    }
    int j = d - l;
    for (int end = min(i + 8, limit); i < end; ++i) {
        U x = (l < na && (j == nb || a[l] >= b[j])) ? a[l++] : b[j++];
        if (last) out[i] = value(x); else dst[i] = x;
    }
}

struct Temp {
    void* p = nullptr;
    bool pooled;
    explicit Temp(size_t bytes) {
        pooled = cudaMallocAsync(&p, bytes, 0) == cudaSuccess;
        if (!pooled && cudaMalloc(&p, bytes) != cudaSuccess) abort();
    }
    ~Temp() { if (pooled) cudaFreeAsync(p, 0); else cudaFree(p); }
};
} // namespace

extern "C" void solve(const float* input, float* output, int N, int k) {
    if (N <= B) {
        sort_runs<true><<<1, B>>>(input, nullptr, output, N, k);
        return;
    }

    int tiles = up(N, B);
    if (k <= W && tiles > k) {
        int groups = up(tiles, B);
        Temp mem(sizeof(R) * (tiles + groups * W) +
                 sizeof(U) * k * W + sizeof(int) * k);
        R* a = static_cast<R*>(mem.p);
        R* b = a + tiles;
        U* extra = reinterpret_cast<U*>(b + groups * W);
        int* count = reinterpret_cast<int*>(extra + k * W);

        tile_max<<<up(tiles, T / 32), T>>>(input, a, N);
        shortlist<false><<<groups, B>>>(a, b, tiles);
        while (groups > 1) {
            int n = groups * W;
            groups = up(n, B);
            shortlist<true><<<groups, B>>>(b, a, n);
            R* swap = a; a = b; b = swap;
        }
        refine<<<k, B>>>(input, N, k, b, extra, count);
        finish<<<1, W>>>(b, extra, count, output, k);
    } else {
        Temp mem(2 * size_t(N) * sizeof(U));
        U* a = static_cast<U*>(mem.p);
        U* b = a + N;
        sort_runs<false><<<tiles, B>>>(input, a, output, N, k);
        for (int w = B; w < N; w *= 2) {
            bool last = 2 * w >= N;
            merge_runs<<<up(last ? k : N, T * 8), T>>>(
                a, b, output, N, k, w, last);
            U* swap = a; a = b; b = swap;
        }
    }
}
