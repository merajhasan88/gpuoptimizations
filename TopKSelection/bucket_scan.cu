#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace {
using U = unsigned;
using R = unsigned long long;
constexpr int B = 1024, W = 128, T = 256;
inline int up(int n, int d) { return (n + d - 1) / d; }

// A reversible order: numbers descend normally, +0 precedes -0, NaNs last.
__device__ __forceinline__ U key(float x) {
    U u = __float_as_uint(x);
    return (u ^ (U(__float_as_int(x) >> 31) | 0x80000000u)) + 0x007fffffu;
}
__device__ __forceinline__ float value(U k) {
    U u = k - 0x007fffffu;
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

// No flush-to-zero. If only one operand is NaN, take the numeric operand.
__device__ __forceinline__ float mx(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// Each warp owns 1,024 values, in eight 128-value stripes.
constexpr int G = 1024;
inline int ntiles(int n) {
    int last = up(n % 8192, 128);
    return 8 * (n / 8192) + (last < 8 ? last : 8);
}
__device__ __forceinline__ int base_of(int id) {
    return (id >> 3) * 8192 + (id & 7) * 128;
}
__device__ __forceinline__ int offset_of(int j) {
    return (j >> 7) * 1024 + (j & 127);
}

__global__ void scan(const float* p, U* m, int n) {
    int t = threadIdx.x, id = blockIdx.x * 8 + (t >> 5);
    int lane = t & 31, base = base_of(id);
    if (base >= n) return;

    U x = 0;
    if ((blockIdx.x + 1) * 8192 <= n && !(uintptr_t(p) & 15u)) {
        auto v = reinterpret_cast<const float4*>(p + base);
        float best = __uint_as_float(0x7fc00000u);
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float4 a = __ldcg(v + h * T + lane);
            float b = mx(mx(a.x, a.y), mx(a.z, a.w));
            best = h ? mx(best, b) : b;
        }
        x = key(best);
        if ((__float_as_uint(best) & 0x7fffffffu) > 0x7f800000u) {
            // Only an all-NaN lane needs to recover individual NaN payloads.
            const volatile float* q = p + base + 4 * lane;
            x = 0;
            #pragma unroll 1
            for (int h = 0; h < 8; ++h)
                for (int j = 0; j < 4; ++j) x = max(x, key(q[h * 1024 + j]));
        }
    } else {
        for (int j = lane; j < B; j += 32) {
            int i = base + offset_of(j);
            if (i < n) x = max(x, key(p[i]));
        }
    }

    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x = max(x, __shfl_down_sync(0xffffffffu, x, d));
    if (!lane) m[id] = x;
}

// One stage of a bitonic network. Registers handle exchanges inside a warp.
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

// One block ranks 1,024 disjoint buckets. Each lane reduces a column of m.
__global__ void rank_buckets(const U* m, R* winners, int tiles, int k) {
    __shared__ R s[B];
    int t = threadIdx.x;
    U x = 0;
    for (int i = t; i < tiles; i += G) x = max(x, m[i]);
    R r = t < tiles ? (R(x) << 32) | U(t + 1) : 0;
    r = network<2>(r, s, t);
    if (t < k) winners[t] = r;
}

// One block per winning bucket. The masks mark tiles worth rereading.
__global__ __launch_bounds__(B) void refine(
    const float* p, int n, const U* m, int tiles, int k,
    const R* winners, U* extra, int* count) {
    __shared__ U s[B], masks[4];
    int t = threadIdx.x, g = blockIdx.x;
    U cut = U(winners[k - 1] >> 32);
    R rank = winners[g];
    if (U(rank >> 32) == cut) {
        if (!t) count[g] = 0;
        return;
    }

    int b = int(U(rank)) - 1;
    int nm = (tiles + G * 32 - 1) / (G * 32);
    if (t < nm * 32) {
        int id = b + t * G;
        U mask = __ballot_sync(0xffffffffu, id < tiles && m[id] > cut);
        if (!(t & 31)) masks[t >> 5] = mask;
    }
    __syncthreads();

    int live = 0;
    U best = 0;
    #pragma unroll 1
    for (int a = 0; a < nm; ++a) {
        for (U mask = masks[a]; mask; mask &= mask - 1) {
            int id = b + (32 * a + __ffs(mask) - 1) * G;
            int i = base_of(id) + offset_of(t);
            U x = i < n ? key(p[i]) : 0;
            int hits = __syncthreads_count(x > cut);
            if (hits == 1) x = !t ? m[id] : 0;
            else x = network<2>(x > cut ? x : 0, s, t);

            if (!live) {
                best = t < W ? x : 0;
            } else {
                if (t < W) s[t] = x;
                __syncthreads();
                U y = t < W ? s[W - 1 - t] : 0;
                __syncthreads();
                best = max(best, y);
                #pragma unroll
                for (int d = W / 2; d; d >>= 1)
                    best = exchange(best, s, t, d, (t & d) == 0);
            }
            live = min(k, live + hits);
        }
    }

    // The final merge already owns one copy of this bucket's maximum.
    if (!t) count[g] = live - 1;
    if (t > 0 && t < live) extra[g * W + t - 1] = best;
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

// General path: sort independent runs, then merge them on the GPU.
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
    int tiles = ntiles(N);
    if (k <= W && tiles > k) {
        Temp mem(sizeof(R) * k + sizeof(U) * (tiles + k * W) + sizeof(int) * k);
        R* win = static_cast<R*>(mem.p);
        U* m = reinterpret_cast<U*>(win + k);
        U* extra = m + tiles;
        int* count = reinterpret_cast<int*>(extra + k * W);

        scan<<<up(N, 8192), T>>>(input, m, N);
        rank_buckets<<<1, B>>>(m, win, tiles, k);
        refine<<<k, B>>>(input, N, m, tiles, k, win, extra, count);
        finish<<<1, W>>>(win, extra, count, output, k);
    } else {
        Temp mem(2 * size_t(N) * sizeof(U));
        U* a = static_cast<U*>(mem.p);
        U* b = a + N;
        sort_runs<false><<<up(N, B), B>>>(input, a, output, N, k);
        for (int w = B; w < N; w *= 2) {
            bool last = 2 * w >= N;
            merge_runs<<<up(last ? k : N, T * 8), T>>>(
                a, b, output, N, k, w, last);
            U* swap = a; a = b; b = swap;
        }
    }
}
