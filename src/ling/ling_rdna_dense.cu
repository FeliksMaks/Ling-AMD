// ling-amd: the dense prompt products of maya-ling on AMD's matrix cores - a verbatim copy of MayaInk-AMD's
// dense_q8p_rdna_kernel / dense_rdna128_kernel (src/ik2/ik2_rdna.inc, our Inkling 2 Mini engine) in their FP16-weight
// form, in place of rocBLAS's FP16 GemmEx.  y [T][ldy] = x16 [T][K] . W^T, W FP16 [N][K], F32 sums.
#include <cstdint>
#include <cstdlib>
#include <string>
#include <cuda_runtime.h>
#include "maya/kernels/rdna_wmma.hpp"

namespace ling_rdna {
namespace {
constexpr int kRmBM = 32, kRmBN = 128, kRmBK = 64, kRmLd = kRmBK + 8;
#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 rm_frag(const uint16_t* p) {
    union {
        uint4 u[2];
        maya::kernels::wmma_h16 v;
    } f;
    f.u[0] = *(const uint4*) p, f.u[1] = *(const uint4*) (p + 8);
    return f.v;
}
#endif

// (AMD port of our build) a dense matrix's prompt product on the matrix cores straight from its planar Q8_0 (int8
// values [N][K], FP16 scales [N][K / 32]): y [T][ldy] = x16 [T][K] . W^T, F32 sums - no FP16 decode of W and no BLAS.
// The FP16 values are the decode's own (f16(d) x q rounded once, as decode_q8p_f16).  grid (ceil(N / 128),
// ceil(T / 32)), 128 threads: warp w the tile's rows 16 (w & 1) .., columns 64 (w >> 1) ..
// F16W: W is FP16 [N][K] (q its values, qd unused) - the same kernel for an FP16 matrix (gemm16's job)
template <bool F16W>
__global__ void __launch_bounds__(128) dense_q8p_rdna_kernel(const int8_t* __restrict__ q,
                                                             const uint16_t* __restrict__ qd, int N, int K,
                                                             const uint16_t* __restrict__ x16, int T,
                                                             float* __restrict__ y, int ldy) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) uint16_t Xs[kRmBM * kRmLd];
    __shared__ __align__(16) uint16_t Ws[kRmBN * kRmLd];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, mh = warp & 1, nh = warp >> 1;
    const int t0 = blockIdx.y * kRmBM, nrows = min(kRmBM, T - t0);
    const int wrow_i = min((int) blockIdx.x * 128 + tid, N - 1);
    const uint32_t* qrow = (const uint32_t*) (q + (size_t) wrow_i * K * (F16W ? 2 : 1));
    const uint16_t* drow = qd + (size_t) wrow_i * (K / 32);
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (t0 + (xok ? xr : 0)) * K + xc);
    const int nk = K / kRmBK;
    uint4 wq[8];
    uint32_t wd = 0;
    auto load_w = [&](int ks) {
        if constexpr (F16W) {   // (64 FP16 values: 8 x 16 bytes)
            const uint4* p = (const uint4*) (qrow + ks * 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) wq[i] = __ldg(p + i);
        } else {
            const uint4* p = (const uint4*) (qrow + ks * 16);
            wq[0] = __ldg(p), wq[1] = __ldg(p + 1), wq[2] = __ldg(p + 2), wq[3] = __ldg(p + 3);
            wd = __ldg((const uint32_t*) (drow + 2 * ks));   // (the two 32-value blocks' scales)
        }
    };
    load_w(0);
    uint4 xa = xok ? xsrc[0] : make_uint4(0u, 0u, 0u, 0u), xb = xok ? xsrc[1] : make_uint4(0u, 0u, 0u, 0u);
    wmma_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wmma_f8{};
    for (int ks = 0; ks < nk; ++ks) {
        __syncthreads();
        *(uint4*) (Xs + xr * kRmLd + xc) = xa;
        *(uint4*) (Xs + xr * kRmLd + xc + 8) = xb;
        if constexpr (F16W) {
            uint4* d4 = (uint4*) (Ws + tid * kRmLd);
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = wq[i];
        } else {
            const uint32_t s0 = (wd & 0xFFFFu) * 0x10001u, s1 = (wd >> 16) * 0x10001u;
            const uint32_t ww[16] = {wq[0].x, wq[0].y, wq[0].z, wq[0].w, wq[1].x, wq[1].y, wq[1].z, wq[1].w,
                                     wq[2].x, wq[2].y, wq[2].z, wq[2].w, wq[3].x, wq[3].y, wq[3].z, wq[3].w};
            uint32_t h[32];
#pragma unroll
            for (int p = 0; p < 32; ++p) h[p] = q8_h2((ww[p >> 1] >> (16 * (p & 1))) & 0xFFFFu, p < 16 ? s0 : s1);
            uint4* d4 = (uint4*) (Ws + tid * kRmLd);
#pragma unroll
            for (int i = 0; i < 8; ++i) d4[i] = make_uint4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
        }
        __syncthreads();
        if (ks + 1 < nk) {
            load_w(ks + 1);
            xa = xok ? xsrc[(ks + 1) * (kRmBK / 8)] : make_uint4(0u, 0u, 0u, 0u);
            xb = xok ? xsrc[(ks + 1) * (kRmBK / 8) + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int kk = 0; kk < kRmBK / 16; ++kk) {
            const wmma_h16 a = rm_frag(Xs + (16 * mh + (lane & 15)) * kRmLd + kk * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[j] = wmma_f16(a, rm_frag(Ws + (64 * nh + 16 * j + (lane & 15)) * kRmLd + kk * 16), acc[j]);
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
        if (col >= N) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = 16 * mh + wmma_row(i, hi);
            if (m < nrows) y[(size_t) (t0 + m) * ldy + col] = acc[j][i];
        }
    }
#else
    __trap();
#endif
}

// (AMD port of our build) ... the same in tiles of 128 rows of X: a weight tile decoded once for four times the rows (experts_rdna128's
// layout; the same WMMA chains, the same bits)
template <bool F16W>
__global__ void __launch_bounds__(256) dense_rdna128_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ qd,
                                                            int N, int K, const uint16_t* __restrict__ x16, int T,
                                                            float* __restrict__ y, int ldy) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) uint16_t Xs[128 * kRmLd];
    __shared__ __align__(16) uint16_t Ws[128 * kRmLd];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, nh = warp & 1;
    const int t0 = blockIdx.y * 128, nrows = min(128, T - t0);
    const int wr_i = tid & 127, half = tid >> 7, wrow_i = min((int) blockIdx.x * 128 + wr_i, N - 1);
    const uint4* qrow = (const uint4*) ((const uint8_t*) q + (size_t) wrow_i * K * (F16W ? 2 : 1));
    const uint16_t* drow = qd + (size_t) wrow_i * (K / 32);
    const int xr = tid >> 1, xc = (tid & 1) * 32;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (t0 + (xok ? xr : 0)) * K + xc);
    const bool on0 = 32 * wm < nrows, on1 = 32 * wm + 16 < nrows;
    const int nk = K / kRmBK;
    uint4 wq[4], xv[4];
    uint32_t wd = 0;
    auto load = [&](int ks) {
        if constexpr (F16W) {
#pragma unroll
            for (int i = 0; i < 4; ++i) wq[i] = __ldg(qrow + ks * 8 + half * 4 + i);
        } else {
            wq[0] = __ldg(qrow + ks * 4 + half * 2), wq[1] = __ldg(qrow + ks * 4 + half * 2 + 1);
            wd = __ldg(drow + 2 * ks + half);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[i] = xok ? xsrc[ks * (kRmBK / 8) + i] : make_uint4(0u, 0u, 0u, 0u);
    };
    load(0);
    wmma_f8 acc[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[im][j] = wmma_f8{};
    for (int ks = 0; ks < nk; ++ks) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) *(uint4*) (Xs + xr * kRmLd + xc + 8 * i) = xv[i];
        uint4* d4 = (uint4*) (Ws + wr_i * kRmLd + 32 * half);
        if constexpr (F16W) {
#pragma unroll
            for (int i = 0; i < 4; ++i) d4[i] = wq[i];
        } else {
            const uint32_t sc = wd * 0x10001u;
            const uint32_t ww[8] = {wq[0].x, wq[0].y, wq[0].z, wq[0].w, wq[1].x, wq[1].y, wq[1].z, wq[1].w};
            uint32_t h[16];
#pragma unroll
            for (int p = 0; p < 16; ++p) h[p] = q8_h2((ww[p >> 1] >> (16 * (p & 1))) & 0xFFFFu, sc);
#pragma unroll
            for (int i = 0; i < 4; ++i) d4[i] = make_uint4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
        }
        __syncthreads();
        if (ks + 1 < nk) load(ks + 1);
        if (on0) {
#pragma unroll
            for (int kk = 0; kk < kRmBK / 16; ++kk) {
                const wmma_h16 a0 = rm_frag(Xs + (32 * wm + (lane & 15)) * kRmLd + kk * 16);
                wmma_h16 a1{};
                if (on1) a1 = rm_frag(Xs + (32 * wm + 16 + (lane & 15)) * kRmLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const wmma_h16 b = rm_frag(Ws + (64 * nh + 16 * j + (lane & 15)) * kRmLd + kk * 16);
                    acc[0][j] = wmma_f16(a0, b, acc[0][j]);
                    if (on1) acc[1][j] = wmma_f16(a1, b, acc[1][j]);
                }
            }
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        if (im ? !on1 : !on0) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
            if (col >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = 32 * wm + 16 * im + wmma_row(i, hi);
                if (m < nrows) y[(size_t) (t0 + m) * ldy + col] = acc[im][j][i];
            }
        }
    }
#else
    __trap();
#endif
}

// out [T][C] = sum of a token's picks' wtr[row] y[row], in row order (= expert order); a block a token

bool rdna_wmma_gpu() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    const std::string a = p.gcnArchName;
    return a.rfind("gfx11", 0) == 0 || a.rfind("gfx12", 0) == 0;
}
}  // namespace

// false (nothing launched): not this shape or GPU; LING_RDNA_GEMM=0: never
bool dense_f16(const uint16_t* W, int N, int K, const uint16_t* x16, int T, float* y, int ldy, cudaStream_t s) {
    static const bool on = !(std::getenv("LING_RDNA_GEMM") && !std::atoi(std::getenv("LING_RDNA_GEMM")));
    if (!on || !rdna_wmma_gpu() || T < 16 || N <= 0 || K % kRmBK || ((uintptr_t) W & 15) || ((uintptr_t) x16 & 15))
        return false;
    if (T > 32)
        dense_rdna128_kernel<true><<<dim3((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128)), 256, 0, s>>>(
            (const int8_t*) W, nullptr, N, K, x16, T, y, ldy);
    else
        dense_q8p_rdna_kernel<true><<<dim3((unsigned) ((N + 127) / 128), (unsigned) ((T + kRmBM - 1) / kRmBM)), 128, 0, s>>>(
            (const int8_t*) W, nullptr, N, K, x16, T, y, ldy);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace ling_rdna
