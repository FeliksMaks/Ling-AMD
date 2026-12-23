// ling-amd: maya-ling's routed experts for a prompt on AMD's matrix cores (RDNA 3 / 3.5 / 4) - MayaInk-AMD's
// experts_rdna256_kernel (src/ik2/ik2_rdna.inc, our Inkling 2 Mini engine) for the i-quant expert types, a row's
// 32-value sub-block decoded to FP16 in shared memory (the decoders of MayaInk-AMD's GSQ-RCO port, ggml's block
// layouts and grids), with Ling's SwiGLU (ds4_iq.cu's, MAYA_LING_SWIGLU: the post-SiLU clamp) in the gate/up epilogue.
// Rows are in moe_sort's order (expert after expert); h [rows][n_ff], y [rows][n_embd] as iq::set_gate_up / set_down.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "maya/kernels/rdna_wmma.hpp"

namespace ling_grid {
namespace dev {
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_CUDA
#undef GGML_COMMON_IMPL
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
}  // namespace dev
}  // namespace ling_grid

namespace ling_rdna {
namespace {
// ggml's type ids
constexpr int kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19, kIQ3_S = 21, kIQ2_S = 22;

__host__ __device__ constexpr bool moe_type(int t) {
    return t == kIQ2_XXS || t == kIQ2_XS || t == kIQ2_S || t == kIQ3_XXS || t == kIQ3_S || t == kIQ1_S;
}
__host__ __device__ constexpr int block_bytes(int t) {
    return t == kIQ2_XXS ? 66 : t == kIQ2_XS ? 74 : t == kIQ2_S ? 82 : t == kIQ3_XXS ? 98 : t == kIQ3_S ? 110 : 50;
}
__device__ __forceinline__ float h2f(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ uint32_t ld4u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}
__device__ __forceinline__ uint32_t ld2u(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}
__device__ __forceinline__ uint32_t signs8(uint32_t s7) { return s7 | ((uint32_t) (__popc(s7) & 1) << 7); }
__device__ __forceinline__ uint32_t f2_to_u32(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half_rn(a)) | ((uint32_t) __half_as_ushort(__float2half_rn(b)) << 16);
}
__device__ __forceinline__ float f2_sign(float v, uint32_t bit) {
    return __int_as_float(__float_as_int(v) ^ ((bit & 1u) << 31));
}
#define LG(name, i) __ldg(ling_grid::dev::name + (i))

// the 32 values of sub-block b32 of a row of type TY
template <int TY>
__device__ __forceinline__ void vals32(const uint8_t* row, int b32, float (&y)[32]) {
    const uint8_t* b = row + (size_t) (b32 >> 3) * block_bytes(TY);
    const int ib = b32 & 7;
    const float d = h2f((uint16_t) ld2u(b));
    if constexpr (TY == kIQ3_XXS) {   // d, qs [64] grid indices, [8] u32: a 4-bit scale + 4 x 7 sign bits
        const uint32_t aux = ld4u(b + 2 + 64 + 4 * ib);
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint8_t* q = b + 2 + 8 * ib;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = signs8((aux >> (7 * l)) & 127u);
            const uint32_t g1 = LG(iq3xxs_grid, q[2 * l]), g2 = LG(iq3xxs_grid, q[2 * l + 1]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[8 * l + j] = f2_sign(db * (float) ((g1 >> (8 * j)) & 0xFFu), sg >> j);
                y[8 * l + 4 + j] = f2_sign(db * (float) ((g2 >> (8 * j)) & 0xFFu), sg >> (4 + j));
            }
        }
    } else if constexpr (TY == kIQ3_S) {   // d, qs [64], qh [8], signs [32], scales [4]
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t h = b[66 + ib];
        const float dl = d * (float) (1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = LG(iq3s_grid, (int) q[2 * l] | (int) ((h << (8 - 2 * l)) & 256u));
            const uint32_t g2 = LG(iq3s_grid, (int) q[2 * l + 1] | (int) ((h << (7 - 2 * l)) & 256u));
            const uint32_t sg = b[74 + 4 * ib + l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[8 * l + j] = f2_sign(dl * (float) ((g1 >> (8 * j)) & 0xFFu), sg >> j);
                y[8 * l + 4 + j] = f2_sign(dl * (float) ((g2 >> (8 * j)) & 0xFFu), sg >> (4 + j));
            }
        }
    } else if constexpr (TY == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t aux = ld4u(q + 4);
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = signs8((aux >> (7 * l)) & 127u);
            const uint64_t g = LG(iq2xxs_grid, q[l]);
#pragma unroll
            for (int j = 0; j < 8; ++j) y[8 * l + j] = f2_sign(db * (float) ((g >> (8 * j)) & 0xFFu), sg >> j);
        }
    } else if constexpr (TY == kIQ2_XS || TY == kIQ2_S) {
        constexpr bool xs = TY == kIQ2_XS;
        const uint8_t* q = b + 2 + (xs ? 8 * ib : 4 * ib);
        const uint32_t sc = b[xs ? 66 + ib : 74 + ib];
        const float db0 = d * (0.5f + (float) (sc & 15)) * 0.25f, db1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g;
            uint32_t sg;
            if constexpr (xs) {
                const uint32_t q16 = (uint32_t) q[2 * l] | ((uint32_t) q[2 * l + 1] << 8);
                g = LG(iq2xs_grid, (int) (q16 & 511u));
                sg = signs8(q16 >> 9);
            } else {
                g = LG(iq2s_grid, (int) q[l] | (int) (((uint32_t) b[66 + ib] << (8 - 2 * l)) & 0x300u));
                sg = b[34 + 4 * ib + l];
            }
            const float db = l < 2 ? db0 : db1;
#pragma unroll
            for (int j = 0; j < 8; ++j) y[8 * l + j] = f2_sign(db * (float) ((g >> (8 * j)) & 0xFFu), sg >> j);
        }
    } else {   // IQ1_S: d, qs [32], qh [8] (16 bits a sub-block)
        const uint32_t q = ld4u(b + 2 + 4 * ib), h = ld2u(b + 34 + 2 * ib);
        const float dl = d * (float) (2 * (int) ((h >> 12) & 7u) + 1);
        const float d8 = (h & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t n = LG(iq1s_grid_gpu, ((q >> (8 * l)) & 0xFFu) | (((h >> (3 * l)) & 7u) << 8));
#pragma unroll
            for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * ((float) ((int) ((n >> (8 * (j & 3) + 4 * (j >> 2))) & 15u) - 1) + d8);
        }
    }
}
__device__ __forceinline__ float fadd_nf(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fmul_nf(float a, float b) { return __fmul_rn(a, b); }
// ds4_iq.cu's swiglu under MAYA_LING_SWIGLU (limit < 0: the post-SiLU clamp)
__device__ __forceinline__ float ling_swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
        return fmul_nf(__fdiv_rn(gv, fadd_nf(1.0f, expf(-gv))), uv);
    }
    const float act = __fdiv_rn(gv, fadd_nf(1.0f, expf(-gv)));
    if (limit < 0.0f) {
        const float L = -limit;
        return fmul_nf(fminf(act, L), fminf(fmaxf(uv, -L), L));
    }
    return fmul_nf(act, uv);
}
#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 frag(const uint16_t* p) {
    union {
        uint4 u[2];
        maya::kernels::wmma_h16 v;
    } f;
    f.u[0] = *(const uint4*) p, f.u[1] = *(const uint4*) (p + 8);
    return f.v;
}
#endif

// a tile: 128 rows of one expert (x, the expert's blob; y, its first row; z, its rows) by 128 (GU: gate 128 + up 128)
// or 256 (down) weight rows; 256 threads, thread t's weight row its own; K steps of 32
template <int TY, bool GU>
__global__ void __launch_bounds__(256) moe256_kernel(const uint8_t* const* __restrict__ eptr, const int4* __restrict__ tiles,
                                                     size_t off, size_t rb, const uint16_t* __restrict__ x16, int K,
                                                     int F, int C, float limit, uint16_t* __restrict__ h16,
                                                     float* __restrict__ y32) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int LD = 40;
    __shared__ __align__(16) uint16_t Xs[128 * LD];
    __shared__ __align__(16) uint16_t Ws[256 * LD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int4 tl = tiles[blockIdx.y];
    const int row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = eptr[tl.x];
    const uint8_t* wrow;
    if constexpr (GU) wrow = blob + (tid < 128 ? 0 : off) + (size_t) (blockIdx.x * 128 + (tid & 127)) * rb;
    else wrow = blob + off + (size_t) (blockIdx.x * 256 + tid) * rb;
    const int xr = tid >> 1, xc = (tid & 1) * 16;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (row0 + (xok ? xr : 0)) * K + xc);
    int nf = 0;
#pragma unroll
    for (int im = 0; im < 4; ++im) nf += 64 * wm + 16 * im < nrows ? 1 : 0;
    const int nk = K / 32;
    uint4 xa = xok ? xsrc[0] : make_uint4(0u, 0u, 0u, 0u), xb = xok ? xsrc[1] : make_uint4(0u, 0u, 0u, 0u);
    wmma_f8 acc[4][4];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[im][j] = wmma_f8{};
    for (int ks = 0; ks < nk; ++ks) {
        __syncthreads();
        *(uint4*) (Xs + xr * LD + xc) = xa;
        *(uint4*) (Xs + xr * LD + xc + 8) = xb;
        {
            float y[32];
            vals32<TY>(wrow, ks, y);
            uint32_t h[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) h[i] = f2_to_u32(y[2 * i], y[2 * i + 1]);
            uint4* d4 = (uint4*) (Ws + tid * LD);
#pragma unroll
            for (int i = 0; i < 4; ++i) d4[i] = make_uint4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
        }
        __syncthreads();
        if (ks + 1 < nk) {
            xa = xok ? xsrc[(ks + 1) * 4] : make_uint4(0u, 0u, 0u, 0u);
            xb = xok ? xsrc[(ks + 1) * 4 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        if (nf) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_h16 a[4];
#pragma unroll
                for (int im = 0; im < 4; ++im)
                    if (im < nf) a[im] = frag(Xs + (64 * wm + 16 * im + (lane & 15)) * LD + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wr = GU ? (j < 2 ? 32 * wn + 16 * j : 128 + 32 * wn + 16 * (j - 2)) : 64 * wn + 16 * j;
                    const wmma_h16 bb = frag(Ws + (wr + (lane & 15)) * LD + kk * 16);
#pragma unroll
                    for (int im = 0; im < 4; ++im)
                        if (im < nf) acc[im][j] = wmma_f16(a[im], bb, acc[im][j]);
                }
            }
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        if (im >= nf) continue;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = blockIdx.x * 128 + 32 * wn + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = 64 * wm + 16 * im + wmma_row(i, hi);
                    if (m >= nrows) continue;
                    h16[(size_t) (row0 + m) * F + col] =
                        __half_as_ushort(__float2half_rn(ling_swiglu(acc[im][j][i], acc[im][j + 2][i], limit)));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = blockIdx.x * 256 + 64 * wn + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = 64 * wm + 16 * im + wmma_row(i, hi);
                    if (m < nrows) y32[(size_t) (row0 + m) * C + col] = acc[im][j][i];
                }
            }
        }
    }
#endif
}
// x16 [rows][E] = FP16 of xf [idx[row]][E]
__global__ void gather_f16_kernel(const float* __restrict__ xf, const int* __restrict__ idx, int E, uint16_t* __restrict__ x16) {
    const int r = blockIdx.x;
    const float* src = xf + (size_t) idx[r] * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) x16[(size_t) r * E + c] = __half_as_ushort(__float2half_rn(src[c]));
}

struct DevScratch {
    uint16_t* x16 = nullptr;
    size_t x16_n = 0;
    int4* tiles = nullptr;
    size_t tiles_n = 0;
    const uint8_t** eptr = nullptr;
    size_t eptr_n = 0;
};
DevScratch g_scr[16];

bool rdna_gpu() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    const std::string a = p.gcnArchName;
    return a.rfind("gfx11", 0) == 0 || a.rfind("gfx12", 0) == 0;
}
template <int TY, bool GU>
void launch(dim3 g, cudaStream_t s, const uint8_t* const* eptr, const int4* tiles, size_t off, size_t rb,
            const uint16_t* x16, int K, int F, int C, float limit, uint16_t* h16, float* y32) {
    moe256_kernel<TY, GU><<<g, 256, 0, s>>>(eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32);
}
template <bool GU>
bool launch_ty(int ty, dim3 g, cudaStream_t s, const uint8_t* const* eptr, const int4* tiles, size_t off, size_t rb,
               const uint16_t* x16, int K, int F, int C, float limit, uint16_t* h16, float* y32) {
    switch (ty) {
    case kIQ2_XXS: launch<kIQ2_XXS, GU>(g, s, eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32); return true;
    case kIQ2_XS: launch<kIQ2_XS, GU>(g, s, eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32); return true;
    case kIQ2_S: launch<kIQ2_S, GU>(g, s, eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32); return true;
    case kIQ3_XXS: launch<kIQ3_XXS, GU>(g, s, eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32); return true;
    case kIQ3_S: launch<kIQ3_S, GU>(g, s, eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32); return true;
    case kIQ1_S: launch<kIQ1_S, GU>(g, s, eptr, tiles, off, rb, x16, K, F, C, limit, h16, y32); return true;
    default: return false;
    }
}
}  // namespace

// The routed experts of a staged set on the matrix cores: gate/up (type tg, gate's rows at tr[0], up's at tr[1] of
// each slot's blob) with Ling's SwiGLU into h [rows][F], then down (type td at tr[2]) into y [rows][E].  Rows in
// moe_sort's order: d_bounds [n_slots + 1] (on the device), idx [rows] the token of each row in xf [T][E].  false:
// nothing done (another type, shape or GPU; LING_RDNA_MOE=0) - the caller runs iq::set_gate_up / set_down.
bool moe_set(int tg, int td, const uint8_t* wbase, size_t stride, const size_t* tr, const int* d_bounds, int n_slots,
             int E, int F, float limit, const float* xf, const int* idx, uint16_t* h16, float* y, cudaStream_t s, bool do_gu) {
    static const bool on = !(std::getenv("LING_RDNA_MOE") && !std::atoi(std::getenv("LING_RDNA_MOE")));
    if (!on || !moe_type(tg) || !moe_type(td) || E % 256 || F % 256 || n_slots <= 0 || !rdna_gpu()) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    DevScratch& sc = g_scr[dev & 15];
    std::vector<int> hb((size_t) n_slots + 1);
    if (cudaMemcpyAsync(hb.data(), d_bounds, hb.size() * sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess)
        return false;
    const int rows = hb[(size_t) n_slots];
    if (rows <= 0) return true;
    std::vector<int4> tl;
    for (int e = 0; e < n_slots; ++e)
        for (int r = hb[(size_t) e]; r < hb[(size_t) e + 1]; r += 128) tl.push_back(make_int4(e, r, std::min(128, hb[(size_t) e + 1] - r), 0));
    if (tl.empty()) return true;
    auto grow = [](auto*& p, size_t& have, size_t need, size_t elem) {
        if (have >= need) return true;
        if (p) cudaFree((void*) p);
        p = nullptr;
        if (cudaMalloc((void**) &p, need * elem) != cudaSuccess) return false;
        have = need;
        return true;
    };
    if (!grow(sc.x16, sc.x16_n, (size_t) rows * E, 2) || !grow(sc.tiles, sc.tiles_n, tl.size(), sizeof(int4)) ||
        !grow(sc.eptr, sc.eptr_n, (size_t) n_slots, sizeof(void*)))
        return false;
    std::vector<const uint8_t*> ep((size_t) n_slots);
    for (int e = 0; e < n_slots; ++e) ep[(size_t) e] = wbase + (size_t) e * stride + tr[0];
    cudaMemcpyAsync(sc.tiles, tl.data(), tl.size() * sizeof(int4), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(sc.eptr, ep.data(), ep.size() * sizeof(void*), cudaMemcpyHostToDevice, s);
    if (do_gu) gather_f16_kernel<<<rows, 256, 0, s>>>(xf, idx, E, sc.x16);
    const size_t rb_gu = (size_t) (E / 256) * block_bytes(tg), rb_d = (size_t) (F / 256) * block_bytes(td);
    if (do_gu && !launch_ty<true>(tg, dim3((unsigned) (F / 128), (unsigned) tl.size()), s, sc.eptr, sc.tiles, tr[1] - tr[0], rb_gu,
                         sc.x16, E, F, E, limit, h16, nullptr))
        return false;
    if (!launch_ty<false>(td, dim3((unsigned) (E / 256), (unsigned) tl.size()), s, sc.eptr, sc.tiles, tr[2] - tr[0], rb_d,
                          h16, F, F, E, limit, nullptr, y))
        return false;
    // (the cudaMemcpyAsync sources above are host vectors: the stream must not outlive them)
    return cudaStreamSynchronize(s) == cudaSuccess && cudaGetLastError() == cudaSuccess;
}
}  // namespace ling_rdna
