// ling-amd: the tiled MLA prompt attention's inner loop as one matrix-core kernel a key tile. Project Maya's tiled path
// runs, for each (key tile, query tile), two strided-batched GEMMs into an F32 score matrix, the online softmax kernel and
// a P.V GEMM - the scores go through memory (~2.3 TFLOPS on a Radeon 8060S at 16K). Here a block holds 64 query rows of
// one head; the key tile's keys go through LDS 64 at a time (nope 128 + rope 64 dims, V transposed); scores, the causal
// mask, the online softmax (the running max / sum / output in the same m / l / O_acc arrays) and P.V stay in registers
// and LDS. Same arithmetic shape (FP16 operands, F32 sums, P rounded to FP16 for P.V), a finer online-softmax step.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <cuda_runtime.h>
#include "maya/kernels/rdna_wmma.hpp"

namespace ling_rdna {
namespace {
constexpr int QN = 128, QR = 64, QK = QN + QR, VH = 128;   // the MLA shapes this kernel takes
constexpr int ROWS = 64, CHK = 32, KLD = QK + 8, VLD = CHK + 8, PLD = CHK + 8, NT = CHK / 16;

#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 ld16(const _Float16* p) {
    union {
        uint4 u[2];
        maya::kernels::wmma_h16 v;
    } f;
    f.u[0] = *(const uint4*) p, f.u[1] = *(const uint4*) (p + 8);
    return f.v;
}
__device__ __forceinline__ float rowmax16(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
__device__ __forceinline__ float rowsum16(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
#endif

// grid (ceil(T / 64), H), 128 threads: wave w the rows q0b + 16 w .. + 16 of head blockIdx.y
__global__ void __launch_bounds__(128) mla_flash_tile_kernel(const _Float16* __restrict__ kn, const _Float16* __restrict__ kpe,
                                                             const _Float16* __restrict__ v, const _Float16* __restrict__ qn,
                                                             const _Float16* __restrict__ qpe, int T, int pos0, int k0,
                                                             int BK, float scale, float* __restrict__ m_buf,
                                                             float* __restrict__ l_buf, float* __restrict__ o_acc) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) _Float16 Ks[CHK * KLD];
    __shared__ __align__(16) _Float16 Vt[VH * VLD];
    __shared__ __align__(16) _Float16 Ps[4 * 16 * PLD];
    __shared__ __align__(16) _Float16 Qs[ROWS * KLD];   // the block's 64 query rows, nope + rope
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hi = lane >> 4, l16 = lane & 15;
    const int h = blockIdx.y, q0b = blockIdx.x * ROWS, r0 = q0b + 16 * w;
    // the block's keys: up to the causal limit of its last row, within the tile
    const int last_row = min(T - 1, q0b + ROWS - 1);
    const int kend = min(BK, pos0 + last_row - k0 + 1);
    if (kend <= 0) return;   // (block-uniform: no barrier reached)
    const _Float16* knh = kn + (size_t) h * BK * QN;
    const _Float16* vh = v + (size_t) h * BK * VH;

    // Q into LDS once (rows past T: zeros); read back as A operands (row = l16) in the score loop
    for (int e = tid; e < ROWS * (QK / 8); e += 128) {
        const int rr = e / (QK / 8), c8 = (e % (QK / 8)) * 8, row = q0b + rr;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row < T)
            val = c8 < QN ? *(const uint4*) (qn + ((size_t) h * T + row) * QN + c8)
                          : *(const uint4*) (qpe + ((size_t) h * T + row) * QR + (c8 - QN));
        *(uint4*) (Qs + rr * KLD + c8) = val;
    }
    const _Float16* qw = Qs + (16 * w + l16) * KLD;
    // the running state of the lane's 8 rows, and its share of O (8 tiles of 16 value columns)
    float mi[8], li[8];
    wmma_f8 oacc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + wmma_row(i, hi);
        mi[i] = row < T ? m_buf[(size_t) h * T + row] : -INFINITY;
        li[i] = row < T ? l_buf[(size_t) h * T + row] : 0.0f;
    }
#pragma unroll
    for (int nv = 0; nv < 8; ++nv)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = r0 + wmma_row(i, hi);
            oacc[nv][i] = row < T ? o_acc[((size_t) h * T + row) * VH + 16 * nv + l16] : 0.0f;
        }
    _Float16* pw = Ps + w * 16 * PLD;
    const int wave_last = min(T - 1, r0 + 15);

    for (int c0 = 0; c0 < kend; c0 += CHK) {
        __syncthreads();   // (the previous chunk's reads of Ks / Vt done)
        for (int e = tid; e < CHK * (QK / 8); e += 128) {   // keys: 8 halves a thread a step
            const int j = e / (QK / 8), c8 = (e % (QK / 8)) * 8, key = c0 + j;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (key < kend)
                val = c8 < QN ? *(const uint4*) (knh + (size_t) key * QN + c8)
                              : *(const uint4*) (kpe + (size_t) (k0 + key) * QR + (c8 - QN));
            *(uint4*) (Ks + j * KLD + c8) = val;
        }
        for (int e = tid; e < CHK * VH; e += 128) {   // V transposed: Vt[d][key]
            const int j = e / VH, d = e % VH, key = c0 + j;
            Vt[d * VLD + j] = key < kend ? vh[(size_t) key * VH + d] : (_Float16) 0.0f;
        }
        __syncthreads();
        const bool active = pos0 + wave_last >= k0 + c0 && r0 < T;   // (wave-uniform)
        if (active) {
            wmma_f8 sacc[NT];   // (the scores, then P in place)
#pragma unroll
            for (int n = 0; n < NT; ++n) sacc[n] = wmma_f8{};
#pragma unroll
            for (int kk = 0; kk < 12; ++kk) {
                const wmma_h16 qa = ld16(qw + 16 * kk);
#pragma unroll
                for (int n = 0; n < NT; ++n) sacc[n] = wmma_f16(qa, ld16(Ks + (16 * n + l16) * KLD + 16 * kk), sacc[n]);
            }
            // mask, the row max, the new running max
            float rmax[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) rmax[i] = -INFINITY;
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = r0 + wmma_row(i, hi), key = c0 + 16 * n + l16;
                    const bool ok = key < kend && k0 + key <= pos0 + row && row < T;
                    const float s = ok ? sacc[n][i] * scale : -INFINITY;
                    sacc[n][i] = s;
                    rmax[i] = fmaxf(rmax[i], s);
                }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float mx = rowmax16(rmax[i]);
                const float mn = fmaxf(mi[i], mx);
                const float alpha = mn == -INFINITY ? 1.0f : expf(mi[i] - mn);
                float rs = 0.0f;
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const float p = sacc[n][i] == -INFINITY ? 0.0f : expf(sacc[n][i] - mn);
                    sacc[n][i] = p;
                    rs += p;
                }
                li[i] = li[i] * alpha + rowsum16(rs);
                mi[i] = mn;
#pragma unroll
                for (int nv = 0; nv < 8; ++nv) oacc[nv][i] *= alpha;
            }
            // P (FP16) to the wave's LDS rows, as A operands back (row = l16)
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) pw[wmma_row(i, hi) * PLD + 16 * n + l16] = (_Float16) sacc[n][i];
        }
        __syncthreads();
        if (active) {
#pragma unroll
            for (int kk = 0; kk < NT; ++kk) {
                const wmma_h16 pa = ld16(pw + l16 * PLD + 16 * kk);
#pragma unroll
                for (int nv = 0; nv < 8; ++nv) oacc[nv] = wmma_f16(pa, ld16(Vt + (16 * nv + l16) * VLD + 16 * kk), oacc[nv]);
            }
        }
    }
    // the state back
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + wmma_row(i, hi);
        if (row >= T) continue;
        if (l16 == 0) m_buf[(size_t) h * T + row] = mi[i], l_buf[(size_t) h * T + row] = li[i];
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) o_acc[((size_t) h * T + row) * VH + 16 * nv + l16] = oacc[nv][i];
    }
#endif
}
}  // namespace

// one key tile [k0, k0 + BK) of the tiled MLA prompt attention for every query row and head, in place of its query-tile
// loop (two score GEMMs, mla_online_softmax, the P.V GEMM). kn [H][BK][128], kpe [S][64] (whole cache, row k0 first
// used), v [H][BK][128], qn [H][T][128], qpe [H][T][64] (FP16); m, l [H][T] and o [H][T][128] (F32) the running state.
// false: not taken (other shapes, LING_MLA_FLASH=0) - the caller runs its own loop.
bool mla_flash_tile(const uint16_t* kn, const uint16_t* kpe, const uint16_t* v, const uint16_t* qn, const uint16_t* qpe,
                    int H, int T, int pos0, int k0, int BK, int qk_nope, int qk_rope, int v_head, float scale, float* m,
                    float* l, float* o, cudaStream_t s) {
    static const bool on = !(std::getenv("LING_MLA_FLASH") && !std::atoi(std::getenv("LING_MLA_FLASH")));   // (gated: on; =0 off)
    if (!on || qk_nope != QN || qk_rope != QR || v_head != VH || T <= 0 || BK <= 0 || ((uintptr_t) kn & 15) ||
        ((uintptr_t) v & 15) || ((uintptr_t) qn & 15) || ((uintptr_t) qpe & 15) || ((uintptr_t) kpe & 15))
        return false;
    mla_flash_tile_kernel<<<dim3((unsigned) ((T + ROWS - 1) / ROWS), (unsigned) H), 128, 0, s>>>(
        (const _Float16*) kn, (const _Float16*) kpe, (const _Float16*) v, (const _Float16*) qn, (const _Float16*) qpe, T,
        pos0, k0, BK, scale, m, l, o);
    return cudaGetLastError() == cudaSuccess;
}

// ---- MLA decode on the matrix cores (LING_MLA_DEC_WMMA=1) ---------------------------------------------------------
// glmd_dec's mla_dec_kernel (one query token, the latent cache as K and V) with scalar FP32 FMAs and two head groups -
// every latent read twice - ran at ~16 GB/s on a Radeon 8060S at 16K. Here a block holds all 32 heads: the absorbed
// query (FP16) in LDS, the cells 16 at a time (FP16 latents, Maya's INT8 records decoded exactly as mla_dec stages
// them, then k_pe); wave w = (head group w / 4, value quarter w % 4): S = Q.L^T in 36 WMMA steps, the online softmax
// on the C layout, O[:, 128 q ..] += P.L. Same partition into splits and partial layout as mla_dec (its combine).
namespace {
constexpr int DL = 512, DR = 64, DK2 = DL + DR, DKL2 = DK2 + 8, DH = 32, DC = 16, DPLD = DC + 8, DREC8 = DL + DL / 16;
__global__ void __launch_bounds__(256) mla_dec_wmma_kernel(const float* __restrict__ q_abs, const float* __restrict__ q,
                                                          int q_stride, int q_pe_off, const void* __restrict__ lat,
                                                          int lat_q8, const _Float16* __restrict__ k_pe,
                                                          const int* __restrict__ cells, int n_sel,
                                                          const int* __restrict__ n_sel_dev, float scale, int s_max,
                                                          float* __restrict__ part) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) _Float16 Qs[DH * DKL2];
    __shared__ __align__(16) _Float16 Ks[DC * DKL2];
    __shared__ __align__(16) _Float16 Ps[8 * 16 * DPLD];
    __shared__ int sc[DC];
    const int n = n_sel_dev != nullptr ? min(n_sel, *n_sel_dev) : n_sel;
    const int n32 = (n + 31) / 32, S = min(n32, s_max), b = blockIdx.x;
    if (b >= S) return;
    const int cb = (int) ((long long) b * n32 / S) * 32, ce = min(n, (int) ((long long) (b + 1) * n32 / S) * 32);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hi = lane >> 4, l16 = lane & 15;
    const int hg = w >> 2, vq = w & 3;
    for (int e = tid; e < DH * (DK2 / 4); e += 256) {
        const int h = e / (DK2 / 4), d = (e % (DK2 / 4)) * 4;
        const float4 v = d < DL ? *(const float4*) (q_abs + (size_t) h * DL + d)
                                : *(const float4*) (q + (size_t) h * q_stride + q_pe_off + (d - DL));
        _Float16* o = Qs + h * DKL2 + d;
        o[0] = (_Float16) v.x, o[1] = (_Float16) v.y, o[2] = (_Float16) v.z, o[3] = (_Float16) v.w;
    }
    float mi[8], li[8];
    wmma_f8 oacc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) mi[i] = -INFINITY, li[i] = 0.0f;
#pragma unroll
    for (int nv = 0; nv < 8; ++nv) oacc[nv] = wmma_f8{};
    const _Float16* qrow = Qs + (16 * hg + l16) * DKL2;
    _Float16* pw = Ps + w * 16 * DPLD;
    for (int c0 = cb; c0 < ce; c0 += DC) {
        __syncthreads();
        if (tid < DC) sc[tid] = c0 + tid < ce ? cells[c0 + tid] : -1;
        __syncthreads();
        if (lat_q8) {
            for (int e = tid; e < DC * (DL / 16); e += 256) {   // 16 codes a thread a step
                const int s = e / (DL / 16), j = e % (DL / 16), c = sc[s];
                _Float16* d = Ks + s * DKL2 + 16 * j;
                if (c < 0) {
                    *(uint4*) d = make_uint4(0u, 0u, 0u, 0u), *(uint4*) (d + 8) = make_uint4(0u, 0u, 0u, 0u);
                    continue;
                }
                const uint8_t* rec = (const uint8_t*) lat + (size_t) c * DREC8;
                const uint4 v = *(const uint4*) (rec + 16 * j);
                const _Float16 sh = ((const _Float16*) (rec + DL))[j >> 1];
                const int8_t* cb8 = (const int8_t*) &v;
                union { uint4 u[2]; _Float16 h[16]; } t;
#pragma unroll
                for (int z = 0; z < 16; ++z) t.h[z] = (_Float16) (float) cb8[z] * sh;
                *(uint4*) d = t.u[0], *(uint4*) (d + 8) = t.u[1];
            }
        } else {
            for (int e = tid; e < DC * (DL / 8); e += 256) {
                const int s = e / (DL / 8), j = e % (DL / 8), c = sc[s];
                *(uint4*) (Ks + s * DKL2 + 8 * j) =
                    c >= 0 ? ((const uint4*) lat)[(size_t) c * (DL / 8) + j] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < DC * (DR / 8)) {
            const int s = tid / (DR / 8), j = tid % (DR / 8), c = sc[s];
            *(uint4*) (Ks + s * DKL2 + DL + 8 * j) =
                c >= 0 ? ((const uint4*) k_pe)[(size_t) c * (DR / 8) + j] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        wmma_f8 sacc = wmma_f8{};
        const _Float16* krow = Ks + l16 * DKL2;
#pragma unroll 4
        for (int kk = 0; kk < DK2 / 16; ++kk) sacc = wmma_f16(ld16(qrow + 16 * kk), ld16(krow + 16 * kk), sacc);
        const bool ok = sc[l16] >= 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s = ok ? sacc[i] * scale : -INFINITY;
            const float mn = fmaxf(mi[i], rowmax16(s));
            const float alpha = mn == -INFINITY ? 1.0f : expf(mi[i] - mn);
            const float p = s == -INFINITY ? 0.0f : expf(s - mn);
            li[i] = li[i] * alpha + rowsum16(p);
            mi[i] = mn;
#pragma unroll
            for (int nv = 0; nv < 8; ++nv) oacc[nv][i] *= alpha;
            pw[wmma_row(i, hi) * DPLD + l16] = (_Float16) p;
        }
        __syncthreads();
        const wmma_h16 pa = ld16(pw + l16 * DPLD);
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) {
            const int col = 128 * vq + 16 * nv + l16;
            wmma_h16 vb;
#pragma unroll
            for (int z = 0; z < 16; ++z) vb[z] = Ks[z * DKL2 + col];
            oacc[nv] = wmma_f16(pa, vb, oacc[nv]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 16 * hg + wmma_row(i, hi);
        float* pp = part + ((size_t) b * DH + h) * (DL + 2);
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) pp[128 * vq + 16 * nv + l16] = oacc[nv][i];
        if (vq == 0 && l16 == 0) pp[DL] = mi[i], pp[DL + 1] = li[i];
    }
#endif
}

// ---- LING_MLA_DEC_WMMA=2: the same partials without the redundant work ----
// The kernel above has each of a head group's 4 waves compute the group's full scores (4x the Q.L^T WMMA) and gathers
// the P.V operand from LDS one half at a time (128 reads a lane a 16-cell tile). Here: the query is FP16 in global memory
// (a tiny kernel; L1/L2 resident), a 32-cell tile's 4 score blocks (2 head groups x 2 cell halves) are split over the 8
// waves by halves of k (the keys' operands straight from the cache, 32 B a lane a step), the halves summed in LDS; the
// latents are staged once, transposed, so P.V's operand is one 32 B LDS read; the online softmax runs a row a lane.
constexpr int T2 = 32, VLD2 = T2 + 8;

__global__ void __launch_bounds__(256) mla_dec_qh_kernel(const float* __restrict__ q_abs, const float* __restrict__ q,
                                                         int q_stride, int q_pe_off, _Float16* __restrict__ qh) {
#if defined(MAYA_RDNA_WMMA)
    for (int e = threadIdx.x; e < DH * DK2; e += 256) {
        const int h = e / DK2, d = e % DK2;
        const float v = d < DL ? q_abs[(size_t) h * DL + d] : q[(size_t) h * q_stride + q_pe_off + (d - DL)];
        qh[e] = (_Float16) v;
    }
#endif
}

#if defined(MAYA_RDNA_WMMA)
// a cell's 16 values of k-step kk (32 latent steps, then 4 of k_pe); INT8 records decoded as the kernel above does
__device__ __forceinline__ maya::kernels::wmma_h16 ldk(const void* __restrict__ lat, int lat_q8,
                                                       const _Float16* __restrict__ k_pe, int c, int kk) {
    maya::kernels::wmma_h16 r = {};
    if (c < 0) return r;
    if (kk >= DL / 16) return ld16(k_pe + (size_t) c * DR + 16 * (kk - DL / 16));
    if (!lat_q8) return ld16((const _Float16*) lat + (size_t) c * DL + 16 * kk);
    const uint8_t* rec = (const uint8_t*) lat + (size_t) c * DREC8;
    const uint4 v = *(const uint4*) (rec + 16 * kk);
    const _Float16 sh = ((const _Float16*) (rec + DL))[kk >> 1];
    const int8_t* c8 = (const int8_t*) &v;
#pragma unroll
    for (int z = 0; z < 16; ++z) r[z] = (_Float16) (float) c8[z] * sh;
    return r;
}
#endif

__global__ void __launch_bounds__(256) mla_dec_wmma2_kernel(const _Float16* __restrict__ qh, const void* __restrict__ lat,
                                                           int lat_q8, const _Float16* __restrict__ k_pe,
                                                           const int* __restrict__ cells, int n_sel,
                                                           const int* __restrict__ n_sel_dev, float scale, int s_max,
                                                           float* __restrict__ part, int skip = 0) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) _Float16 Vt[DL * VLD2];   // the tile's latents, transposed: [column][cell]
    __shared__ __align__(16) float Sp[4][2][256];      // score blocks x k halves, C layout as [row][col]
    const int n = n_sel_dev != nullptr ? min(n_sel, *n_sel_dev) : n_sel;
    const int n32 = (n + 31) / 32, S = min(n32, s_max), b = blockIdx.x;
    if (b >= S) return;
    const int cb = (int) ((long long) b * n32 / S) * 32, ce = min(n, (int) ((long long) (b + 1) * n32 / S) * 32);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hi = lane >> 4, l16 = lane & 15;
    const int st = w >> 1, kh = w & 1, shg = st >> 1, scb = st & 1;   // score role
    const int hg = w >> 2, vq = w & 3;                                // P.V role
    const _Float16* qrow = qh + (size_t) (16 * shg + l16) * DK2;
    float m_r = -INFINITY, l_r = 0.0f;   // row l16 of head group hg
    wmma_f8 oacc[8];
#pragma unroll
    for (int nv = 0; nv < 8; ++nv) oacc[nv] = wmma_f8{};
    for (int c0 = cb; c0 < ce; c0 += T2) {
        __syncthreads();
        for (int e = (skip & 2) ? T2 * (DL / 8) : tid; e < T2 * (DL / 8); e += 256) {
            const int s = e & (T2 - 1), j = e >> 5;
            const int ci = c0 + s, c = ci < ce ? cells[ci] : -1;
            union { uint4 u; _Float16 h[8]; } t;
            t.u = make_uint4(0u, 0u, 0u, 0u);
            if (c >= 0) {
                if (!lat_q8) {
                    t.u = ((const uint4*) lat)[(size_t) c * (DL / 8) + j];
                } else {
                    const uint8_t* rec = (const uint8_t*) lat + (size_t) c * DREC8;
                    const uint2 v = *(const uint2*) (rec + 8 * j);
                    const _Float16 sh = ((const _Float16*) (rec + DL))[j >> 2];
                    const int8_t* c8 = (const int8_t*) &v;
#pragma unroll
                    for (int z = 0; z < 8; ++z) t.h[z] = (_Float16) (float) c8[z] * sh;
                }
            }
#pragma unroll
            for (int z = 0; z < 8; ++z) if (!(skip & 2)) Vt[(8 * j + z) * VLD2 + s] = t.h[z];
        }
        {
            const int ci = c0 + 16 * scb + l16, c = ci < ce ? cells[ci] : -1;
            wmma_f8 sacc = wmma_f8{};
#pragma unroll 6
            for (int kk = kh * 18; kk < kh * 18 + 18; ++kk)
                if (!(skip & 1)) sacc = wmma_f16(ld16(qrow + 16 * kk), ldk(lat, lat_q8, k_pe, c, kk), sacc);
#pragma unroll
            for (int i = 0; i < 8; ++i) Sp[st][kh][wmma_row(i, hi) * 16 + l16] = sacc[i];
        }
        __syncthreads();
        float p[T2], mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < T2; ++c) {
            const int t = hg * 2 + (c >> 4), idx = l16 * 16 + (c & 15);
            float s = (Sp[t][0][idx] + Sp[t][1][idx]) * scale;
            if (c0 + c >= ce) s = -INFINITY;
            p[c] = s;
            mx = fmaxf(mx, s);
        }
        const float mn = fmaxf(m_r, mx);
        const float alpha = mn == -INFINITY ? 1.0f : expf(m_r - mn);
        float sum = 0.0f;
        wmma_h16 pa0, pa1;
#pragma unroll
        for (int c = 0; c < T2; ++c) {
            const float pv = (skip & 8) ? p[c] : (p[c] == -INFINITY ? 0.0f : expf(p[c] - mn));
            sum += pv;
            if (c < 16) pa0[c] = (_Float16) pv; else pa1[c - 16] = (_Float16) pv;
        }
        l_r = l_r * alpha + sum;
        m_r = mn;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = __shfl(alpha, wmma_row(i, hi), 32);
#pragma unroll
            for (int nv = 0; nv < 8; ++nv) oacc[nv][i] *= a;
        }
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) {
            const _Float16* vr = Vt + (128 * vq + 16 * nv + l16) * VLD2;
            if (!(skip & 4)) oacc[nv] = wmma_f16(pa0, ld16(vr), oacc[nv]);
            if (!(skip & 4)) oacc[nv] = wmma_f16(pa1, ld16(vr + 16), oacc[nv]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float* pp = part + ((size_t) b * DH + 16 * hg + wmma_row(i, hi)) * (DL + 2);
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) pp[128 * vq + 16 * nv + l16] = oacc[nv][i];
    }
    if (vq == 0 && hi == 0) {
        float* pp = part + ((size_t) b * DH + 16 * hg + l16) * (DL + 2);
        pp[DL] = m_r, pp[DL + 1] = l_r;
    }
#endif
}

// ---- LING_MLA_DEC_WMMA=3: wmma2 + splits that follow the live length + next tile in flight + paired transpose ----
// S = min(s_max, n32 / 4) (at least 4 tiles a split: short contexts no longer pay 128 blocks' partials and combine);
// its own combine computes the same S. The next tile's latents are read into registers while this tile's scores and
// P.V run; the transpose writes two cells (a half2) at a time.
constexpr int kMinTiles3 = 4;
__device__ __forceinline__ int splits3(int n32, int s_max) { return max(1, min(s_max, n32 / kMinTiles3)); }

__global__ void __launch_bounds__(256) mla_dec_wmma3_kernel(const _Float16* __restrict__ qh, const void* __restrict__ lat,
                                                           int lat_q8, const _Float16* __restrict__ k_pe,
                                                           const int* __restrict__ cells, int n_sel,
                                                           const int* __restrict__ n_sel_dev, float scale, int s_max,
                                                           float* __restrict__ part) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) _Float16 Vt[DL * VLD2];
    __shared__ __align__(16) float Sp[4][2][256];
    const int n = n_sel_dev != nullptr ? min(n_sel, *n_sel_dev) : n_sel;
    const int n32 = (n + 31) / 32, S = splits3(n32, s_max), b = blockIdx.x;
    if (b >= S) return;
    const int cb = (int) ((long long) b * n32 / S) * 32, ce = min(n, (int) ((long long) (b + 1) * n32 / S) * 32);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hi = lane >> 4, l16 = lane & 15;
    const int st = w >> 1, kh = w & 1, shg = st >> 1, scb = st & 1;
    const int hg = w >> 2, vq = w & 3;
    const _Float16* qrow = qh + (size_t) (16 * shg + l16) * DK2;
    float m_r = -INFINITY, l_r = 0.0f;
    wmma_f8 oacc[8];
#pragma unroll
    for (int nv = 0; nv < 8; ++nv) oacc[nv] = wmma_f8{};
    // thread item k (4 of them): cells 2 sp, 2 sp + 1 of the tile, columns 8 j .. 8 j + 7
    uint4 rv[4][2];
    _Float16 rs[4][2];
    auto fetch = [&](int cc) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = tid + 256 * k, sp = e & 15, j = e >> 4;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int ci = cc + 2 * sp + u, c = ci < ce ? cells[ci] : -1;
                rv[k][u] = make_uint4(0u, 0u, 0u, 0u);
                rs[k][u] = (_Float16) 0.0f;
                if (c >= 0) {
                    if (!lat_q8) {
                        rv[k][u] = ((const uint4*) lat)[(size_t) c * (DL / 8) + j];
                    } else {
                        const uint8_t* rec = (const uint8_t*) lat + (size_t) c * DREC8;
                        const uint2 v = *(const uint2*) (rec + 8 * j);
                        rv[k][u].x = v.x, rv[k][u].y = v.y;
                        rs[k][u] = ((const _Float16*) (rec + DL))[j >> 2];
                    }
                }
            }
        }
    };
    auto stash = [&]() {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = tid + 256 * k, sp = e & 15, j = e >> 4;
            union { uint4 u; _Float16 h[8]; } a[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (!lat_q8) {
                    a[u].u = rv[k][u];
                } else {
                    const uint2 v = make_uint2(rv[k][u].x, rv[k][u].y);
                    const int8_t* c8 = (const int8_t*) &v;
#pragma unroll
                    for (int z = 0; z < 8; ++z) a[u].h[z] = (_Float16) (float) c8[z] * rs[k][u];
                }
            }
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                union { _Float16 h[2]; uint32_t u; } pr;
                pr.h[0] = a[0].h[z], pr.h[1] = a[1].h[z];
                *(uint32_t*) (Vt + (8 * j + z) * VLD2 + 2 * sp) = pr.u;
            }
        }
    };
    fetch(cb);
    for (int c0 = cb; c0 < ce; c0 += T2) {
        __syncthreads();
        stash();
        fetch(c0 + T2);   // the next tile's latents in flight under this tile's work
        {
            const int ci = c0 + 16 * scb + l16, c = ci < ce ? cells[ci] : -1;
            wmma_f8 sacc = wmma_f8{};
#pragma unroll 6
            for (int kk = kh * 18; kk < kh * 18 + 18; ++kk)
                sacc = wmma_f16(ld16(qrow + 16 * kk), ldk(lat, lat_q8, k_pe, c, kk), sacc);
#pragma unroll
            for (int i = 0; i < 8; ++i) Sp[st][kh][wmma_row(i, hi) * 16 + l16] = sacc[i];
        }
        __syncthreads();
        float p[T2], mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < T2; ++c) {
            const int t = hg * 2 + (c >> 4), idx = l16 * 16 + (c & 15);
            float s = (Sp[t][0][idx] + Sp[t][1][idx]) * scale;
            if (c0 + c >= ce) s = -INFINITY;
            p[c] = s;
            mx = fmaxf(mx, s);
        }
        const float mn = fmaxf(m_r, mx);
        const float alpha = mn == -INFINITY ? 1.0f : expf(m_r - mn);
        float sum = 0.0f;
        wmma_h16 pa0, pa1;
#pragma unroll
        for (int c = 0; c < T2; ++c) {
            const float pv = p[c] == -INFINITY ? 0.0f : expf(p[c] - mn);
            sum += pv;
            if (c < 16) pa0[c] = (_Float16) pv; else pa1[c - 16] = (_Float16) pv;
        }
        l_r = l_r * alpha + sum;
        m_r = mn;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = __shfl(alpha, wmma_row(i, hi), 32);
#pragma unroll
            for (int nv = 0; nv < 8; ++nv) oacc[nv][i] *= a;
        }
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) {
            const _Float16* vr = Vt + (128 * vq + 16 * nv + l16) * VLD2;
            oacc[nv] = wmma_f16(pa0, ld16(vr), oacc[nv]);
            oacc[nv] = wmma_f16(pa1, ld16(vr + 16), oacc[nv]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float* pp = part + ((size_t) b * DH + 16 * hg + wmma_row(i, hi)) * (DL + 2);
#pragma unroll
        for (int nv = 0; nv < 8; ++nv) pp[128 * vq + 16 * nv + l16] = oacc[nv][i];
    }
    if (vq == 0 && hi == 0) {
        float* pp = part + ((size_t) b * DH + 16 * hg + l16) * (DL + 2);
        pp[DL] = m_r, pp[DL + 1] = l_r;
    }
#endif
}

// one block a head: the S partials merged in f32 (glmd's combine rule), ctx = O / l
__global__ void __launch_bounds__(256) mla_dec_comb3_kernel(const float* __restrict__ part, int n_sel,
                                                           const int* __restrict__ n_sel_dev, int s_max,
                                                           float* __restrict__ ctx) {
    __shared__ float s_w[128];
    __shared__ float s_inv;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int n = n_sel_dev != nullptr ? min(n_sel, *n_sel_dev) : n_sel;
    const int S = max(1, min(s_max, ((n + 31) / 32) / kMinTiles3));
    if (tid < 32) {
        float mb[4], lb[4], M = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = tid + 32 * k;
            const float* pb = part + ((size_t) b * DH + h) * (DL + 2);
            mb[k] = b < S ? pb[DL] : -INFINITY;
            lb[k] = b < S ? pb[DL + 1] : 0.0f;
            M = fmaxf(M, mb[k]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor(M, o, 32));
        float L = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float wv = mb[k] == -INFINITY ? 0.0f : expf(mb[k] - M);
            s_w[tid + 32 * k] = wv;
            L += wv * lb[k];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) L += __shfl_xor(L, o, 32);
        if (tid == 0) s_inv = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    for (int c = tid; c < DL; c += 256) {
        float acc = 0.0f;
        for (int b = 0; b < S; ++b) acc += s_w[b] * part[((size_t) b * DH + h) * (DL + 2) + c];
        ctx[(size_t) DL * h + c] = acc * s_inv;
    }
}
}  // namespace

// LING_MLA_DEC_WMMA=3 (the default): the whole decode attention, its own splits and combine; false: not taken
bool mla_dec_wmma3(const float* q_abs, const float* q, int q_stride, int q_pe_off, const void* lat, int lat_q8,
                   const unsigned short* k_pe, const int* cells, int n_sel, const int* n_sel_dev, int n_head,
                   int kv_lora, int qk_rope, float scale, float* part, float* ctx, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    static const int on = std::getenv("LING_MLA_DEC_WMMA") ? std::atoi(std::getenv("LING_MLA_DEC_WMMA")) : 2;   // (opt-in: no gain over wmma2, 2026-12-02)
    static const int sm = std::getenv("LING_MLA_DEC3_SPLITS") ? std::atoi(std::getenv("LING_MLA_DEC3_SPLITS")) : 128;
    if (on != 3 || n_head != DH || kv_lora != DL || qk_rope != DR || n_sel <= 0) return false;
    const int s_max = std::max(1, std::min(128, sm));
    _Float16* qh = (_Float16*) (part + (size_t) 128 * DH * (DL + 2));
    mla_dec_qh_kernel<<<1, 256, 0, s>>>(q_abs, q, q_stride, q_pe_off, qh);
    mla_dec_wmma3_kernel<<<(unsigned) s_max, 256, 0, s>>>(qh, lat, lat_q8, (const _Float16*) k_pe, cells, n_sel,
                                                          n_sel_dev, scale, s_max, part);
    mla_dec_comb3_kernel<<<DH, 256, 0, s>>>(part, n_sel, n_sel_dev, s_max, ctx);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

// false: not taken (LING_MLA_DEC_WMMA unset / 0, other shapes) - glmd_dec runs its own kernel. Writes mla_dec's partials
// for splits [0, S) with S = min(ceil(n / 32), s_max); the caller's combine merges them.
bool mla_dec_wmma(const float* q_abs, const float* q, int q_stride, int q_pe_off, const void* lat, int lat_q8,
                  const unsigned short* k_pe, const int* cells, int n_sel, const int* n_sel_dev, int n_head, int kv_lora,
                  int qk_rope, float scale, int s_max, float* part, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    static const int on = std::getenv("LING_MLA_DEC_WMMA") ? std::atoi(std::getenv("LING_MLA_DEC_WMMA")) : 2;   // (default 2: wmma2; 3: mla_dec_wmma3; 0: scalar)
    if ((on != 1 && on != 2) || n_head != DH || kv_lora != DL || qk_rope != DR || n_sel <= 0) return false;
    if (on == 2) {
        if (s_max > 128) return false;   // the query's FP16 copy lives past 128 splits' partials
        static const int sk = std::getenv("LING_MLA_SKIP") ? std::atoi(std::getenv("LING_MLA_SKIP")) : 0;   // (profiling only: results wrong)
        _Float16* qh = (_Float16*) (part + (size_t) 128 * DH * (DL + 2));
        mla_dec_qh_kernel<<<1, 256, 0, s>>>(q_abs, q, q_stride, q_pe_off, qh);
        mla_dec_wmma2_kernel<<<(unsigned) s_max, 256, 0, s>>>(qh, lat, lat_q8, (const _Float16*) k_pe, cells, n_sel,
                                                              n_sel_dev, scale, s_max, part, sk);
        return cudaGetLastError() == cudaSuccess;
    }
    mla_dec_wmma_kernel<<<(unsigned) s_max, 256, 0, s>>>(q_abs, q, q_stride, q_pe_off, lat, lat_q8,
                                                         (const _Float16*) k_pe, cells, n_sel, n_sel_dev, scale, s_max,
                                                         part);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}
}  // namespace ling_rdna
