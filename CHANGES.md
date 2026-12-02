# Changes against Project Maya 1.1.83

All changes are marked `(ling-amd)` in the source.

## 1.2.0

- `src/ling/ling_model.cu`, `load_layer_weights`: the linear-attention (KDA) layers' projections (q, k, v, output, and
  the two gate inputs: ~68 MB a layer in the GGUF's Q8_0, more than the 8 routed experts a token read) are requantised
  to Q6_K as the model loads (dequantised from Q8_0, then ggml's quantiser, rows over CPU threads; +15-30 s of load).
  Decode +10-14% without drafting (512: 46.7 -> 53.2, 4K 45.4 -> 51.6, 16K 43.1 -> 47.6 tok/s) and +10% with drafting at
  16K (50.8 -> 56.0); drafting at short prompts unchanged (65.4). The tokens change (another rounding); the relative
  gate (README) gives 185/192 against the original path's own 184/192, median log-probability gap 0.015.
  `LING_DENSE_REQ=none`: Q8_0 as in the file; `=q5_k` (+18%, gate 182/192) or `=iq4_nl` (+24%, 180/192) trade more.
- Opt-in, not kept as defaults: `LING_KV=q8` (the `--kv q8` cache from the environment; no decode gain),
  `LING_MOE_PRUNE=t` (experts under t x the top weight dropped; +0-5%).

## 1.1.0

Speed (Maya-L, Radeon 8060S + RX 7900 XT over USB4, greedy; every decode change gives the same token ids in
alternating A/B runs; the prompt kernels passed the relative gate described in README.md):

- `src/ling/ling_rdna_mla.cu` (new kernels in it), `mla_dec_wmma2_kernel`: the MLA decode attention on the matrix
  cores. On HIP the decode ran glmd's scalar kernel, limited by its LDS traffic (each group of 8 heads re-read the
  cache, the query read as F32 per dimension), so its time grew ~6x from 512 to 16K context whatever the split count.
  The new kernel: the query in FP16, 32-cell tiles, the 4 score blocks spread over the 8 waves by halves of k (keys read
  straight from the cache), the latents staged once transposed for P.V, the online softmax a row a lane. 16K: 0.61 ->
  0.34 ms a call, decode 39.3 -> 42.2 tok/s (drafting off), 45.5 -> 49.9 (drafting on). `LING_MLA_DEC_WMMA=0`: the
  scalar kernel; `=1` an older matrix-core variant; `=3` a variant with live-length splits (no gain, other ids).
- The same file's launcher was guarded by a macro that exists only in the device pass, so the opt-in matrix-core MLA
  decode never ran from the host. Fixed (`MAYA_USE_HIP`).
- `src/ling/ling_model.cu`, `transfer_x`: the hidden-state hand-off between the GPUs for a decode step or a draft
  window (up to 16 rows) by two small copy kernels through the pinned host buffer, instead of a device-to-host and a
  host-to-device DMA copy (USB4 has no verified peer access here, so the copy is host-staged). About 0.9 ms a token
  went to the two DMA submissions. Decode +2-3% (512: 45.5 -> 46.7 drafting off, 63.3 -> 65.1 drafting on; 16K:
  42.1 -> 43.0, 49.8 -> 50.8). `LING_XFER_ZC=0`: the DMA copies.
- `src/ling/ling_rdna_mla.cu`, `mla_flash_kernel`: the MLA prompt attention as one matrix-core kernel a key tile
  (scores, mask, online softmax and P.V in registers and LDS) instead of two batched GEMMs through an F32 score
  matrix and a softmax kernel. 16K prompt 754 -> 893 tok/s, 4K 763 -> 845. `LING_MLA_FLASH=0`: off.
- Project Maya 1.1.84's Ling changes merged: expanded K/V tiles kept between prompt chunks (`ling_kv_reuse.hpp`), the
  one-read prompt softmax. 16K prompt 893 -> 916 tok/s.
- `src/kernels/cuda/glm_batch.cu`, `kda_rec_warp_kernel`: the linear-attention recurrence of the prompt a warp a
  head. 16K: 3.32 -> 3.22 s. `LING_KDA_WARP=0`: the split kernel.
- `src/ling/ling_model.cu`: a BF16 copy of each router for decode (half its 5 MB a layer). +1.8% decode.
  `LING_ROUTER_BF16=0`: F32.
- `src/ling/ling_model.cu`: the layer split by capacity: every GPU but the largest takes as many routing layers as fit
  its free memory less a reserve (`LING_SPLIT_RESERVE_GIB`, 4.4 by default; raise it for long contexts). Maya-M gets 15
  layers on the 7900 XT instead of 11 (+3-8% decode). `LING_SPLIT_CAP=0`: the free-memory ratio of 1.0.0.

Profiling switches (timing only, the output is wrong or slowed): `LING_MLA_TIME=1` (a sync around each MLA decode
call), `LING_MLA_EV=1` (GPU events in the scalar kernel), `LING_MLA_SKIP=n` (parts of the matrix-core kernel off),
`LING_XFER_SKIP=1/2` (the hand-off without its data).

## 1.0.0

### Build

- `CMakeLists.txt` (generated): only maya-ling and the five libraries it links (maya_core, maya_kernels,
  maya_kernels_cpu, ggml-base, ggml-cpu), each source file with the definitions, include paths and flags of Project
  Maya's own HIP build. Project Maya 1.1.83 did not build maya-ling for HIP on Windows.
- `build.ps1`: picks Visual Studio 2022 (not 18) and the ROCm SDK from a given Python venv.

### Speed

- `src/ling/ling_model.cu`, `ffn_moe_decode` and `ffn_moe_decode_win`: the shared expert on the main stream (no event
  join between streams inside the token graph). Decode 34.5 -> 44.7 tok/s without drafting, 51.7 -> 64.2 with MTP
  drafting; the same tokens. `LING_SHARED_INLINE=0` restores the old way.
- `src/ling/ling_rdna_dense.cu` (new), `gemm_mat`: the prompt's dense products on the matrix cores (WMMA) from the
  quantized weights, instead of an FP16 decode and BLAS. 4K prompt 460 -> 810 tok/s. `LING_RDNA_GEMM=0`: off.
- `src/ling/ling_rdna_moe.cu` (new), `run_set_on`: the routed experts' down product (and, with `LING_RDNA_MOE=2`,
  gate/up) on matrix-core expert tiles with in-tile i-quant decoders (IQ1_S .. IQ3_S) and Ling's clamped SwiGLU.
- `src/ling/ling_kernels.cu`, `moe_add2_rmsnorm_q8`: the expert sum and the next layer's norm in one launch, the same
  per-element order. `LING_FUSE_SUM=0`: two launches.
- `src/ling/ling_model.cu`: the routing layers split over the GPUs by free memory (Project Maya split them evenly);
  `LING_LAYER_SPLIT=a,b` by hand, with a message when its total does not match the model.
- `src/kernels/cuda/glmd_dec.cu`: the MLA decode kernel on by default on gfx1100 and gfx1101 as well as gfx1151.

### Correctness

- `src/ling/ling_vision.cu`: on HIP the vision tower's GEMMs read BF16 when its weights are BF16 (they were told FP16
  while the conversion to FP16 was skipped, because the CUDA compute-capability check is true on RDNA 3). Images are
  now seen.

### Tools

- `LING_PROF` (prompt) and `LING_DPROF=1/2/3` (decode per GPU, per part, per kernel): timing profiles, a sync each.
- `tools/make_ids.py`, `tools/detok.py`: token ids from a chat message with the model's own template, and back.
- `run-ling.ps1`: picks the model file, the ROCm runtime and the image conversion.
