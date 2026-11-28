# Changes against Project Maya 1.1.83

All changes are marked `(ling-amd)` in the source.

## Build

- `CMakeLists.txt` (generated): only maya-ling and the five libraries it links (maya_core, maya_kernels,
  maya_kernels_cpu, ggml-base, ggml-cpu), each source file with the definitions, include paths and flags of Project
  Maya's own HIP build. Project Maya 1.1.83 did not build maya-ling for HIP on Windows.
- `build.ps1`: picks Visual Studio 2022 (not 18) and the ROCm SDK from a given Python venv.

## Speed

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

## Correctness

- `src/ling/ling_vision.cu`: on HIP the vision tower's GEMMs read BF16 when its weights are BF16 (they were told FP16
  while the conversion to FP16 was skipped, because the CUDA compute-capability check is true on RDNA 3). Images are
  now seen.

## Tools

- `LING_PROF` (prompt) and `LING_DPROF=1/2/3` (decode per GPU, per part, per kernel): timing profiles, a sync each.
- `tools/make_ids.py`, `tools/detok.py`: token ids from a chat message with the model's own template, and back.
- `run-ling.ps1`: picks the model file, the ROCm runtime and the image conversion.
