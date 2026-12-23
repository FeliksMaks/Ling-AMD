# Ling-AMD: Ling-3.2-air on AMD GPUs under Windows

Project Maya's Ling-3.2-air engine (`maya-ling`, from Project Maya 1.1.83) built for AMD GPUs on Windows, with
matrix-core kernels from [MayaInk-AMD](https://github.com/FeliksMaks/MayaInk-AMD), a faster single-token path, and
working vision. Tested on a Radeon 8060S (Strix Halo, 64 GB of system memory) together with an RX 7900 XT 20 GB
connected over USB4, the model split across both.

## Results

Ling-3.2-air Maya-L (IQ3_S, 59.2 GB) on the Radeon 8060S + RX 7900 XT (USB4). Greedy, one request, tok/s.

| | Project Maya 1.1.83, built for Windows | 1.0.0 | 1.1.0 | **1.2.0** |
|---|---|---|---|---|
| Decode, MTP drafting on (default), short prompt | 51.7 | 64.2 | 65.1 | **65.4** |
| Decode, drafting off, short prompt | 34.5 | 44.7 | 46.7 | **53.2** |
| Decode at 16K context, drafting on | | 45.5 | 50.8 | **56.0** |
| Decode at 16K context, drafting off | | 39.3 | 43.0 | **47.6** |
| Prompt, 16,384 tokens | | 754 | 870-1,000 | **890-960** |
| Prompt, 4,096 tokens | 460 | 821 | 765-845 | **850-860** |
| Vision (image input) | runs, but the model does not see the image | works | works | works |

The 16K "1.0.0" column was measured with the 1.0.0 MLA decode kernel and GPU hand-off. Up to 1.1.0 every decode change
gives the same tokens; 1.2.0 stores some weights in another format, so its tokens differ slightly, and it passes the
relative gate (below) at the same agreement as the original weights (185/192 against 184/192). The prompt kernels
were checked with the same gate.

1.2.0 (details in CHANGES.md):

- **Decode +10-14%.** The linear-attention layers' projections were stored at Q8_0 and were the largest read of every
  token (~68 MB a layer, against ~21 MB for the 8 routed experts). They are requantised to Q6_K as the model loads.
  `LING_DENSE_REQ=none` keeps Q8_0 (the 1.1.0 tokens); `q5_k` (+18%) and `iq4_nl` (+24%) trade a little more quality.

Post-1.2.0 RDNA 3 / 3.5 kernel updates (2026-12-22):

- **2 rows/warp `Q6_K` GEMV (`LING_MV_Q6K_RPT=1`, default on for `>=32` WGPs / discrete GPUs)** in `src/ds4/ds4_iq.cu` — reuses quantized `xq/xd` across 2 rows per warp (bit-exact `max_diff=0.000e+00`, standalone cold 165 MB `K=4096 N=12288`: RX 7900 XT `459.7 -> 686.0 GB/s`, `+49.2%`).
- **Auto `S = sms * 4` (`80` splits on 20-WGP `gfx1151`)** in `src/kernels/cuda/glmd_dec.cu` (`LING_MLA_DEC_WMMA_SPLITS` override) — aligns 2 full waves on 40-CU Strix Halo instead of 3.2 waves (`+10.8%` at 16K context).
- **Branchless sign-bit flip `f2_sign`** in `src/ling/ling_rdna_moe.cu` (`IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS/S`).
- **Same-rig A/B (drafting off, `8060S + 7900 XT`, 64 gen):** `512` tok prefill `163.4 -> 214.7 tok/s`, decode `51.24 -> 52.01 tok/s`; `16K` tok decode `46.15 -> 46.86 tok/s`.

1.1.0:

- **Long-context decode +9-12%.** The MLA decode attention runs on the matrix cores. The kernel it replaced was
  limited by on-chip (LDS) traffic, so its time grew ~6x from 512 to 16K tokens: 0.61 -> 0.34 ms a call at 16K.
- **Decode +2-3% everywhere.** The hidden state goes from one GPU to the other by two small copy kernels through
  pinned host memory instead of two DMA copies (there is no peer access over USB4); the DMA submissions cost ~0.9 ms
  a token.
- **Prompt at 16K +15-30%.** The MLA prompt attention as one matrix-core kernel, Project Maya 1.1.84's kept K/V tiles,
  and a warp-per-head linear-attention recurrence.
- **Placement by capacity.** The smaller GPU takes as many routing layers as fit its free memory less a reserve;
  Maya-M now gets 15 layers on the 7900 XT instead of 11.

Maya-M (IQ2_S, 46 GB) on the same pair with 1.1.0: decode 52.8 tok/s (drafting off) and 62.1 (on) at 512 tokens,
48.3 / 41.5 at 16K; prompt 980 tok/s at 16K. Faster than Maya-L without drafting (its smaller layers put 15 of them on
the faster card), not with it; at long context drafting slows Maya-M down, so turn it off there. Single runs.

1.0.0:

- **Decode +24-29%.** Each layer's shared expert ran on a second GPU stream and was joined back with an event. Inside
  the per-token GPU graph on Windows (HIP), that join cost about 6 ms a token. It now runs on the main stream, in the
  same order, so the output is unchanged.
- **Prompt +78%.** Dense layers (the linear-attention projections, MLA and the dense FFN) run on the matrix cores
  (WMMA) with MayaInk-AMD's tile kernel instead of BLAS after a separate FP16 decode; the routed experts' down product
  runs on matrix-core expert tiles.
- **Vision on AMD.** The vision tower told the BLAS library FP16 while its weights stayed BF16 on RDNA 3 (a CUDA
  compute-capability check reads the gfx major, 11, on HIP), so the model received garbage image features. Fixed: the
  matrices are read as BF16. A red/blue test picture and a chart with numbers are now described correctly.
- **No environment variables needed.** The MLA decode kernel Ling needs is on by default for gfx1100, gfx1101 and
  gfx1151 (Maya enabled it on gfx1151 only), and the layers are split over the GPUs by their free memory (Maya split
  them evenly, which left experts on the SSD on this pair).

How the model is placed on two GPUs (which layers go where, the hand-off between them, and why moving layers to the
faster card did not help): [docs/SPLIT.md](docs/SPLIT.md).

## Requirements

- Windows 11, one or more RDNA 3 / 3.5 GPUs: `gfx1100` (RX 7900 series), `gfx1101` (RX 7800 / 7700 XT, built, not
  run with Ling), `gfx1151` (Radeon 8060S, Strix Halo). Ling-3.2-air needs 37-59 GB of GPU memory for its weights
  (Maya-S to Maya-L): a Strix Halo with 96-128 GB alone, or a Strix Halo plus a discrete card as here. Maya-S may fit a
  64 GB Strix Halo alone (up to 48 GB for its GPU); not tested.
- Visual Studio 2022 Build Tools with the C++ workload. Visual Studio 18 does not work: ROCm 7.14.1's compiler
  rejects its headers.
- Python 3.10+, and AMD's ROCm SDK 7.14.1 Python packages with a device package for each of your GPUs:

```powershell
python -m venv .venv
.venv\Scripts\pip install cmake ninja pillow gguf jinja2
.venv\Scripts\pip install --index-url https://repo.amd.com/rocm/whl-multi-arch "rocm[libraries,devel,device-gfx1100,device-gfx1151]==7.14.1"
```

- The model from [peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF):
  `Ling-3.2-air-Maya-L-IQ3_S-0000{1,2}-of-00002.gguf`, `Ling-3.2-air-Maya-M-IQ2_S.gguf` or
  `Ling-3.2-air-Maya-S-IQ2_XXS.gguf`, and `vision/Ling-3.2-air-mmproj-BF16.gguf` for images.
- For prompts: llama.cpp's `llama-tokenize.exe` (any recent release) to turn text into token ids.

## Build

```powershell
.\build.ps1 -Venv C:\path\to\.venv
```

`-Arch "gfx1100;gfx1151"` limits the GPU architectures (all three by default). The output is `build\maya-ling.exe`.

## Run

Make the prompt's token ids with the model's own chat template, run, and turn the ids back into text:

```powershell
.venv\Scripts\python tools\make_ids.py D:\models\Ling-3.2-air\Ling-3.2-air-Maya-M-IQ2_S.gguf C:\llama\llama-tokenize.exe q.txt "Explain WMMA in two sentences."
.\run-ling.ps1 -Venv C:\path\to\.venv -ModelDir D:\models\Ling-3.2-air -Model M -Ids q.txt -N 512 -Out out.txt
.venv\Scripts\python tools\detok.py D:\models\Ling-3.2-air\Ling-3.2-air-Maya-M-IQ2_S.gguf out.txt
```

With an image: `make_ids.py ... --image`, then `run-ling.ps1 ... -Image photo.png` (any format; converted to the
PPM the Windows build reads). `--think` in `make_ids.py` turns the model's thinking on.

## Settings

| Setting | Default | Effect |
|---|---|---|
| `LING_LAYER_SPLIT=a,b` | by free memory | Routing layers (40 in all) per GPU, in the engine's GPU order. |
| `LING_SHARED_INLINE=0` | 1 | The shared expert on a second stream, as Project Maya 1.1.83 did. |
| `LING_RDNA_GEMM=0` | 1 | The dense prompt products through BLAS instead of the matrix-core kernel. |
| `LING_RDNA_MOE=0` / `2` | 1 | 0: routed experts as Project Maya 1.1.83; 1: the down product on matrix-core tiles; 2: gate/up too. |
| `LING_FUSE_SUM=0` | 1 | The expert sum and the next norm as two launches. |
| `LING_PROF=1` / `2` | off | A per-part profile of the prompt (timing only: a sync per part). |
| `LING_DPROF=1` / `2` / `3` | off | Decode profile: per GPU, per part, per kernel (timing only). |
| `LING_DENSE_REQ=none` / `q5_k` / `iq4_nl` | q6_k | The linear-attention projections' format: Q8_0 as in the file, or smaller. |
| `LING_MLA_DEC_WMMA=0` / `1` | 2 | MLA decode: 0 the scalar kernel of 1.0.0, 1 an older matrix-core kernel, 2 the new one. |
| `LING_XFER_ZC=0` | 1 | The GPU hand-off by two DMA copies (1.0.0) instead of copy kernels. |
| `LING_MLA_FLASH=0` | 1 | MLA prompt attention by batched GEMMs instead of the fused matrix-core kernel. |
| `LING_KDA_WARP=0` | 1 | The prompt's linear-attention recurrence with the split kernel. |
| `LING_ROUTER_BF16=0` | 1 | The decode reads the F32 routers instead of a BF16 copy. |
| `LING_SPLIT_CAP=0` | 1 | The layer split by free-memory ratio (1.0.0) instead of by capacity. |
| `LING_SPLIT_RESERVE_GIB=x` | 4.4 | Memory kept free on the smaller GPU by the capacity split; raise it for long contexts. |
| `MAYA_GLMD_MLA_DEC=0` | auto | The older MLA decode kernels. |

## How the changes were checked

- Decode changes: the same generated token ids as the original path, in alternating A/B runs of the same binary.
- Prompt kernels: mainline llama.cpp cannot load this GGUF, so the check is relative. The original path's greedy
  tokens are the reference; both paths are teacher-forced over them and compared on top-1 agreement and the
  log-probability gap. Dense kernel: 121/128 against the original path's own 122/128 (its prompt-against-decode
  rounding); routed down tiles: 121/128 against 119/128; median log-probability gap 0.012.
- Vision: a two-colour test picture, then a chart whose title, legend and numbers the model read back.

## Limits

- Tested on one machine: Radeon 8060S + RX 7900 XT over USB4, Windows 11, ROCm SDK 7.14.1. The RX 7900 XT on USB4
  has a higher per-kernel cost than it would in a PCIe slot; the hand-off between the GPUs goes through host memory (no peer
  access).
- The model's context limit is 262,144 tokens; it was run up to about 40K here. Its KV cache is small (about 8 KB a
  token: only 7 of 42 layers keep one), so memory is not the limit; prompt time is.
- `--prompt` (text in) needs a tokenizer process the Windows build does not have: use `tools\make_ids.py`.
- `--serve` is the line protocol Project Maya's Python server drives; this package does not include that server.

## How it was made

The port, the kernels and the measurements were done with the help of an AI coding assistant (Claude Opus 5.5).
Every change was built, benchmarked in alternating runs and checked as above before it was kept.

## Credits and licences

MIT (see LICENSE), as Project Maya. NOTICE lists the sources: Project Maya 1.1.83 (the engine), MayaInk-AMD (the
matrix-core kernels), ggml / llama.cpp (vendored in third_party, MIT). The model is by inclusionAI; the GGUF files by
Project Maya's author. Neither is included.
