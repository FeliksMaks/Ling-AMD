# Ling-AMD: Ling-3.2-air on AMD GPUs under Windows

Project Maya's Ling-3.2-air engine (`maya-ling`, from Project Maya 1.1.83) built for AMD GPUs on Windows, with
matrix-core kernels from [MayaInk-AMD](https://github.com/FeliksMaks/MayaInk-AMD), a faster single-token path, and
working vision. Tested on a Radeon 8060S (Strix Halo, 64 GB of system memory) together with an RX 7900 XT 20 GB
connected over USB4, the model split across both.

## Results

Ling-3.2-air Maya-L (IQ3_S, 59.2 GB) on the Radeon 8060S + RX 7900 XT (USB4). Greedy, one request, tok/s.

| | Project Maya 1.1.83, built for Windows | This package |
|---|---|---|
| Decode, MTP drafting on (default) | 51.7 | **64.2** |
| Decode, drafting off | 34.5 | **44.7** |
| Prompt, 4,096 tokens | 460 | **821** |
| Vision (image input) | runs, but the model does not see the image | **works** |

Every speed change keeps the model's answers: the decode changes give the same tokens; the prompt kernels were
checked with a relative gate (below), at the same agreement as the original path.

What changed (details in CHANGES.md):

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
  has a higher per-kernel cost than it would in a PCIe slot; the split between the GPUs is host-staged (no peer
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
