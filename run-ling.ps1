# run-ling.ps1 - Ling-3.2-air with maya-ling on AMD GPUs (Windows)
#   .\run-ling.ps1 -Venv C:\path\to\.venv -ModelDir D:\models\Ling-3.2-air -Model M -Ids prompt_ids.txt -N 512
#   .\run-ling.ps1 ... -Image photo.png          with an image (the vision projector is loaded)
# -Model: L (Maya-L IQ3_S, 59.2 GB, two files), M (Maya-M IQ2_S, 46.0 GB), S (Maya-S IQ2_XXS, 36.9 GB), or a GGUF path.
# -Venv: the Python venv with AMD's ROCm SDK packages (its runtime DLLs are put on PATH).
# -Ids: a file of comma-separated token ids (tools\make_ids.py writes one from a chat message; see README.md).
# The layers are split over the GPUs by their free memory; LING_LAYER_SPLIT=a,b sets the routing layers by hand.
param([Parameter(Mandatory)][string]$Venv, [Parameter(Mandatory)][string]$ModelDir, [string]$Model = "M",
      [Parameter(Mandatory)][string]$Ids, [int]$N = 512, [string]$Image = "", [int]$Ctx = 32768,
      [string]$Draft = "auto", [double]$Temp = 0.6, [string]$Gpus = "0,1", [string]$Out = "")
$files = @{ L = "Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf"; M = "Ling-3.2-air-Maya-M-IQ2_S.gguf";
            S = "Ling-3.2-air-Maya-S-IQ2_XXS.gguf" }
$gguf = if ($files.ContainsKey($Model)) { Join-Path $ModelDir $files[$Model] } else { $Model }
if (-not (Test-Path $gguf)) { throw "model file not found: $gguf" }
$exe = Join-Path $PSScriptRoot "build\maya-ling.exe"
if (-not (Test-Path $exe)) { throw "not built: $exe (run build.ps1)" }
$env:PATH = "$Venv\Lib\site-packages\_rocm_sdk_devel\bin;" + $env:PATH
Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$a = @("--gguf", $gguf, "--gpus", $Gpus, "--ctx", "$Ctx", "--pin-ram-gib", "0", "--drafting", $Draft, "--temp", "$Temp",
       "--prompt-ids", $Ids, "--n-predict", "$N")
if ($Image) {   # (the Windows build reads a binary PPM whose sides are multiples of 32)
    $ppm = [IO.Path]::ChangeExtension([IO.Path]::GetTempFileName(), ".ppm")
    & "$Venv\Scripts\python.exe" -c "import sys; from PIL import Image; im=Image.open(sys.argv[1]).convert('RGB'); w,h=im.size; s=min(1.0,1024/w); W=max(32,round(w*s/32)*32); H=max(32,round(h*s/32)*32); im.resize((W,H),Image.LANCZOS).save(sys.argv[2])" $Image $ppm
    $proj = Join-Path $ModelDir "vision\Ling-3.2-air-mmproj-BF16.gguf"
    if (-not (Test-Path $proj)) { $proj = Join-Path $ModelDir "Ling-3.2-air-mmproj-BF16.gguf" }
    $a += @("--mmproj", $proj, "--image", $ppm)
}
"maya-ling: $(Split-Path $gguf -Leaf), context $Ctx, drafting $Draft"
if ($Out) { & $exe @a > $Out } else { & $exe @a }
