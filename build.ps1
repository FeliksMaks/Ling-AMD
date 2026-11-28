# build.ps1 - builds maya-ling (Ling-3.2-air) for AMD GPUs on Windows with AMD's ROCm SDK Python packages.
#   .\build.ps1 -Venv C:\path\to\.venv [-Arch "gfx1100;gfx1101;gfx1151"] [-Out build]
# The venv needs: pip install cmake ninja, and the ROCm SDK 7.14.1 packages with a device package per GPU arch
# (see README.md). Visual Studio 2022 Build Tools with the C++ workload must be installed.
param([Parameter(Mandatory)][string]$Venv, [string]$Arch = "gfx1100;gfx1101;gfx1151", [string]$Out = "build")
$ErrorActionPreference = "Stop"
$R = "$Venv\Lib\site-packages\_rocm_sdk_devel"
if (-not (Test-Path "$R\lib\llvm\bin\clang++.exe")) { throw "no ROCm SDK in $Venv (rocm_sdk_devel not installed)" }
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio 2022 Build Tools with the C++ workload not found (Visual Studio 18 does not work: ROCm 7.14.1's compiler rejects its headers)" }
$here = $PSScriptRoot
$B = if ([IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $here $Out }
$r = $R -replace '\\', '/'
$cmd = @"
call "$vs\VC\Auxiliary\Build\vcvars64.bat" >nul && "$Venv\Scripts\cmake.exe" -G Ninja "-DCMAKE_MAKE_PROGRAM=$Venv\Scripts\ninja.exe" "-DCMAKE_C_COMPILER=$r/lib/llvm/bin/clang.exe" "-DCMAKE_CXX_COMPILER=$r/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER=$r/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$r" "-DCMAKE_PREFIX_PATH=$r" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_HIP_ARCHITECTURES=$Arch" -S "$here" -B "$B" && "$Venv\Scripts\cmake.exe" --build "$B" --target maya-ling
"@
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }
"built $B\maya-ling.exe"
