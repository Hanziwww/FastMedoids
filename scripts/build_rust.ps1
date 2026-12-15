# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

param(
    [string]$PythonExe = "D:\pymol\python.exe"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$RustRoot = Join-Path $RepoRoot "rust"

function Import-VcVars64 {
    if ((Get-Command "cl.exe" -ErrorAction SilentlyContinue) -and $env:VSCMD_VER) {
        Write-Host "[build_rust] MSVC environment already loaded (VSCMD_VER=$($env:VSCMD_VER))."
        return
    }

    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found at '$vswhere' and cl.exe is not on PATH."
    }

    $installPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
    if ([string]::IsNullOrWhiteSpace($installPath)) {
        throw "Visual Studio C++ x64 build tools installation not found via vswhere.exe."
    }

    $vcvars = Join-Path $installPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at '$vcvars'."
    }

    Write-Host "[build_rust] Loading MSVC environment from '$vcvars'..."
    $envLines = cmd.exe /c "`"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "vcvars64.bat failed with exit code $LASTEXITCODE."
    }

    foreach ($line in $envLines) {
        $eqIdx = $line.IndexOf("=")
        if ($eqIdx -gt 0) {
            $name = $line.Substring(0, $eqIdx)
            $value = $line.Substring($eqIdx + 1)
            [Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }
}

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found at '$PythonExe'."
}

$PythonDir = Split-Path -Parent $PythonExe
$env:PYO3_PYTHON = $PythonExe
if (-not (($env:PATH -split ";") -contains $PythonDir)) {
    $env:PATH = "$PythonDir;$($env:PATH)"
}
if ([string]::IsNullOrWhiteSpace($env:VIRTUAL_ENV) -and [string]::IsNullOrWhiteSpace($env:CONDA_PREFIX)) {
    if (Test-Path (Join-Path $PythonDir "conda-meta")) {
        $env:CONDA_PREFIX = $PythonDir
    }
    elseif (Test-Path (Join-Path $PythonDir "pyvenv.cfg")) {
        $env:VIRTUAL_ENV = $PythonDir
    }
}

Import-VcVars64

$HasNvcc = $false
if (Get-Command "nvcc.exe" -ErrorAction SilentlyContinue) {
    $HasNvcc = $true
} elseif ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
    $HasNvcc = $true
}

Push-Location $RustRoot
try {
    Write-Host "[build_rust] Running cargo test (CPU workspace) in '$RustRoot'..."
    cargo test --workspace
    if ($LASTEXITCODE -ne 0) {
        throw "cargo test --workspace failed with exit code $LASTEXITCODE."
    }

    if ($HasNvcc) {
        Write-Host "[build_rust] Running cargo test --workspace --features cuda in '$RustRoot'..."
        cargo test --workspace --features cuda
        if ($LASTEXITCODE -ne 0) {
            throw "cargo test --workspace --features cuda failed with exit code $LASTEXITCODE."
        }

        Write-Host "[build_rust] Running cargo build --release --workspace --features cuda in '$RustRoot'..."
        cargo build --release --workspace --features cuda
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release --workspace --features cuda failed with exit code $LASTEXITCODE."
        }
    } else {
        Write-Host "[build_rust] nvcc not found; building CPU-only release..."
        cargo build --release --workspace
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release --workspace failed with exit code $LASTEXITCODE."
        }
    }
}
finally {
    Pop-Location
}

Push-Location $RepoRoot
try {
    if ($HasNvcc) {
        Write-Host "[build_rust] Running maturin develop --release --features cuda in '$RepoRoot'..."
        & $PythonExe -m maturin develop --release --features cuda
    } else {
        Write-Host "[build_rust] Running maturin develop --release --no-default-features --features extension-module in '$RepoRoot'..."
        & $PythonExe -m maturin develop --release --no-default-features --features extension-module
    }
    if ($LASTEXITCODE -ne 0) {
        throw "maturin develop --release failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

Write-Host "[build_rust] Completed successfully."
