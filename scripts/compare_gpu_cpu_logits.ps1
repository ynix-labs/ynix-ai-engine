[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $Qwen3Model,
    [Parameter(Mandatory = $true)] [string] $Qwen25Model,
    [string] $EngineExe,
    [int] $Context = 64,
    [string] $Prompt = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n",
    [string] $SuffixTokenIds = '506'
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($EngineExe)) {
    $EngineExe = Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe'
}
foreach ($path in @($Qwen3Model, $Qwen25Model, $EngineExe)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "File not found: $path" }
}
if ($Context -lt 1) { throw 'Context must be positive.' }

$models = @($Qwen3Model, $Qwen25Model)
foreach ($model in $models) {
    $runId = [guid]::NewGuid().ToString('N')
    $gpuFile = Join-Path $env:TEMP "ynix-gpu-$runId.f32"
    $cpuFile = Join-Path $env:TEMP "ynix-cpu-$runId.f32"
    try {
        & $EngineExe dump-logits-raw $model $Prompt $SuffixTokenIds $gpuFile --context $Context
        if ($LASTEXITCODE -ne 0) { throw "GPU logits failed for $model" }
        & $EngineExe dump-logits-raw $model $Prompt $SuffixTokenIds $cpuFile --context $Context --gpu-memory-limit-mib 1
        if ($LASTEXITCODE -ne 0) { throw "CPU logits failed for $model" }

        $gpuBytes = [System.IO.File]::ReadAllBytes($gpuFile)
        $cpuBytes = [System.IO.File]::ReadAllBytes($cpuFile)
        if ($gpuBytes.Length -ne $cpuBytes.Length -or ($gpuBytes.Length % 4) -ne 0) {
            throw 'GPU and CPU logit dump sizes do not match.'
        }

        $count = [int]($gpuBytes.Length / 4)
        $maxError = 0.0
        $sumSquaredError = 0.0
        $gpuMaximum = [double]::NegativeInfinity
        $cpuMaximum = [double]::NegativeInfinity
        $gpuTopId = 0
        $cpuTopId = 0
        for ($i = 0; $i -lt $count; ++$i) {
            $gpuValue = [BitConverter]::ToSingle($gpuBytes, 4 * $i)
            $cpuValue = [BitConverter]::ToSingle($cpuBytes, 4 * $i)
            $errorValue = [Math]::Abs([double]$gpuValue - $cpuValue)
            if ($errorValue -gt $maxError) { $maxError = $errorValue }
            $sumSquaredError += $errorValue * $errorValue
            if ($gpuValue -gt $gpuMaximum) { $gpuMaximum = $gpuValue; $gpuTopId = $i }
            if ($cpuValue -gt $cpuMaximum) { $cpuMaximum = $cpuValue; $cpuTopId = $i }
        }

        [pscustomobject]@{
            Model = [System.IO.Path]::GetFileName($model)
            Context = $Context
            VocabularyEntries = $count
            GpuTopId = $gpuTopId
            CpuTopId = $cpuTopId
            MaxAbsoluteLogitError = [Math]::Round($maxError, 7)
            RmseLogit = [Math]::Round([Math]::Sqrt($sumSquaredError / $count), 7)
        }
    }
    finally {
        Remove-Item -LiteralPath $gpuFile, $cpuFile -Force -ErrorAction SilentlyContinue
    }
}
