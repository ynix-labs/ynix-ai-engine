[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $Qwen3Model,
    [string] $Qwen25Model,
    [string] $EngineExe,
    [int] $Context = 64,
    [string] $Prompt = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n",
    [string] $SuffixTokenIds = '506',
    [switch] $Incremental,
    [switch] $LayerTrace
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($EngineExe)) {
    $EngineExe = Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe'
}
foreach ($path in @($Qwen3Model, $EngineExe)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "File not found: $path" }
}
if (-not [string]::IsNullOrWhiteSpace($Qwen25Model) -and
    -not (Test-Path -LiteralPath $Qwen25Model -PathType Leaf)) { throw "File not found: $Qwen25Model" }
if ($Context -lt 1) { throw 'Context must be positive.' }
if ($LayerTrace -and -not $Incremental) { throw 'LayerTrace requires Incremental.' }

$models = @($Qwen3Model)
if (-not [string]::IsNullOrWhiteSpace($Qwen25Model)) { $models += $Qwen25Model }
foreach ($model in $models) {
    $runId = [guid]::NewGuid().ToString('N')
    $gpuFile = Join-Path $env:TEMP "ynix-gpu-$runId.f32"
    $cpuFile = Join-Path $env:TEMP "ynix-cpu-$runId.f32"
    $gpuTraceFile = Join-Path $env:TEMP "ynix-gpu-$runId.layers"
    $cpuTraceFile = Join-Path $env:TEMP "ynix-cpu-$runId.layers"
    try {
        $gpuArgs = @('dump-logits-raw', $model, $Prompt, $SuffixTokenIds, $gpuFile, '--context', "$Context")
        if ($Incremental) { $gpuArgs += '--incremental' }
        if ($LayerTrace) { $gpuArgs += @('--layer-trace', $gpuTraceFile) }
        & $EngineExe @gpuArgs
        if ($LASTEXITCODE -ne 0) { throw "GPU logits failed for $model" }
        $previousIcd = $env:VK_ICD_FILENAMES
        try {
            # A small cache limit can still run smaller tensors on Vulkan.
            # Disable the loader only for the CPU reference process.
            $env:VK_ICD_FILENAMES = Join-Path $env:TEMP "ynix-vulkan-disabled-$runId.json"
            $diagnostics = @(& $EngineExe diagnostics)
            if ($LASTEXITCODE -ne 0 -or ($diagnostics -match '(?m)^Vulkan compute:')) {
                throw 'Could not verify that the CPU-only process has Vulkan disabled.'
            }
            $cpuArgs = @('dump-logits-raw', $model, $Prompt, $SuffixTokenIds, $cpuFile, '--context', "$Context")
            if ($Incremental) { $cpuArgs += '--incremental' }
            if ($LayerTrace) { $cpuArgs += @('--layer-trace', $cpuTraceFile) }
            & $EngineExe @cpuArgs
            if ($LASTEXITCODE -ne 0) { throw "CPU logits failed for $model" }
        }
        finally {
            if ($null -eq $previousIcd) { Remove-Item Env:VK_ICD_FILENAMES -ErrorAction SilentlyContinue }
            else { $env:VK_ICD_FILENAMES = $previousIcd }
        }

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

        $layerResults = @()
        if ($LayerTrace) {
            $gpuTrace = [IO.File]::ReadAllBytes($gpuTraceFile)
            $cpuTrace = [IO.File]::ReadAllBytes($cpuTraceFile)
            if ($gpuTrace.Length -lt 12 -or $cpuTrace.Length -lt 12) { throw 'Layer trace header is truncated.' }
            $gpuHeader = 0..2 | ForEach-Object { [BitConverter]::ToUInt32($gpuTrace, 4 * $_) }
            $cpuHeader = 0..2 | ForEach-Object { [BitConverter]::ToUInt32($cpuTrace, 4 * $_) }
            if (($gpuHeader -join ',') -ne ($cpuHeader -join ',')) { throw 'GPU and CPU layer trace headers differ.' }
            if ($gpuHeader[0] -ne 1) { throw "Unsupported layer trace version $($gpuHeader[0])." }
            $layerCount = [int]$gpuHeader[1]
            $hiddenWidth = [int]$gpuHeader[2]
            $expectedBytes = 12 + 4 * $layerCount * $hiddenWidth
            if ($gpuTrace.Length -ne $expectedBytes -or $cpuTrace.Length -ne $expectedBytes) {
                throw 'GPU and CPU layer trace payload sizes do not match the header.'
            }
            for ($layer = 0; $layer -lt $layerCount; ++$layer) {
                $maxLayerError = 0.0
                $sumLayerSquared = 0.0
                $baseOffset = 12 + 4 * $layer * $hiddenWidth
                for ($i = 0; $i -lt $hiddenWidth; ++$i) {
                    $gpuValue = [BitConverter]::ToSingle($gpuTrace, $baseOffset + 4 * $i)
                    $cpuValue = [BitConverter]::ToSingle($cpuTrace, $baseOffset + 4 * $i)
                    $errorValue = [Math]::Abs([double]$gpuValue - $cpuValue)
                    if ($errorValue -gt $maxLayerError) { $maxLayerError = $errorValue }
                    $sumLayerSquared += $errorValue * $errorValue
                }
                $layerResults += [pscustomobject]@{
                    Layer = $layer
                    MaxAbsoluteError = [Math]::Round($maxLayerError, 7)
                    Rmse = [Math]::Round([Math]::Sqrt($sumLayerSquared / $hiddenWidth), 7)
                }
            }
        }

        [pscustomobject]@{
            Model = [System.IO.Path]::GetFileName($model)
            Comparison = 'Vulkan automatic budget vs. CPU-only (ICD disabled)'
            Context = $Context
            VocabularyEntries = $count
            GpuTopId = $gpuTopId
            CpuTopId = $cpuTopId
            MaxAbsoluteLogitError = [Math]::Round($maxError, 7)
            RmseLogit = [Math]::Round([Math]::Sqrt($sumSquaredError / $count), 7)
            LayerResults = $layerResults
        }
    }
    finally {
        Remove-Item -LiteralPath $gpuFile, $cpuFile, $gpuTraceFile, $cpuTraceFile -Force -ErrorAction SilentlyContinue
    }
}
