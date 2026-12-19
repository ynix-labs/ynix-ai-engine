param(
    [string]$EngineExe = (Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe'),
    [double]$Tolerance = 0.001
)

$ErrorActionPreference = 'Stop'
$modelBytes = 42931968L
$modelUrl = 'https://huggingface.co/doji-tech/tiny-random-Qwen3_5ForCausalLM-GGUF/resolve/main/model-f32.gguf'
$tempRoot = Join-Path $env:TEMP 'ynix-qwen35-validation'
$modelPath = Join-Path $tempRoot 'model-f32.gguf'
$logitsPath = Join-Path $tempRoot 'logits.f32'
$fixturePath = Join-Path $PSScriptRoot '..\tests\fixtures\qwen35_tiny_last_logits.txt'
$prompt = "<|im_start|>user`nWhat is the capital of France?<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n"

if (-not (Test-Path -LiteralPath $EngineExe -PathType Leaf)) {
    throw "Executável Ynix não encontrado: $EngineExe"
}
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

$existingSize = if (Test-Path -LiteralPath $modelPath) { (Get-Item -LiteralPath $modelPath).Length } else { 0L }
if ($existingSize -ne $modelBytes) {
    & curl.exe -L --fail --retry 2 --continue-at - -o $modelPath $modelUrl
    if ($LASTEXITCODE -ne 0) { throw "Falha ao baixar o fixture GGUF (curl exit $LASTEXITCODE)" }
}
if ((Get-Item -LiteralPath $modelPath).Length -ne $modelBytes) {
    throw 'Tamanho inesperado no fixture GGUF Qwen3.5.'
}

$expectedText = (Get-Content -LiteralPath $fixturePath -Raw -Encoding utf8).Trim()
$expected = @($expectedText.Split(',') | ForEach-Object {
    [double]::Parse($_.Trim(), [Globalization.CultureInfo]::InvariantCulture)
})
if ($expected.Count -ne 64) { throw "Fixture de logits deveria conter 64 valores, contém $($expected.Count)." }

function Test-Forward([string]$name, [string[]]$extraArgs) {
    Remove-Item -LiteralPath $logitsPath -Force -ErrorAction SilentlyContinue
    & $EngineExe dump-logits-raw $modelPath $prompt '-' $logitsPath @extraArgs
    if ($LASTEXITCODE -ne 0) { throw "Ynix falhou na validação $name (exit $LASTEXITCODE)." }

    $stream = [IO.File]::OpenRead($logitsPath)
    try {
        if ($stream.Length -ne 248320 * 4) { throw "Tamanho inesperado dos logits: $($stream.Length) bytes." }
        $reader = [IO.BinaryReader]::new($stream)
        try {
            $maxError = 0.0
            for ($i = 0; $i -lt $expected.Count; $i++) {
                $actual = [double]$reader.ReadSingle()
                $errorValue = [Math]::Abs($actual - $expected[$i])
                if ($errorValue -gt $maxError) { $maxError = $errorValue }
            }
        } finally { $reader.Dispose() }
    } finally { $stream.Dispose() }

    if ($maxError -gt $Tolerance) {
        throw ("{0}: erro máximo {1:G6} excede tolerância {2:G6}." -f $name, $maxError, $Tolerance)
    }
    Write-Output ("{0}: 64 logits passaram; erro máximo {1:G6} (tolerância {2:G6})." -f $name, $maxError, $Tolerance)
}

Test-Forward 'fallback CPU (limite Vulkan de 1 MiB)' @('--gpu-memory-limit-mib', '1')
Test-Forward 'backend automático' @()
