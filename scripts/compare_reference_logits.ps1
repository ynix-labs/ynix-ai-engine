[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $ReferencePerplexity,
    [Parameter(Mandatory = $true)] [string] $Qwen3Model,
    [Parameter(Mandatory = $true)] [string] $Qwen25Model,
    [string] $EngineExe = (Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe'),
    [int] $Context = 64
)

$ErrorActionPreference = 'Continue'
foreach ($path in @($ReferencePerplexity, $Qwen3Model, $Qwen25Model, $EngineExe)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Arquivo nao encontrado: $path" }
}
if ($Context -lt 8 -or $Context -gt 512 -or ($Context % 2) -ne 0) { throw 'Context deve ser par entre 8 e 512.' }

$workId = [guid]::NewGuid().ToString('N')
$referenceFile = Join-Path $env:TEMP "ynix-reference-$workId.bin"
$engineFile = Join-Path $env:TEMP "ynix-engine-$workId.bin"
$referenceLog = Join-Path $env:TEMP "ynix-reference-$workId.log"

$repeatCount = $Context + 6
$prompt = (1..$repeatCount | ForEach-Object { 'Oi' }) -join ' '
$cases = @(
    @{ Model = $Qwen3Model; Context = $Context; Prefix = $prompt },
    @{ Model = $Qwen25Model; Context = $Context; Prefix = $prompt }
)

try {
    foreach ($case in $cases) {
        $model = $case.Model
        $activeContext = [int]$case.Context
        if ($activeContext -lt 8 -or ($activeContext % 2) -ne 0) { throw 'Context deve ser par e >= 8.' }
        $rowsPerChunk = [int]($activeContext / 2) - 1
        $fullPrompt = $case.Prefix
        & $ReferencePerplexity -m $model -p $fullPrompt -ngl 0 -c $activeContext -b $activeContext --save-all-logits $referenceFile *> $referenceLog
        if ($LASTEXITCODE -ne 0) { throw "llama-perplexity falhou para $model; veja $referenceLog" }

        $referenceBytes = [System.IO.File]::ReadAllBytes($referenceFile)
        if ([System.Text.Encoding]::ASCII.GetString($referenceBytes, 0, 8) -ne '_logits_') {
            throw 'Cabecalho de logits de referencia invalido.'
        }
        $fileContext = [BitConverter]::ToInt32($referenceBytes, 8)
        $vocabulary = [BitConverter]::ToInt32($referenceBytes, 12)
        $chunks = [BitConverter]::ToInt32($referenceBytes, 16)
        if ($fileContext -ne $activeContext -or $vocabulary -le 0 -or $chunks -lt 1) {
            throw 'Dimensoes inesperadas no dump de referencia.'
        }

        $tokenCount = $chunks * $activeContext
        $tokenOffset = 20
        $tokenIds = [int[]]::new($tokenCount)
        for ($i = 0; $i -lt $tokenCount; ++$i) {
            $tokenIds[$i] = [BitConverter]::ToInt32($referenceBytes, $tokenOffset + 4 * $i)
        }

        # llama-perplexity saves normalized log probabilities in uint16 form.
        # Row zero scores the token after the first half-context prefix.
        $headerBytes = $tokenOffset + 4 * $tokenCount
        $rowBytes = 2 * ($vocabulary + 4)
        $expectedBytes = $headerBytes + $chunks * $rowsPerChunk * $rowBytes
        if ($referenceBytes.Length -ne $expectedBytes) {
            throw "Tamanho inesperado do dump: $($referenceBytes.Length); esperado $expectedBytes."
        }
        $referenceRow = $headerBytes
        $scale = [BitConverter]::ToSingle($referenceBytes, $referenceRow)
        $minimumLogProbability = [BitConverter]::ToSingle($referenceBytes, $referenceRow + 4)
        $codesOffset = $referenceRow + 8

        $prefixTokenCount = [int]($activeContext / 2) + 1
        $prefixIds = ($tokenIds[0..($prefixTokenCount - 1)] -join ',')
        & $EngineExe dump-logits-raw $model '-' $prefixIds $engineFile --context $activeContext --gpu-memory-limit-mib 1
        if ($LASTEXITCODE -ne 0) { throw "Ynix nao conseguiu gravar logits para $model" }
        $engineBytes = [System.IO.File]::ReadAllBytes($engineFile)
        if ($engineBytes.Length -ne $vocabulary * 4) { throw 'Vocabulario do dump Ynix nao corresponde ao de referencia.' }

        $engineLogits = [float[]]::new($vocabulary)
        $engineMax = [double]::NegativeInfinity
        $engineTopId = 0
        for ($i = 0; $i -lt $vocabulary; ++$i) {
            $engineLogits[$i] = [BitConverter]::ToSingle($engineBytes, 4 * $i)
            if ($engineLogits[$i] -gt $engineMax) { $engineMax = $engineLogits[$i]; $engineTopId = $i }
        }
        $sumExp = 0.0
        foreach ($logit in $engineLogits) { $sumExp += [Math]::Exp([double]$logit - $engineMax) }
        $engineLogNormalizer = $engineMax + [Math]::Log($sumExp)

        $referenceTopId = 0
        $referenceTopLogProbability = [double]::NegativeInfinity
        $maxAbsoluteError = 0.0
        $sumSquaredError = 0.0
        $compared = 0
        $topLogProbabilityError = 0.0
        for ($i = 0; $i -lt $vocabulary; ++$i) {
            $code = [BitConverter]::ToUInt16($referenceBytes, $codesOffset + 2 * $i)
            $referenceLogProbability = $minimumLogProbability + $scale * $code
            if ($referenceLogProbability -gt $referenceTopLogProbability) {
                $referenceTopLogProbability = $referenceLogProbability
                $referenceTopId = $i
            }
            if ($referenceLogProbability -gt -16.0) {
                $engineLogProbability = [double]$engineLogits[$i] - $engineLogNormalizer
                $errorValue = [Math]::Abs($engineLogProbability - $referenceLogProbability)
                if ($errorValue -gt $maxAbsoluteError) { $maxAbsoluteError = $errorValue }
                $sumSquaredError += $errorValue * $errorValue
                ++$compared
            }
        }
        $engineReferenceTopLogProbability = [double]$engineLogits[$referenceTopId] - $engineLogNormalizer
        $topLogProbabilityError = [Math]::Abs($engineReferenceTopLogProbability - $referenceTopLogProbability)
        $rmse = [Math]::Sqrt($sumSquaredError / [Math]::Max(1, $compared))
        $targetToken = $tokenIds[$prefixTokenCount]
        [pscustomobject]@{
            Model = [System.IO.Path]::GetFileName($model)
            Context = $activeContext
            ScoredPrefixTokens = $prefixTokenCount
            TargetTokenId = $targetToken
            YnixTopId = $engineTopId
            ReferenceTopId = $referenceTopId
            TopLogProbabilityAbsError = [Math]::Round($topLogProbabilityError, 6)
            MaxAbsLogProbabilityErrorAboveMinus16 = [Math]::Round($maxAbsoluteError, 6)
            RmseLogProbabilityAboveMinus16 = [Math]::Round($rmse, 6)
            ComparedVocabularyEntries = $compared
            ReferenceEncodingStep = [Math]::Round($scale, 8)
        }
    }
}
finally {
    Remove-Item -LiteralPath $referenceFile, $engineFile, $referenceLog -Force -ErrorAction SilentlyContinue
}
