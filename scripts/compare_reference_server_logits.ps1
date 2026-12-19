param(
    [Parameter(Mandatory = $true)] [string] $ReferenceServerUrl,
    [Parameter(Mandatory = $true)] [string] $Model,
    [string] $EngineExe = (Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe'),
    [string] $Prompt = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n",
    [uint32[]] $SuffixTokenIds = @(),
    [int] $Context = 256,
    [uint32] $GpuMemoryLimitMiB = 1,
    [switch] $CpuOnly
)

$ErrorActionPreference = 'Continue'
foreach ($path in @($Model, $EngineExe)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Arquivo não encontrado: $path" }
}
if ($Context -lt 8) { throw 'Context deve ser pelo menos 8.' }

$baseUrl = $ReferenceServerUrl.TrimEnd('/')
$tokenizeBody = @{ content = $Prompt; add_special = $false } | ConvertTo-Json -Compress
$referenceTokens = Invoke-RestMethod -Method Post -Uri "$baseUrl/tokenize" -ContentType 'application/json' -Body $tokenizeBody -TimeoutSec 120
$referenceIds = @($referenceTokens.tokens | ForEach-Object { [uint32] $_ })
if ($referenceIds.Count -eq 0) { throw 'O tokenizer de referência não retornou IDs.' }

$tokenizerOutput = @(& $EngineExe tokenize $Model $Prompt)
if ($LASTEXITCODE -ne 0) { throw 'Ynix tokenize falhou.' }
$idLine = $tokenizerOutput | Where-Object { $_ -match '^IDs:' } | Select-Object -Last 1
if (-not $idLine) { throw 'Ynix não retornou IDs do prompt.' }
$ynixIds = @(($idLine -replace '^IDs:\s*', '').Trim() -split '\s+' | ForEach-Object { [uint32] $_ })
if (($referenceIds -join ',') -ne ($ynixIds -join ',')) {
    throw "IDs de prompt diferentes.`nReferência: $($referenceIds -join ' ')`nYnix: $($ynixIds -join ' ')"
}
$inputIds = @($referenceIds) + @($SuffixTokenIds)
if ($inputIds.Count -ge $Context) { throw "Prefixo possui $($inputIds.Count) tokens e excede contexto $Context." }

$workFile = Join-Path $env:TEMP ("ynix-reference-logits-{0}.f32" -f [guid]::NewGuid().ToString('N'))
try {
    $suffixIds = $inputIds -join ','
    $dumpArguments = @('dump-logits-raw', $Model, '-', $suffixIds, $workFile, '--context', "$Context")
    if (-not $CpuOnly -and $GpuMemoryLimitMiB -gt 0) {
        $dumpArguments += @('--gpu-memory-limit-mib', "$GpuMemoryLimitMiB")
    }
    $previousIcd = $env:VK_ICD_FILENAMES
    try {
        if ($CpuOnly) {
            # Disable Vulkan only for the Ynix child process. A tiny weight-cache
            # budget is not CPU-only because smaller tensors can still hit GPU.
            $env:VK_ICD_FILENAMES = Join-Path $env:TEMP ("ynix-vulkan-disabled-{0}.json" -f [guid]::NewGuid().ToString('N'))
        }
        & $EngineExe @dumpArguments
    }
    finally {
        if ($null -eq $previousIcd) { Remove-Item Env:VK_ICD_FILENAMES -ErrorAction SilentlyContinue }
        else { $env:VK_ICD_FILENAMES = $previousIcd }
    }
    if ($LASTEXITCODE -ne 0) { throw 'Ynix não conseguiu exportar os logits.' }
    $logitBytes = [IO.File]::ReadAllBytes($workFile)
    if (($logitBytes.Length % 4) -ne 0) { throw 'Arquivo Ynix não contém um vetor F32 válido.' }
    $vocabulary = [int]($logitBytes.Length / 4)

    # With a continuation that begins a multibyte token, llama-server may omit
    # the probability record if prediction stops before it flushes the bytes.
    $referencePredict = if ($SuffixTokenIds.Count -gt 0) { 2 } else { 1 }
    $request = @{
        prompt = $inputIds
        n_predict = $referencePredict
        temperature = 0
        top_k = 0
        top_p = 1
        min_p = 0
        typical_p = 1
        repeat_penalty = 1
        presence_penalty = 0
        frequency_penalty = 0
        n_probs = $vocabulary
        return_tokens = $true
        cache_prompt = $false
        stop = @('YnixComparisonStopSequence')
    } | ConvertTo-Json -Compress
    $response = Invoke-RestMethod -Method Post -Uri "$baseUrl/completion" -ContentType 'application/json' -Body $request -TimeoutSec 180
    $referenceGeneratedIds = @($response.tokens | ForEach-Object { [uint32] $_ })
    $referenceProbabilityId = $response.completion_probabilities[0].id
    if ($referenceGeneratedIds.Count -eq 0 -or $null -eq $referenceProbabilityId) {
        throw 'A referência não retornou token gerado e probabilidade alinhados.'
    }
    $referenceTokenOutput = @(& $EngineExe decode $Model ([string]$referenceGeneratedIds[0]))
    if ($LASTEXITCODE -ne 0) { throw 'Não foi possível decodificar o primeiro token gerado pela referência.' }
    $referenceBytesLine = $referenceTokenOutput | Where-Object { $_ -like 'Bytes UTF-8:*' } | Select-Object -Last 1
    if (-not $referenceBytesLine) { throw 'A engine não retornou os bytes do primeiro token de referência.' }
    $engineTokenBytes = @(($referenceBytesLine -replace '^Bytes UTF-8:\s*', '').Trim() -split '\s+' |
        Where-Object { $_ } | ForEach-Object { [Convert]::ToInt32($_, 16) })
    $serverTokenBytes = @($response.completion_probabilities[0].bytes | ForEach-Object { [int] $_ })
    $tokenBytesMatch = ($engineTokenBytes -join ',') -eq ($serverTokenBytes -join ',')
    if ($referenceGeneratedIds[0] -ne [uint32]$referenceProbabilityId -or -not $tokenBytesMatch) {
        throw "O llama-server agregou bytes UTF-8 incompletos: token gerado $($referenceGeneratedIds[0]), mas a linha de probabilidades corresponde ao token $referenceProbabilityId. Não é possível comparar logits nessa posição por este endpoint."
    }
    $probabilities = @($response.completion_probabilities[0].top_logprobs)
    if ($probabilities.Count -ne $vocabulary) {
        throw "Distribuição incompleta: referência retornou $($probabilities.Count) de $vocabulary tokens."
    }

    $referenceLogprobs = [double[]]::new($vocabulary)
    $seen = [bool[]]::new($vocabulary)
    foreach ($entry in $probabilities) {
        $id = [int]$entry.id
        if ($id -lt 0 -or $id -ge $vocabulary -or $seen[$id]) { throw "ID repetido ou fora do vocabulário na resposta: $id." }
        $referenceLogprobs[$id] = [double]$entry.logprob
        $seen[$id] = $true
    }

    $maxError = 0.0
    $sumSquaredError = 0.0
    $sumTopSquaredError = 0.0
    $maxTopError = 0.0
    $topEntries = [Math]::Min(100, $probabilities.Count)
    $ynixTop = 0
    $referenceTop = 0
    $ynixMaximum = [double]::NegativeInfinity
    $referenceMaximum = [double]::NegativeInfinity
    $ynixLogits = [double[]]::new($vocabulary)
    for ($i = 0; $i -lt $vocabulary; ++$i) {
        $ynixLogits[$i] = [BitConverter]::ToSingle($logitBytes, 4 * $i)
        if ($ynixLogits[$i] -gt $ynixMaximum) { $ynixMaximum = $ynixLogits[$i]; $ynixTop = $i }
    }
    $sumExp = 0.0
    for ($i = 0; $i -lt $vocabulary; ++$i) { $sumExp += [Math]::Exp($ynixLogits[$i] - $ynixMaximum) }
    $ynixLogNormalizer = $ynixMaximum + [Math]::Log($sumExp)

    for ($i = 0; $i -lt $vocabulary; ++$i) {
        if (-not $seen[$i]) { throw "A referência não retornou o token $i." }
        if ($referenceLogprobs[$i] -gt $referenceMaximum) { $referenceMaximum = $referenceLogprobs[$i]; $referenceTop = $i }
        $errorValue = [Math]::Abs(($ynixLogits[$i] - $ynixLogNormalizer) - $referenceLogprobs[$i])
        if ($errorValue -gt $maxError) { $maxError = $errorValue }
        $sumSquaredError += $errorValue * $errorValue
    }

    for ($i = 0; $i -lt $topEntries; ++$i) {
        $id = [int]$probabilities[$i].id
        $topError = [Math]::Abs(($ynixLogits[$id] - $ynixLogNormalizer) - $referenceLogprobs[$id])
        if ($topError -gt $maxTopError) { $maxTopError = $topError }
        $sumTopSquaredError += $topError * $topError
    }

    [pscustomobject]@{
        Model = [IO.Path]::GetFileName($Model)
        PromptTokenCount = $referenceIds.Count
        SuffixTokenCount = $SuffixTokenIds.Count
        VocabularyEntries = $vocabulary
        ComparedEntries = $probabilities.Count
        Backend = if ($CpuOnly) { 'CPU (Vulkan ICD disabled)' } elseif ($GpuMemoryLimitMiB -gt 0) { "Vulkan cache limited to $GpuMemoryLimitMiB MiB with CPU fallback" } else { 'Vulkan automatic budget' }
        GpuWeightCacheLimitMiB = if ($CpuOnly) { 'not applicable' } elseif ($GpuMemoryLimitMiB -gt 0) { $GpuMemoryLimitMiB } else { 'automatic' }
        YnixTopId = $ynixTop
        ReferenceTopId = $referenceTop
        TopIdsMatch = ($ynixTop -eq $referenceTop)
        YnixTopLogProbability = [Math]::Round($ynixLogits[$ynixTop] - $ynixLogNormalizer, 7)
        ReferenceTopLogProbability = [Math]::Round($referenceMaximum, 7)
        BestLogProbabilityAbsDiff = [Math]::Round([Math]::Abs(($ynixLogits[$ynixTop] - $ynixLogNormalizer) - $referenceMaximum), 7)
        ReferenceTopIdLogProbabilityAbsError = [Math]::Round([Math]::Abs(($ynixLogits[$referenceTop] - $ynixLogNormalizer) - $referenceMaximum), 7)
        MaxAbsTop100LogProbabilityError = [Math]::Round($maxTopError, 7)
        RmseTop100LogProbability = [Math]::Round([Math]::Sqrt($sumTopSquaredError / [Math]::Max(1, $topEntries)), 7)
        MaxAbsLogProbabilityError = [Math]::Round($maxError, 7)
        RmseLogProbability = [Math]::Round([Math]::Sqrt($sumSquaredError / $vocabulary), 7)
    } | Format-List
}
finally {
    Remove-Item -LiteralPath $workFile -Force -ErrorAction SilentlyContinue
}
