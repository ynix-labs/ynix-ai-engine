param(
    [Parameter(Mandatory = $true)] [string] $ReferenceServerUrl,
    [Parameter(Mandatory = $true)] [string] $Model,
    [Parameter(Mandatory = $true)] [string] $ReferencePrompt,
    [string] $UserPrompt = 'Oi',
    [int] $MaxTokens = 16,
    [uint32] $GpuMemoryLimitMiB = 0,
    [switch] $CpuOnly,
    [string] $EngineExe = (Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe')
)

$ErrorActionPreference = 'Stop'
foreach ($path in @($Model, $EngineExe)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Arquivo não encontrado: $path" }
}
if ($MaxTokens -lt 1 -or $MaxTokens -gt 128) { throw 'MaxTokens deve estar entre 1 e 128.' }

$baseUrl = $ReferenceServerUrl.TrimEnd('/')
$tokenizeBody = @{ content = $ReferencePrompt; add_special = $false } | ConvertTo-Json -Compress
$referenceTokenization = Invoke-RestMethod -Method Post -Uri "$baseUrl/tokenize" -ContentType 'application/json' -Body $tokenizeBody -TimeoutSec 120
$referencePromptIds = @($referenceTokenization.tokens | ForEach-Object { [uint32] $_ })

$tokenizerOutput = @(& $EngineExe tokenize $Model $ReferencePrompt)
if ($LASTEXITCODE -ne 0) { throw 'Ynix tokenize falhou.' }
$tokenLine = $tokenizerOutput | Where-Object { $_ -match '^IDs:' } | Select-Object -Last 1
if (-not $tokenLine) { throw 'Ynix não retornou IDs do prompt.' }
$ynixPromptIds = @(($tokenLine -replace '^IDs:\s*', '').Trim() -split '\s+' | ForEach-Object { [uint32] $_ })
if (($referencePromptIds -join ',') -ne ($ynixPromptIds -join ',')) {
    throw "IDs do prompt divergentes.`nReferência: $($referencePromptIds -join ' ')`nYnix: $($ynixPromptIds -join ' ')"
}

$referenceRequest = @{
    prompt = $referencePromptIds
    n_predict = $MaxTokens
    temperature = 0
    top_k = 0
    top_p = 1
    min_p = 0
    typical_p = 1
    repeat_penalty = 1
    presence_penalty = 0
    frequency_penalty = 0
    n_probs = 1
    return_tokens = $true
    cache_prompt = $false
    stop = @('YnixComparisonStopSequence')
} | ConvertTo-Json -Compress
$referenceResponse = Invoke-RestMethod -Method Post -Uri "$baseUrl/completion" -ContentType 'application/json' -Body $referenceRequest -TimeoutSec 300
$referenceIds = @($referenceResponse.tokens | ForEach-Object { [uint32] $_ })
$referenceTerminatorId = $null
if ($referenceResponse.stop_type -eq 'eos' -and $referenceIds.Count -gt 0) {
    $referenceTerminatorId = $referenceIds[-1]
    if ($referenceIds.Count -gt 1) { $referenceIds = @($referenceIds[0..($referenceIds.Count - 2)]) }
    else { $referenceIds = @() }
}

$generateArguments = @('generate', $Model, $UserPrompt, "$MaxTokens", '--ids', '--prompt-ids')
if (-not $CpuOnly -and $GpuMemoryLimitMiB -gt 0) {
    $generateArguments += @('--gpu-memory-limit-mib', "$GpuMemoryLimitMiB")
}
$previousIcd = $env:VK_ICD_FILENAMES
try {
    if ($CpuOnly) {
        # Disable Vulkan only in the Ynix child process. A small cache limit
        # can still run small projections on the GPU and is not CPU-only.
        $env:VK_ICD_FILENAMES = Join-Path $env:TEMP ("ynix-vulkan-disabled-{0}.json" -f [guid]::NewGuid().ToString('N'))
        $diagnostics = @(& $EngineExe diagnostics)
        if ($LASTEXITCODE -ne 0 -or ($diagnostics -match '(?m)^Vulkan compute:')) {
            throw 'Could not verify that the CPU-only process has Vulkan disabled.'
        }
    }
    $ynixOutput = @(& $EngineExe @generateArguments)
}
finally {
    if ($null -eq $previousIcd) { Remove-Item Env:VK_ICD_FILENAMES -ErrorAction SilentlyContinue }
    else { $env:VK_ICD_FILENAMES = $previousIcd }
}
if ($LASTEXITCODE -ne 0) { throw 'Ynix generate falhou.' }
$generatedLine = $ynixOutput | Where-Object { $_ -match '^Generated IDs:' } | Select-Object -Last 1
if (-not $generatedLine) { throw 'Ynix generate não retornou os IDs gerados.' }
$effectivePromptLine = $ynixOutput | Where-Object { $_ -match '^Prompt IDs:' } | Select-Object -Last 1
if (-not $effectivePromptLine) { throw 'Ynix generate não retornou os IDs efetivos do prompt.' }
$effectivePromptIds = @(($effectivePromptLine -replace '^Prompt IDs:\s*', '').Trim() -split '\s+' | ForEach-Object { [uint32] $_ })
if (($referencePromptIds -join ',') -ne ($effectivePromptIds -join ',')) {
    throw "O prompt enviado à referência difere do prompt efetivo de generate.`nReferência: $($referencePromptIds -join ' ')`nGenerate: $($effectivePromptIds -join ' ')"
}
$generatedLineIndex = [Array]::IndexOf([object[]]$ynixOutput, [object]$generatedLine)
$ynixText = if ($generatedLineIndex -gt 0) {
    ($ynixOutput[0..($generatedLineIndex - 1)] -join [Environment]::NewLine).TrimEnd([char]13, [char]10)
} else { '' }
$idText = ($generatedLine -replace '^Generated IDs:\s*', '').Trim()
$ynixIds = if ($idText) { @($idText -split '\s+' | ForEach-Object { [uint32] $_ }) } else { @() }

$commonLength = [Math]::Min($ynixIds.Count, $referenceIds.Count)
$firstMismatch = -1
for ($i = 0; $i -lt $commonLength; ++$i) {
    if ($ynixIds[$i] -ne $referenceIds[$i]) { $firstMismatch = $i; break }
}
if ($firstMismatch -lt 0 -and $ynixIds.Count -ne $referenceIds.Count) { $firstMismatch = $commonLength }

[pscustomobject]@{
    Model = [IO.Path]::GetFileName($Model)
    PromptTokenCount = $referencePromptIds.Count
    YnixGeneratedTokens = $ynixIds.Count
    ReferenceGeneratedTokens = $referenceIds.Count
    ReferenceTerminatorId = $referenceTerminatorId
    FirstDivergentPosition = if ($firstMismatch -ge 0) { $firstMismatch + 1 } else { $null }
    YnixText = $ynixText
    ReferenceText = $referenceResponse.content
    DecodedTextMatch = ($ynixText -ceq $referenceResponse.content)
    Backend = if ($CpuOnly) { 'CPU (Vulkan ICD disabled)' } elseif ($GpuMemoryLimitMiB -gt 0) { "Vulkan cache limit $GpuMemoryLimitMiB MiB with CPU fallback" } else { 'automatic Vulkan budget' }
    YnixIds = $ynixIds -join ' '
    ReferenceIds = $referenceIds -join ' '
    ExactMatch = ($firstMismatch -lt 0)
} | Format-List
