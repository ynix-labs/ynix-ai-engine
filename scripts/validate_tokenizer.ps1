param(
    [Parameter(Mandatory = $true)] [string] $ReferenceTokenizer,
    [Parameter(Mandatory = $true)] [string] $Qwen3Model,
    [Parameter(Mandatory = $true)] [string] $Qwen25Model,
    [string] $EngineExe = (Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe')
)

$ErrorActionPreference = 'Continue'
foreach ($path in @($ReferenceTokenizer, $Qwen3Model, $Qwen25Model, $EngineExe)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Arquivo nao encontrado: $path"
    }
}

$prompts = @(
    'Hello world!',
    'Olá, mundo! 🙂',
    'multiple   spaces & punctuation: (a/b); [x] {y}.',
    '  spaces',
    '   spaces',
    '    spaces',
    'spaces  ',
    'spaces   ',
    'a1b23',
    '12345',
    'a/b',
    '/ab',
    '(a/b);',
    'x_y',
    'foo.bar',
    'abc,def',
    "don't won't we're I'M",
    'こんにちは、世界！',
    'a。b',
    '日本語のテスト：はい。',
    'a—b',
    '©abc™',
    'a+b',
    '🧑‍💻 code',
    'नमस्ते दुनिया',
    "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n"
)

function Get-ReferenceIds([string] $Model, [string] $Prompt) {
    $lines = @(& $ReferenceTokenizer -m $Model --ids --no-escape -p $Prompt 2>$null)
    if ($LASTEXITCODE -ne 0) { throw "llama-tokenize falhou para: $Prompt" }
    $idLine = $lines | Where-Object { $_.Trim() -match '^\[\s*\d+(?:\s*,\s*\d+)*\s*\]$' } | Select-Object -Last 1
    if (-not $idLine) { throw "llama-tokenize nao retornou IDs para: $Prompt" }
    return (($idLine.Trim() -replace '[\[\]\s]', '') -split ',' | ForEach-Object { [uint32] $_ })
}

function Get-YnixIds([string] $Model, [string] $Prompt) {
    $lines = @(& $EngineExe tokenize $Model $Prompt)
    if ($LASTEXITCODE -ne 0) { throw "Ynix tokenize falhou para: $Prompt" }
    $idLine = $lines | Where-Object { $_ -match '^IDs:' } | Select-Object -Last 1
    if (-not $idLine) { throw "Ynix nao retornou IDs para: $Prompt" }
    $values = ($idLine -replace '^IDs:\s*', '').Trim()
    if (-not $values) { return @() }
    return ($values -split '\s+' | ForEach-Object { [uint32] $_ })
}

$total = 0
foreach ($model in @($Qwen3Model, $Qwen25Model)) {
    foreach ($prompt in $prompts) {
        $expected = @(Get-ReferenceIds $model $prompt)
        $actual = @(Get-YnixIds $model $prompt)
        if (($expected -join ',') -ne ($actual -join ',')) {
            throw "Divergencia no tokenizer para '$prompt'`nReferencia: $($expected -join ' ')`nYnix: $($actual -join ' ')"
        }
        ++$total
    }
}

Write-Output "Tokenizer validado: $total comparacoes de prompt/modelo coincidiram com llama-tokenize."
