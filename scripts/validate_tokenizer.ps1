param(
    [Parameter(Mandatory = $true)] [string] $ReferenceTokenizer,
    [Parameter(Mandatory = $true)] [string] $Qwen3Model,
    [Parameter(Mandatory = $true)] [string] $Qwen25Model,
    [string] $Qwen35Model,
    [string] $EngineExe = (Join-Path $PSScriptRoot '..\build-gcc\Ynix AI Engine.exe')
)

$ErrorActionPreference = 'Continue'
$models = @($Qwen3Model, $Qwen25Model)
if ($Qwen35Model) { $models += $Qwen35Model }
foreach ($path in @($ReferenceTokenizer, $EngineExe) + $models) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "File not found: $path"
    }
}

$newline = [Environment]::NewLine
$chatPrompt = '<|im_start|>user' + $newline + 'Oi<|im_end|>' + $newline + '<|im_start|>assistant' + $newline
$prompts = @(
    'Hello world!',
    ('Ol' + [char]0x00E1 + ', mundo! ' + [char]::ConvertFromUtf32(0x1F642)),
    'multiple   spaces & punctuation: (a/b); [x] {y}.',
    '  spaces', '   spaces', '    spaces', 'spaces  ', 'spaces   ',
    'a1b23', '12345', 'a/b', '/ab', '(a/b);', 'x_y', 'foo.bar', 'abc,def',
    "don't won't we're I'M",
    (-join [char[]](0x3053, 0x3093, 0x306B, 0x3061, 0x306F, 0x3001, 0x4E16, 0x754C, 0xFF01)),
    ('a' + [char]0x3002 + 'b'),
    ('a' + [char]0x2014 + 'b'),
    ([char]0x00A9 + 'abc' + [char]0x2122),
    'a+b',
    ($chatPrompt)
)

function Get-ReferenceIds([string] $Model, [string] $Prompt) {
    $lines = @(& $ReferenceTokenizer -m $Model --ids --no-escape -p $Prompt 2>$null)
    if ($LASTEXITCODE -ne 0) { throw "Reference tokenizer failed for prompt: $Prompt" }
    $idLine = $lines | Where-Object { $_.Trim() -match '^\[\s*\d+(?:\s*,\s*\d+)*\s*\]$' } | Select-Object -Last 1
    if (-not $idLine) { throw "Reference tokenizer returned no IDs for prompt: $Prompt" }
    return (($idLine.Trim() -replace '[\[\]\s]', '') -split ',' | ForEach-Object { [uint32] $_ })
}

function Get-YnixIds([string] $Model, [string] $Prompt) {
    $lines = @(& $EngineExe tokenize $Model $Prompt)
    if ($LASTEXITCODE -ne 0) { throw "Ynix tokenizer failed for prompt: $Prompt" }
    $idLine = $lines | Where-Object { $_ -match '^IDs:' } | Select-Object -Last 1
    if (-not $idLine) { throw "Ynix returned no token IDs for prompt: $Prompt" }
    $values = ($idLine -replace '^IDs:\s*', '').Trim()
    if (-not $values) { return @() }
    return ($values -split '\s+' | ForEach-Object { [uint32] $_ })
}

$total = 0
foreach ($model in $models) {
    foreach ($prompt in $prompts) {
        $expected = @(Get-ReferenceIds $model $prompt)
        $actual = @(Get-YnixIds $model $prompt)
        if (($expected -join ',') -ne ($actual -join ',')) {
            throw "Tokenizer mismatch for '$prompt'`nReference: $($expected -join ' ')`nYnix: $($actual -join ' ')"
        }
        ++$total
    }
}

Write-Output "Tokenizer validated: $total prompt/model comparisons matched llama-tokenize."
