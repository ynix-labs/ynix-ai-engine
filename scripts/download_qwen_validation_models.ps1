param(
    [string]$ModelDirectory = (Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Models')
)

$ErrorActionPreference = 'Stop'

$models = @(
    @{ Repository = 'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF'; File = 'Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf' },
    @{ Repository = 'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF'; File = 'Qwen_Qwen3-4B-Instruct-2507-Q5_K_M.gguf' },
    @{ Repository = 'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF'; File = 'Qwen_Qwen3-4B-Instruct-2507-Q6_K.gguf' },
    @{ Repository = 'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF'; File = 'Qwen_Qwen3-4B-Instruct-2507-Q8_0.gguf' },
    @{ Repository = 'bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF'; File = 'Qwen_Qwen3-4B-Instruct-2507-bf16.gguf' },
    @{ Repository = 'bartowski/Qwen_Qwen3-0.6B-GGUF'; File = 'Qwen_Qwen3-0.6B-Q4_K_M.gguf' },
    @{ Repository = 'bartowski/Qwen_Qwen3-1.7B-GGUF'; File = 'Qwen_Qwen3-1.7B-Q4_K_M.gguf' },
    @{ Repository = 'bartowski/Qwen2.5-3B-Instruct-GGUF'; File = 'Qwen2.5-3B-Instruct-Q4_K_M.gguf' },
    @{ Repository = 'mradermacher/Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated-GGUF'; File = 'Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated.Q4_K_M.gguf' }
)

New-Item -ItemType Directory -Path $ModelDirectory -Force | Out-Null
$repositoryTrees = @{}

foreach ($model in $models) {
    $repository = $model.Repository
    if (-not $repositoryTrees.ContainsKey($repository)) {
        $uri = "https://huggingface.co/api/models/$repository/tree/main?recursive=false&expand=false"
        $repositoryTrees[$repository] = Invoke-RestMethod -Uri $uri
    }

    $entry = $repositoryTrees[$repository] | Where-Object path -eq $model.File | Select-Object -First 1
    if (-not $entry) { throw "Arquivo não encontrado no Hugging Face: $repository/$($model.File)" }

    $destination = Join-Path $ModelDirectory $model.File
    if (Test-Path -LiteralPath $destination) {
        $currentSize = (Get-Item -LiteralPath $destination).Length
        if ($currentSize -eq $entry.size) {
            Write-Output "Já disponível: $($model.File)"
            continue
        }
        if ($currentSize -gt $entry.size) {
            throw "O arquivo local é maior que o arquivo de origem; confira manualmente: $destination"
        }
    }

    Write-Output "Baixando $($model.File) ($([math]::Round($entry.size / 1GB, 2)) GiB)..."
    $url = "https://huggingface.co/$repository/resolve/main/$($model.File)"
    & curl.exe --location --fail --retry 4 --retry-all-errors --continue-at - --output $destination $url
    if ($LASTEXITCODE -ne 0) { throw "Falha no download de $($model.File), código $LASTEXITCODE" }

    $downloadedSize = (Get-Item -LiteralPath $destination).Length
    if ($downloadedSize -ne $entry.size) {
        throw "Tamanho divergente em $($model.File): esperado $($entry.size), recebido $downloadedSize"
    }
    Write-Output "Concluído: $($model.File)"
}

Write-Output "Modelos salvos em: $ModelDirectory"
