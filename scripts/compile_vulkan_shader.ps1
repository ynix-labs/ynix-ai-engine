param(
    [Parameter(Mandatory = $true)]
    [string]$Compiler
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$buildDirectory = Join-Path $projectRoot 'build-gcc'
New-Item -ItemType Directory -Force $buildDirectory | Out-Null

function Compile-ShaderHeader([string] $shaderName, [string] $arrayName) {
    $shaderPath = Join-Path $projectRoot "shaders/$shaderName"
    $spirvPath = Join-Path $buildDirectory ([System.IO.Path]::ChangeExtension($shaderName, '.spv'))
    $headerPath = Join-Path $projectRoot "src/$arrayName.hpp"
    & $Compiler -V $shaderPath -o $spirvPath
    if ($LASTEXITCODE -ne 0) { throw "GLSL compilation failed for $shaderName with exit code $LASTEXITCODE" }

    $bytes = [System.IO.File]::ReadAllBytes($spirvPath)
    if (($bytes.Length % 4) -ne 0) { throw "SPIR-V size for $shaderName must be aligned to 32-bit words" }
    $words = [System.Collections.Generic.List[uint32]]::new()
    for ($offset = 0; $offset -lt $bytes.Length; $offset += 4) {
        $words.Add([BitConverter]::ToUInt32($bytes, $offset))
    }

    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add('#pragma once')
    $lines.Add('#include <array>')
    $lines.Add('#include <cstdint>')
    $lines.Add('namespace ynix_ai_engine::detail {')
    $lines.Add("inline constexpr std::array<std::uint32_t, $($words.Count)> $arrayName{")
    for ($index = 0; $index -lt $words.Count; $index += 6) {
        $end = [Math]::Min($index + 5, $words.Count - 1)
        $chunk = for ($item = $index; $item -le $end; $item++) { '0x{0:x8}u' -f $words[$item] }
        $lines.Add('    ' + ($chunk -join ', ') + ',')
    }
    $lines.Add('};')
    $lines.Add('}')
    [System.IO.File]::WriteAllText($headerPath, ($lines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))
}

Compile-ShaderHeader 'quantized_gemv.comp' 'quantized_gemv_spirv'
Compile-ShaderHeader 'silu_gate.comp' 'silu_gate_spirv'
Compile-ShaderHeader 'causal_attention.comp' 'causal_attention_spirv'
Compile-ShaderHeader 'qkv_transform.comp' 'qkv_transform_spirv'
Compile-ShaderHeader 'residual_rms.comp' 'residual_rms_spirv'
