param(
    [Parameter(Mandatory = $true)]
    [string]$Compiler,
    [ValidateSet(4, 8, 16)]
    [int]$TokenTileWidth = 8,
    [ValidateSet(1, 2, 4)]
    [int]$OutputRowTile = 1,
    [ValidateSet(4, 8, 16)]
    [int]$PrefillTokenTileWidth = 8,
    [ValidateSet(64, 128, 256)]
    [int]$PrefillWorkgroupSize = 64
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$buildDirectory = Join-Path $projectRoot 'build-gcc'
New-Item -ItemType Directory -Force $buildDirectory | Out-Null

function Compile-ShaderHeader([string] $shaderName, [string] $arrayName, [int] $shaderRowTile, [int] $shaderTokenTile, [int] $shaderWorkgroupSize = 128) {
    $shaderPath = Join-Path $projectRoot "shaders/$shaderName"
    $spirvPath = Join-Path $buildDirectory ([System.IO.Path]::ChangeExtension($shaderName, '.spv'))
    $headerPath = Join-Path $projectRoot "src/$arrayName.hpp"
    & $Compiler -V "-DTOKEN_TILE_WIDTH=$shaderTokenTile" "-DOUTPUT_ROW_TILE=$shaderRowTile" "-DWORKGROUP_SIZE=$shaderWorkgroupSize" $shaderPath -o $spirvPath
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
    if ($arrayName -eq 'quantized_gemv_spirv') {
        $lines.Add("inline constexpr std::uint32_t quantized_gemv_token_tile_width = $TokenTileWidth;")
        $lines.Add('inline constexpr std::uint32_t quantized_gemv_output_row_tile = 1;')
    }
    if ($arrayName -eq 'quantized_gemv_prefill_spirv') {
        $lines.Add("inline constexpr std::uint32_t quantized_gemv_prefill_token_tile_width = $shaderTokenTile;")
        $lines.Add("inline constexpr std::uint32_t quantized_gemv_prefill_output_row_tile = $shaderRowTile;")
        $lines.Add("inline constexpr std::uint32_t quantized_gemv_prefill_workgroup_size = $shaderWorkgroupSize;")
    }
    $lines.Add('}')
    [System.IO.File]::WriteAllText($headerPath, ($lines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))
}

Compile-ShaderHeader 'quantized_gemv.comp' 'quantized_gemv_spirv' 1 $TokenTileWidth
Compile-ShaderHeader 'quantized_gemv.comp' 'quantized_gemv_prefill_spirv' $OutputRowTile $PrefillTokenTileWidth $PrefillWorkgroupSize
Compile-ShaderHeader 'silu_gate.comp' 'silu_gate_spirv' 1 $TokenTileWidth
Compile-ShaderHeader 'causal_attention.comp' 'causal_attention_spirv' 1 $TokenTileWidth
Compile-ShaderHeader 'qkv_transform.comp' 'qkv_transform_spirv' 1 $TokenTileWidth
Compile-ShaderHeader 'qkv_transform_prefill.comp' 'qkv_transform_prefill_spirv' 1 $TokenTileWidth
Compile-ShaderHeader 'residual_rms.comp' 'residual_rms_spirv' 1 $TokenTileWidth
Compile-ShaderHeader 'residual_rms_prefill.comp' 'residual_rms_prefill_spirv' 1 $TokenTileWidth
