# 🧰 Requisitos e compilação

[← Índice da documentação](README.md) · [README do projeto](../README.md) · [Roadmap](../ROADMAP.md)

## Requisitos

### Para compilar

- Windows x64.
- CMake 3.20 ou mais recente.
- Compilador C e C++ com suporte a C++20, como MinGW-w64 GCC ou MSVC.
- Ninja é opcional; use-o se selecionar `-G Ninja` no CMake.
- PowerShell para executar os scripts de validação e geração do shader.

Os caminhos para o compilador variam de computador para computador. Se o CMake não localizar o compilador automaticamente, configure `CMAKE_C_COMPILER` e `CMAKE_CXX_COMPILER` com os caminhos instalados na sua máquina. Não use caminhos de outra máquina como referência fixa.

### Para executar

- No modo CPU, não é necessário instalar uma biblioteca de inferência externa.
- Para Vulkan, é necessário um driver gráfico com suporte a compute e o carregador Vulkan do sistema. A engine escolhe o backend Vulkan quando disponível; operações não suportadas podem recorrer à CPU.
- Os headers Vulkan e o Volk usados no build estão incluídos no repositório. O runtime não depende de `llama.cpp`.
- Os modelos GGUF são arquivos externos ao repositório. O local compartilhado recomendado no Windows é `%USERPROFILE%\Documents\Models`; veja [Modelos compartilhados](SHARED_MODELS.md).

## Compilar com o compilador padrão

Na raiz do repositório:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Para usar Ninja, caso esteja instalado:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Os executáveis serão gerados em `build`: `Ynix AI Engine.exe` e `Ynix AI Engine Server.exe`.

## Compilar com um toolchain específico

Se houver mais de um compilador instalado, informe os caminhos locais ao configurar o CMake. Exemplo genérico para MinGW-w64:

```powershell
cmake -S . -B build-gcc -G Ninja `
  -DCMAKE_C_COMPILER='CAMINHO\PARA\gcc.exe' `
  -DCMAKE_CXX_COMPILER='CAMINHO\PARA\g++.exe' `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gcc --parallel
```

Substitua os dois valores de exemplo por caminhos existentes no seu computador. Não é necessário usar esse formato se o CMake já encontrar um compilador compatível.

## Regenerar os shaders Vulkan

O build normal usa o SPIR-V já incluído no código e não exige compilador GLSL. Para alterar os shaders GEMV, SwiGLU, atenção causal, transformação QKV ou residual/RMSNorm, instale `glslang` e execute o gerador dos shaders:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\compile_vulkan_shader.ps1 `
  -Compiler 'CAMINHO\PARA\glslang.exe'
```

O padrão usa oito tokens e uma linha de saída por grupo de trabalho. Para experimentar outra largura de token ou agrupar linhas de saída no GEMV de prefill, passe os mesmos valores ao gerador e ao CMake. Exemplo com oito tokens e duas linhas de saída por grupo:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\compile_vulkan_shader.ps1 `
  -Compiler 'CAMINHO\PARA\glslang.exe' `
  -TokenTileWidth 8 `
  -PrefillTokenTileWidth 16 `
  -OutputRowTile 2

cmake -S . -B build-gcc -DYNIX_TOKEN_TILE_WIDTH=8 -DYNIX_PREFILL_TOKEN_TILE_WIDTH=16 -DYNIX_OUTPUT_ROW_TILE=2
cmake --build build-gcc --config Release --parallel
ctest --test-dir build-gcc --output-on-failure
```

`TokenTileWidth` e `PrefillTokenTileWidth` aceitam 4, 8 ou 16; `OutputRowTile` aceita 1, 2 ou 4. Os tiles de decode e prefill são independentes. O build verifica que C++ e SPIR-V usam os mesmos valores e falha quando não correspondem. No perfil medido na RX 580, o padrão usa 8×1 para decode e 16×1 para prefill; ajuste e meça as duas rotas no hardware-alvo. Para voltar a 8×1 em ambas, regenere os shaders com `-TokenTileWidth 8 -PrefillTokenTileWidth 8 -OutputRowTile 1` e configure CMake com `-DYNIX_TOKEN_TILE_WIDTH=8 -DYNIX_PREFILL_TOKEN_TILE_WIDTH=8 -DYNIX_OUTPUT_ROW_TILE=1`. Em seguida, compile novamente e rode `ctest`.

## Navegação

[CLI](CLI.md) · [API HTTP](API.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Desempenho](PERFORMANCE_STATUS.md)
