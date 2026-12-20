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

O build normal usa o SPIR-V já incluído no código e não exige compilador GLSL. Para alterar os shaders GEMV, SwiGLU, atenção causal, transformação QKV ou residual/RMSNorm, instale `glslang` e execute o gerador dos cinco shaders:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\compile_vulkan_shader.ps1 `
  -Compiler 'CAMINHO\PARA\glslang.exe'
```

O padrão usa tile 8. Para experimentar outra largura, passe o mesmo valor ao gerador e ao CMake. Exemplo com tile 4:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\compile_vulkan_shader.ps1 `
  -Compiler 'CAMINHO\PARA\glslang.exe' `
  -TokenTileWidth 4

cmake -S . -B build-tile4 -DYNIX_TOKEN_TILE_WIDTH=4
cmake --build build-tile4 --config Release --parallel
ctest --test-dir build-tile4 --output-on-failure
```

Os valores aceitos são 4, 8 e 16. O build verifica que a largura do C++ corresponde ao SPIR-V incluído; se forem diferentes, a compilação falha. Para voltar ao padrão, regenere os shaders sem `-TokenTileWidth` (ou informe `8`) e configure `-DYNIX_TOKEN_TILE_WIDTH=8`. Depois, recompile o projeto e rode a suíte com `ctest --test-dir build --output-on-failure`.

## Navegação

[CLI](CLI.md) · [API HTTP](API.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Desempenho](PERFORMANCE_STATUS.md)
