# Ynix AI Engine

Engine de inferencia local, iniciada como projeto C++20 independente.

## Alvo inicial

- GGUF e arquitetura Qwen3, validada primeiro com `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`.
- CPU e GPU Radeon RX 580 via Vulkan, com execucao hibrida quando necessario.
- Segundo alvo de compatibilidade: Qwen2.5 Coder 3B.

## Estado

A engine le cabecalhos GGUF, indexa tensores e mapeia os pesos no espaco de enderecamento virtual, sem copiar o arquivo inteiro para outro buffer de RAM. Os decodificadores Q4_K/Q6_K, multiplicacao matriz-vetor em Q4_K/Q6_K/F16/F32 e primitivas RMSNorm, SiLU e softmax para CPU estao implementados. Ainda nao executa inferencia completa: tokenizer, RoPE, atencao, KV cache e amostragem precisam ser integrados; depois virao os kernels Vulkan e a distribuicao entre CPU e GPU.

O projeto nao depende do runtime llama.cpp. O `llama.cpp` instalado em `V:\Dev\llama` pode ser usado localmente como referencia de resultados e desempenho durante o desenvolvimento.

## Compilar (Windows)

```powershell
cmake -S . -B build-gcc -G Ninja `
  -DCMAKE_CXX_COMPILER=V:/Dev/scoop/apps/mingw/current/bin/g++.exe `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gcc
```

## Inspecionar um modelo

```powershell
& ".\build-gcc\Ynix AI Engine.exe" inspect "V:\Dev\SimplesCode\runtime\models\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" --validate
& ".\build-gcc\Ynix AI Engine.exe" inspect "caminho\modelo.gguf" --tensors
```

O parser nao carrega os dados dos pesos para um buffer separado. Arquivos GGUF e executaveis ficam fora do controle de versao por `.gitignore`.
