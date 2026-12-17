# Ynix AI Engine

Engine de inferencia local, iniciada como projeto C++20 independente.

## Alvo inicial

- GGUF e arquitetura Qwen3, validada primeiro com `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`.
- CPU e GPU Radeon RX 580 via Vulkan, com execucao hibrida quando necessario.
- Segundo alvo de compatibilidade: Qwen2.5 Coder 3B.

## Estado

A engine le cabecalhos GGUF, preserva dados do tokenizer, indexa tensores e mapeia pesos sem copiar o arquivo inteiro para outro buffer de RAM. Os decodificadores Q4_K/Q6_K, GEMV em Q4_K/Q6_K/F16/F32, busca de embeddings, RMSNorm, SiLU, softmax, RoPE, atencao GQA e KV cache estao implementados como primitivas CPU. Tambem ha um primeiro tokenizer BPE byte-level para vocabularios GPT-2 em GGUF. Ainda nao executa inferencia completa: tokenizer, operadores e KV cache precisam de validacao numerica; falta integrar o grafo Qwen, templates de conversa, sampling e CLI de geracao. Depois virao kernels Vulkan e distribuicao CPU/GPU.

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
& ".\build-gcc\Ynix AI Engine.exe" tokenize "caminho\modelo.gguf" "Ola mundo"
```

O parser nao carrega os dados dos pesos para um buffer separado. Arquivos GGUF e executaveis ficam fora do controle de versao por `.gitignore`.

Consulte [ROADMAP.md](ROADMAP.md) para os criterios que definem quando a engine esta completa.
