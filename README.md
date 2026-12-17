# Ynix AI Engine

Engine de inferencia local, iniciada como projeto C++20 independente.

## Alvo inicial

- GGUF e arquitetura Qwen3, validada primeiro com `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`.
- CPU e GPU Radeon RX 580 via Vulkan, com execucao hibrida quando necessario.
- Segundo alvo de compatibilidade: Qwen2.5 Coder 3B.

## Estado

A engine le cabecalhos GGUF, preserva dados do tokenizer, indexa tensores e mapeia pesos sem copiar o arquivo inteiro para outro buffer de RAM. Ha um caminho incremental CPU para Qwen2/Qwen3 que compoe embeddings, projecoes, RMSNorm, SiLU, softmax, RoPE, atencao GQA, KV cache e logits de saida. O tokenizer BPE e a CLI experimental `generate` estao incluidos. Essa primeira integracao ainda precisa de validacao numerica/tokenizador e pode ser lenta na CPU; nao e uma release estavel. Vulkan, sampling configuravel, templates fieis ao metadata e modo hibrido ainda faltam.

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
& ".\build-gcc\Ynix AI Engine.exe" generate "caminho\modelo.gguf" "Ola, quem e voce?" 16
```

O parser nao carrega os dados dos pesos para um buffer separado. Arquivos GGUF e executaveis ficam fora do controle de versao por `.gitignore`.

Consulte [ROADMAP.md](ROADMAP.md) para os criterios que definem quando a engine esta completa.
