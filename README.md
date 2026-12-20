# 🧠 Ynix AI Engine

Engine independente de inferência local, escrita em C++20. O runtime e os kernels pertencem a este projeto; `llama.cpp` é usado somente como referência local nas comparações de desenvolvimento.

## 🎯 Estado atual

A engine lê GGUF e executa Qwen2/Qwen3 na CPU ou na GPU por Vulkan. O backend GPU inclui kernels GEMV Q4_K/Q6_K, atenção causal GQA e KV cache device-local para Qwen2/Qwen3. No decode, QKV, QK-Norm/RoPE, atenção, projeção O, residual, RMSNorm e MLP SwiGLU/down compartilham uma submissão por camada. No decode Qwen2/Qwen3 em prompts que ativam Vulkan, as camadas são encadeadas numa submissão e uma espera por forward; prompts curtos como `Oi` ainda podem selecionar atenção CPU. A sombra K/V na CPU mantém o fallback. O servidor HTTP oferece geração em fluxo SSE.

Na RX 580, um prompt reproduzível de 559 tokens no Qwen3 reduziu o prefill de 118,55 s para 82,69 s; no Qwen2.5, com 580 tokens, caiu de 80,39 s para 70,59 s. Os IDs greedy coincidiram com o build anterior nos dois modelos. Para sequências previstas com 64 tokens ou mais, a atenção na GPU mantém o KV cache local; sequências menores usam atenção CPU para evitar o custo de alocação e dispatch. Se faltar orçamento ou o formato não for suportado, o runtime recorre ao caminho CPU. A v1.0 permanece incompleta: ainda faltam validação numérica integral, contextos próximos ao limite, mais medições controladas e manter ativações entre camadas na GPU. Acompanhe o [progresso por etapas](docs/PROGRESS.md), o [roadmap](ROADMAP.md) e o [relatório de desempenho](docs/PERFORMANCE_STATUS.md).

## 📦 Modelos-alvo

- `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`
- `Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf`

Os projetos locais usam `%USERPROFILE%\Documents\Models` como diretório compartilhado. Consulte [Modelos compartilhados](docs/SHARED_MODELS.md) e a [matriz de compatibilidade](docs/MODEL_COMPATIBILITY.md).

## 🚀 Início rápido

Os requisitos e as instruções de compilação estão em [Requisitos e compilação](docs/REQUIREMENTS.md). Após compilar, use a CLI para inspecionar um GGUF e gerar uma resposta:

```powershell
$model = Join-Path $env:USERPROFILE 'Documents\Models\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf'
$engine = '.\build\Ynix AI Engine.exe'

& $engine inspect $model --validate
& $engine generate $model 'Olá, quem é você?' 32 --perf
& $engine benchmark $model 'Olá' 32 3
```

Veja a [referência da CLI](docs/CLI.md) para os demais comandos ou o guia da [API HTTP](docs/API.md) para iniciar o servidor.

## 🧭 Documentação

Abra o [índice da documentação](docs/README.md) para navegar por instalação, CLI, API, modelos, streaming, desempenho e validação. O [progresso por etapas](docs/PROGRESS.md) resume o estado atual; o [roadmap da v1.0](ROADMAP.md) define os critérios de aceite; a [validação numérica](docs/NUMERICAL_VALIDATION.md) registra comparações com a referência e entre os caminhos CPU/GPU.

## 🧩 Independência do runtime

Os pesos, tokenizador, operadores, kernels e servidor de inferência são implementados neste projeto. `llama.cpp` não é uma dependência de build ou de execução. Os arquivos GGUF e os executáveis compilados ficam fora do Git.
