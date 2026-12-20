# 🏗️ Progresso do Ynix AI Engine

[← README](../README.md) · [Roadmap v1.0](../ROADMAP.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Validação numérica](NUMERICAL_VALIDATION.md)

> **Estado do produto:** em desenvolvimento · **v1.0:** não concluída · **próxima meta técnica:** localizar e corrigir a divergência numérica do prefill Vulkan em prompts longos.

![Painel visual de progresso: estágios do projeto e redução de esperas Vulkan](assets/progress-dashboard.svg)

## 📍 Etapas do produto

O indicador visual acompanha o estágio de desenvolvimento; não é um percentual global da v1.0. O checklist oficial e os critérios de aceite ficam no [roadmap](../ROADMAP.md).

| Etapa | Situação | Evidência atual | Próxima entrega |
|---|---|---|---|
| **01 · GGUF, memória e tokenizer** | 🟡 **EM ANDAMENTO** | GGUF v2/v3, mapeamento dos pesos e validação estrutural; 69/69 sequências de IDs numa amostra de três tokenizadores. | Cobertura diferencial mais ampla e fechar todos os limites de memória. |
| **02 · Forward, KV cache e geração** | 🟡 **EM ANDAMENTO** | Qwen3 e Qwen2.5 coincidem com referência em `Oi`; Qwen3 CPU-only também coincidiu em oito IDs num prompt ChatML de 137 tokens. Vulkan automático divergiu no primeiro ID no mesmo prompt. O comparador agora valida os IDs efetivos formatados pelo runtime. | Localizar e corrigir a diferença numérica entre prefill GPU e CPU em sequência longa. |
| **03 · Vulkan RX 580 e modo híbrido** | 🟡 **EM ANDAMENTO** | Decode Qwen2/Qwen3 usa uma espera/forward; GEMV Q4_K melhorou decode em cinco modelos Q4 (6–29%); Q5_K e Q6_K pareados acrescentaram +30% e +43% no Qwen3 4B; Q8_0 coincidiu com referência até EOS (sem kernel pareado); BF16 híbrido ganhou +8% com leitura pareada; fixture F16/BF16 passou. Trace longo atualizado mostra RMSE hidden `0,00154` na camada 0 e `0,04105` na camada 1, e IDs/logits divergentes entre Vulkan e CPU. | Localizar a primeira operação divergente no prefill GPU e revalidar fallback híbrido. |
| **04 · Prefill em lote** | 🟠 **EM VALIDAÇÃO** | QKV em lote, Q/K norm, RoPE, atenção causal, projeção O e MLP fundidos numa submissão por layer para blocos de até 128 tokens; fixture sintético compara três tokens com CPU numa submissão. Nos modelos-alvo de 36 layers, as esperas caíram de 73 para 37 e o prefill subiu 33%/31% nas cinco rodadas aquecidas. Qwen3 coincidiu com referência por 128 IDs; Qwen2.5 até EOS. Qwen3 0.6B/1.7B medidos após fusão; contextos 512–4.096 tokens ainda sem validação pós-fusão. | Otimizar QKV/QK norm/RoPE e medir contextos 512, 1.024 e próximos de 4.096 tokens. |
| **05 · Testes, referência e documentação** | 🟡 **EM ANDAMENTO** | Build Release e CTest passaram com Vulkan ativo e ICD inválido; trace por layer e verificação de IDs efetivos do prompt agora cobrem o caso longo. | Localizar a operação que amplifica o erro e medir cobertura adicional de formatos/contextos. |
| **06 · API e release v1.0** | ⚪ **PENDENTE** | CLI, servidor HTTP e SSE já existem. | Fechar todos os critérios do roadmap e validar instalação, API, streaming e build reproduzível. |

## 📊 Marco de desempenho medido

Esta barra mede **somente a redução das esperas Vulkan no decode com atenção GPU**, ativada quando `prompt_tokens + max_tokens >= 64`. Nesse caminho, a linha de base registrada era 109 esperas por forward; a cadeia de profundidade completa registra uma espera no fim do forward, após camadas, RMSNorm e logits. Prompts curtos usam atenção CPU e continuam em outro caminho.

| Indicador | Antes | Atual | Meta | Progresso desta métrica |
|---|---:|---:|---:|---:|
| Esperas Vulkan por forward de decode | 109 | **1** | 1 | **100% desta métrica** |
| IDs greedy até EOS em `Oi` | Qwen3: 9 · Qwen2.5: 11 | **9 / 11 iguais** | Repetíveis | ✅ Nos dois modelos-alvo |
| Fallback de GEMV para CPU na rodada RX 580 | 0 | **0** | 0 | ✅ Na carga medida |

O cálculo da barra é `(109 − 1) ÷ (109 − 1)`. Isso **não** representa a porcentagem concluída do produto. A cadeia de camadas, RMSNorm final e logits são concluídos em uma submissão/fence por forward nos quatro modelos Qwen2/Qwen3 validados. Veja as medições e limites em [Desempenho](PERFORMANCE_STATUS.md).

## 🔬 O que está comprovado

- **Modelos-alvo:** `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf` e `Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf` geram respostas pela CLI.
- **Sequências greedy observadas:** Qwen3 `81096 0 26525 232 45674 39486 30 26525 232`; Qwen2.5 `42719 1953 0 45674 1133 704 86059 277 24709 73158 30`. Os IDs coincidem com a referência no prompt `Oi` até EOS.
- **Decode Vulkan:** QKV, QK-Norm/RoPE, atenção, projeção O, residual/RMSNorm e MLP das camadas Qwen2/Qwen3 são encadeados em uma submissão por forward; RMSNorm final e projeção de logits agora também rodam na mesma submissão. O hidden state fica no device até os logits. K/V ainda são copiados para a sombra CPU.
- **Fallback:** uma geração Qwen2.5 com limite Vulkan de 1 MiB preservou os 11 IDs greedy até EOS pelo caminho CPU.
- **Build e testes:** Build Release e `ctest` passaram com Vulkan ativo e com o ICD indisponível; fixture sintético compara saída, logits e KV de 36 camadas encadeadas contra CPU e exige uma submissão/fence.
- **Publicação:** a cadeia de profundidade completa está no commit [`a8cc001`](https://github.com/ynix-labs/ynix-ai-engine/commit/a8cc001) da branch `main`.

## 🧭 Próximos marcos

1. Validar geração Qwen3 até EOS por backend e comparar Q/K norm/RoPE, atenção e projeções com a referência. O GEMV Q4_K já explica parte da diferença observada: CPU usa Q8_K nas ativações e Vulkan usa F32; no prefill de 63/84 tokens, a fusão do FFN reduziu waits de 109 para 73 nos modelos de 36 layers.
2. Remover a cópia sombra do KV para a CPU sem perder o fallback híbrido.
3. Levar embedding e RMSNorm de entrada da atenção para a GPU.
4. Otimizar o tile 2D experimental do GEMM Q4_K/Q6_K; tile de 2/4 linhas já existe, mas não superou de forma consistente o tile 1.
5. Exercitar prompts longos, contexto próximo de 4.096 tokens, concorrência e pressão de VRAM.
6. Localizar a divergência numérica por camada e ampliar as comparações de logits com a referência.

## 🗂️ Histórico recente

- `9c4ee99` — funde a camada completa de decode Qwen em uma submissão Vulkan.
- `efff7ab` — funde QKV e atenção causal no decode.
- `51e7f70` — registra e investiga o custo de sincronização Vulkan.

O histórico completo e os critérios de conclusão ficam no [ROADMAP.md](../ROADMAP.md); os números de cada medição estão em [PERFORMANCE_STATUS.md](PERFORMANCE_STATUS.md).
