# 🏗️ Progresso do Ynix AI Engine

[← README](../README.md) · [Roadmap v1.0](../ROADMAP.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Validação numérica](NUMERICAL_VALIDATION.md)

> **Estado do produto:** em desenvolvimento · **v1.0:** não concluída · **próxima meta técnica:** manter a execução entre camadas na GPU.

![Painel visual de progresso: estágios do projeto e redução de esperas Vulkan](assets/progress-dashboard.svg)

## 📍 Etapas do produto

O indicador visual acompanha o estágio de desenvolvimento; não é um percentual global da v1.0. O checklist oficial e os critérios de aceite ficam no [roadmap](../ROADMAP.md).

| Etapa | Situação | Evidência atual | Próxima entrega |
|---|---|---|---|
| **01 · GGUF, memória e tokenizer** | 🟡 **EM ANDAMENTO** | GGUF v2/v3, mapeamento dos pesos e validação estrutural; 69/69 sequências de IDs numa amostra de três tokenizadores. | Cobertura diferencial mais ampla e fechar todos os limites de memória. |
| **02 · Forward, KV cache e geração** | 🟡 **EM ANDAMENTO** | Qwen3 e Qwen2.5 geram pela CLI; IDs greedy de `Oi` coincidem com a referência até EOS. KV incremental ativo. | Resolver diferenças de distribuição dos logits e ampliar prompts, posições, templates e geração longa. |
| **03 · Vulkan RX 580 e modo híbrido** | 🟡 **EM ANDAMENTO** | GEMV, atenção GQA, KV device-local e camada completa fundida. São 37 esperas/forward no caminho com atenção GPU; solicitações curtas usam atenção CPU e chegam a 109. | Manter hidden state no device entre camadas e reduzir a sincronização em ambos os caminhos. |
| **04 · Prefill em lote** | 🟠 **EM VALIDAÇÃO** | Lotes de até 128 tokens; fixture de 130 tokens coincide com execução incremental. O shader agora aceita tiles de até quatro linhas de saída e ativações; fixtures com 5 linhas passam. Os Qwen3 0.6B/1.7B preservaram 64 IDs entre tiles 1/2/4. | Não houve ganho consistente com linhas 2/4; tile 1 permanece padrão. Testar contextos próximos de 4.096 e continuar a otimização do kernel. |
| **05 · Testes, referência e documentação** | 🟡 **EM ANDAMENTO** | Build Release e suíte automatizada passaram; comparadores CPU/GPU e scripts diferenciais estão disponíveis. | Localizar divergências por camada, aumentar cobertura de formatos e publicar medições reproduzíveis. |
| **06 · API e release v1.0** | ⚪ **PENDENTE** | CLI, servidor HTTP e SSE já existem. | Fechar todos os critérios do roadmap e validar instalação, API, streaming e build reproduzível. |

## 📊 Marco de desempenho medido

Esta barra mede **somente a redução das esperas Vulkan no decode com atenção GPU**, ativada quando `prompt_tokens + max_tokens >= 64`. Nesse caminho, a linha de base foi 109 esperas por forward e o build registrado usa 37. Prompts curtos usam atenção CPU e podem registrar 109 no build atual; não estão representados na barra. A meta de engenharia é uma espera no fim do forward completo.

| Indicador | Antes | Atual | Meta | Progresso desta métrica |
|---|---:|---:|---:|---:|
| Esperas Vulkan por forward de decode | 109 | **37** | 1 | **66,7% da redução planejada** |
| IDs greedy até EOS em `Oi` | Qwen3: 9 · Qwen2.5: 11 | **9 / 11 iguais** | Repetíveis | ✅ Nos dois modelos-alvo |
| Fallback de GEMV para CPU na rodada RX 580 | 0 | **0** | 0 | ✅ Na carga medida |

O cálculo da barra é `(109 − 37) ÷ (109 − 1)`. Isso **não** representa a porcentagem concluída do produto. Os 37 waits vêm de uma espera por cada uma das 36 camadas, mais uma para os logits, no caminho longo. A taxa de decode medida não prova aceleração sustentada; veja as medições de cinco rodadas e os limites do protocolo em [Desempenho](PERFORMANCE_STATUS.md).

## 🔬 O que está comprovado

- **Modelos-alvo:** `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf` e `Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf` geram respostas pela CLI.
- **Sequências greedy observadas:** Qwen3 `81096 0 26525 232 45674 39486 30 26525 232`; Qwen2.5 `42719 1953 0 45674 1133 704 86059 277 24709 73158 30`. Os IDs coincidem com a referência no prompt `Oi` até EOS.
- **Decode Vulkan:** QKV, QK-Norm/RoPE, atenção, projeção O, residual/RMSNorm e MLP são encadeados em uma submissão por camada. O resultado final da camada ainda retorna ao host.
- **Fallback:** uma geração Qwen2.5 com limite Vulkan de 1 MiB preservou os 11 IDs greedy até EOS pelo caminho CPU.
- **Build e testes:** Build Release e `ctest` passaram com Vulkan ativo e com o ICD indisponível após a fusão da camada.
- **Publicação:** o marco mais recente está no commit [`9c4ee99`](https://github.com/ynix-labs/ynix-ai-engine/commit/9c4ee991d2ab63f66414f19ea40b2c7df03f2e99) da branch `main`.

## 🧭 Próximos marcos

1. Encadear duas camadas de decode com hidden state residente no device como primeiro marco; validar equivalência e depois ampliar a cadeia até uma espera por forward.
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
