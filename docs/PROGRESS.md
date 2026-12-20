# 🏗️ Progresso do Ynix AI Engine

[← README](../README.md) · [Roadmap v1.0](../ROADMAP.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Validação numérica](NUMERICAL_VALIDATION.md)

> **Estado do produto:** em desenvolvimento · **v1.0:** não concluída · **próxima meta técnica:** validar logits por camada, fallback híbrido e contexto próximo a 4.096 após corrigir a rota MLP dividida.

![Painel visual de progresso: estágios do projeto e redução de esperas Vulkan](assets/progress-dashboard.svg)

## 📍 Etapas do produto

O indicador visual acompanha o estágio de desenvolvimento; não é um percentual global da v1.0. O checklist oficial e os critérios de aceite ficam no [roadmap](../ROADMAP.md).

| Etapa | Situação | Evidência atual | Próxima entrega |
|---|---|---|---|
| **01 · GGUF, memória e tokenizer** | 🟡 **EM ANDAMENTO** | GGUF v2/v3, mapeamento dos pesos e validação estrutural; 69/69 sequências de IDs numa amostra de três tokenizadores. | Cobertura diferencial mais ampla e fechar todos os limites de memória. |
| **02 · Forward, KV cache e geração** | 🟡 **EM ANDAMENTO** | Após o prefill chunked, oito IDs coincidiram com `llama-server` Vulkan no Qwen3 0.6B/1.7B em 512 tokens, Qwen3 4B em 1.024 e 4.000 tokens, e Qwen2.5 Coder em 510 tokens; `Oi` manteve paridade até EOS nos dois alvos. O decode segue em uma fence por forward. | Validar logits por posição, mais tokens até EOS e fallback híbrido sob pressão perto de 4.096. |
| **03 · Vulkan RX 580 e modo híbrido** | 🟡 **EM ANDAMENTO** | Decode Qwen2/Qwen3 usa uma espera/forward; GEMV Q4_K melhorou decode em cinco modelos Q4 (6–29%); Q5_K e Q6_K pareados acrescentaram +30% e +43%; Q8_0 e BF16 têm cobertura parcial. `VK_AMD_shader_info` reportou 36 VGPR, 36 SGPR, 4 KiB LDS e zero scratch no GEMV tile 8×1. Fixture sintético cobre attention+MLP na fronteira 128+1. | Comparar tiles/layouts do GEMV e reduzir esperas do prefill; validar fallback híbrido próximo de 4.096. |
| **04 · Prefill em lote** | 🟠 **EM VALIDAÇÃO** | Tiles separados: decode 8×1 e prefill 16×1 elevaram prefill em 11,1% no Qwen3 4B/512 e 8,0% no Qwen2.5 Coder/531 contra baseline 8×1. O decode Q2.5 mediu −8,0% em blocos sequenciais, sem mudança do shader e sem causalidade isolada. IDs longos coincidiram com referência; `Oi` manteve paridade até EOS nos dois alvos. Em Qwen3 4B/4.000, throughput ainda é 8,4%/22,6% da referência. | Repetir tiles em ordem alternada e medir modelos/quantizações adicionais; reduzir as 1.153 esperas longas e validar fallback próximo de 4.096. |
| **05 · Testes, referência e documentação** | 🟡 **EM ANDAMENTO** | Build Release e CTest passaram com Vulkan ativo e ICD inválido; fixtures cobrem cadeia Vulkan de 36 camadas com uma fence, fronteira de prefill 128+1 e geração diferencial Qwen3 até 4.000 tokens (oito IDs). | Comparar logits/estados após a correção e validar 4.096 tokens sob limites Vulkan. |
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

O lote de prefill Vulkan agora é de 256 tokens. No Qwen3 4B/512 reduziu esperas de 145 para 73, com +2,1% de prefill; no Qwen2.5 Coder/531 reduziu 181 para 109, com +0,6%. Os oito IDs permaneceram estáveis nos dois modelos. CTest passou com Vulkan e sem ICD; a variação ainda pode refletir carga compartilhada do sistema.

Em Qwen3 4B/4.000 tokens, o lote 256 cortou esperas pela metade (1.153→577) e elevou prefill mediano de 11,16 para 12,54 tok/s (+12,4%) em seis rodadas. Decode: 3,56 tok/s; IDs iguais à referência Vulkan. A engine ainda está muito abaixo dos 90% da referência (9,4% prefill, 23,1% decode), com atividade concorrente durante as medições.

Teste de tile 4×1 no Qwen3 4B/512: 18,15 tok/s contra 26,40 no 16×1; rejeitado. Tile 16×1 restaurado e CTest passou com Vulkan e CPU-only.

Teste de tile 8×1: 24,19 tok/s (−8,4% vs. 16×1), também rejeitado. Recursos Vulkan caíram, throughput também; tile 16×1 restaurado e validado.

Tile de duas linhas de saída com token tile 16 mediu 25,20 tok/s, abaixo de 26,40 na configuração de uma linha e com maior uso de VGPR/LDS. Rejeitado; padrão restaurado e CTest passou com Vulkan e CPU-only.

**Meta ativa — Qwen3 0.6B:** comparar apenas Qwen3 0.6B Q4_K_M na Ynix e no llama.cpp Vulkan. Em 512 tokens, Ynix alcança 15,3% da taxa de prefill e 65,0% do decode, com IDs greedy iguais. Em 1.024 tokens, alcança 11,5%/49,0%. Build Release e CTest passam. A análise da rota `mul_mm` indica que a prioridade é um GEMM de prefill que processe vários tokens juntos; workgroup 64 e lote 512, isoladamente, não fecham o gap.

**Experimento Q4_K emparelhado (20/12/2026):** especialização original no shader batelado: decodifica nibbles em pares e reutiliza byte/metadata. No Qwen3 0.6B/512, duas séries por lado alternadas deram 138,24 tok/s contra 135,01 (+2,4%); IDs iguais ao llama.cpp. A 1.024 tokens, 103,47 tok/s, praticamente empate com 103,54 da base. Workgroup 128 e tile de duas linhas perderam (130,85 e 125,94). Mantive 64×1. O ganho curto é modesto; o GEMM de prefill continua pendente.

A variante também passou a comparação exata de oito IDs em 1.024 tokens (`151667 198 32313 11 1077 594 1490 1128`).

**Tiles e reutilização de ativações rejeitados (Qwen3 0.6B/512):** tile de 16 tokens mediu 127,10 tok/s contra 138,24 no tile 8. Duas linhas de saída com ativações diretas no shader: 128,70 tok/s; compartilhadas no LDS: 105,09 tok/s (53 VGPR, 8 KiB LDS); arrays locais por lane, uma linha: 121,48 tok/s (59 VGPR). Voltei para 8 tokens/workgroup 64/uma linha. Build Release e CTest aprovados após a restauração.

**Shuffle de subgroup rejeitado:** no Qwen3 0.6B/512, `subgroupShuffle` para compartilhar escalas Q4_K compilou e rodou no RX 580 (Vulkan 1.1), CTest passou, mas marcou 127,81 tok/s contra 137,16 tok/s na série da base após restauração (−6,8%). Removido; shader principal continua sem dependência de subgroup shuffle.

**Gate numérico reforçado:** o layout Q4_K que juntou dois bytes por lane passou no fixture sintético, mas caiu a 97,62 tok/s e divergiu do llama.cpp no segundo token de um prompt real de 512 tokens. Revertido ao shader validado. Comparação de geração exata passa a ser obrigatória para essa classe de otimização, além do CTest.

**Dois layouts Q4_K por lane rejeitados:** quatro grupos de 16 lanes (dois bytes contíguos por lane) deram 97,62 tok/s e divergiram no segundo token; duas half waves/duas linhas deram 67,66 tok/s. Fixtures sintéticos passaram, mas a geração exata revelou a divergência do primeiro layout. Shader restaurado ao commit `395186c`; Release e CTest passaram.

**Qwen3 0.6B — staging da entrada em VRAM:** copiar o lote de entrada uma vez antes das projeções elevou prefill aquecido em 512 tokens de 137,16 para 143,05 tok/s (+4,3%) e em 1.024 de 103,54 para 106,11 (+2,5%). Decode ficou dentro de variação inconclusiva. IDs se repetiram em seis execuções; zero fallback/atenção CPU. CTest e build Release passaram. O custo adicional medido foi ~4 MiB de alocação device-local; a geração exata pós-alteração foi confirmada em 1.024 tokens, com os mesmos oito IDs do llama.cpp Vulkan. Gap de prefill segue grande frente a ~907/903 tok/s do llama.cpp.

**Redução por subgroup descartada no Qwen3 0.6B:** no RX 580, trocar a árvore compartilhada de quatro barreiras por `subgroupAdd` em 512 tokens mediu 141,62 tok/s contra 140,28 na base; as faixas aquecidas se sobrepõem. Decode também oscilou apesar de usar outro shader. Sem ganho isolável, restaurei a base. Rebuild limpo e CTest passaram.

**Qwen3 0.6B — Q/K em um dispatch combinado, rejeitado:** Q e K Q4_K concatenados cortaram uma série de dispatches por tile, mas ficaram em 138,69 tok/s no prompt de 512 (base 140,28) e 105,00 em 1.024 (base 106,11). Pico device-local subiu ~47 MiB. Oito IDs de 512 tokens coincidiram com llama.cpp Vulkan. Removido; rebuild limpo e CTest passaram. O gargalo dominante permanece dentro do GEMV batelado, não no número de lançamentos Q/K.

**Tile 32 Qwen3 0.6B rejeitado:** em prompt efetivo de 512 tokens, tile 32 marcou 109,57 tok/s contra 139,34 do tile 8 medido logo depois no mesmo `build-gcc` (−21,4%). O shader subiu de 39 para 87 VGPR e de 2 para 8 KiB LDS. Restaurei os parâmetros/SPIR-V 8×1 e CTest passou após rebuild limpo. O próximo trabalho precisa redesenhar a distribuição M/N/K para compartilhar dados, em vez de acumular mais tokens por lane.

**Reutilização de ativações entre linhas Q4_K rejeitada:** movi as leituras de entrada para fora do loop de linhas e medi tile 2/4 no Qwen3 0.6B/512. Tile 1/2/4 marcou 139,34/129,55/120,13 tok/s; os recursos cresceram de 39 VGPR/2 KiB para 65/4 KiB e 81/8 KiB. Revertido ao tile 8×1; build limpo e CTest passaram.
