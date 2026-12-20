# 🏗️ Progresso do Ynix AI Engine

[← README do projeto](../README.md) · [Roadmap v1.0](../ROADMAP.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Validação numérica](NUMERICAL_VALIDATION.md)

## Estado da produção

**Produto:** Ynix AI Engine · **marco ativo:** reduzir sincronizações no decode e avançar para GEMM real no prefill · **release v1.0:** ainda não atingida.

```text
01 GGUF e tokenizer  ━━━  02 Forward e geração  ━━━  03 Vulkan e modo híbrido  ━━━  04 Prefill em lote  ━━━  05 Validação final  ━━━  06 Release v1.0
      em andamento             em andamento                 em andamento              em validação             pendente              pendente
```

As etapas mostram a ordem do trabalho; não representam um percentual agregado. Cada fase só muda para concluída quando seus critérios e evidências correspondentes estiverem fechados no [roadmap](../ROADMAP.md). A v1.0 continua em desenvolvimento.

## Etapas e evidências

| Etapa | Situação | O que já está comprovado | O que falta para fechar |
|---|---|---|---|
| **01 · GGUF, memória e tokenizer** | 🟡 Em andamento | Leitura GGUF v2/v3, mapeamento dos pesos, validação estrutural dos tensores e 69/69 sequências de IDs em uma amostra de tokenizer contra a referência. | Cobertura diferencial integral dos tokenizers reais e validação de todos os limites e casos de memória previstos na aceitação. |
| **02 · Forward, KV cache e geração** | 🟡 Em andamento | Qwen3 e Qwen2.5 geram respostas na CLI; em `Oi`, as sequências greedy conferidas coincidem com a referência até EOS. O KV cache cresce além da reserva inicial. | Resolver diferenças da distribuição completa de logits, validar mais posições e prompts, templates e terminadores, respostas longas e todos os critérios de sampling. |
| **03 · Vulkan RX 580 e híbrido** | 🟡 Em andamento | GEMV Q4_K/Q6_K, projeções agrupadas, MLP SwiGLU fundido, atenção causal GQA e KV cache device-local para Qwen2/Qwen3 foram exercitados na RX 580. No prompt longo, os IDs greedy coincidiram com o build anterior, o prefill caiu 30% no Qwen3 e 12% no Qwen2.5, sem fallback CPU. O KV agora é reservado conforme o prompt e o limite de geração, e pode crescer entre requisições; em `Oi` + limite 64, o pico device-local foi 2.396 MiB no Qwen3 e 1.843 MiB no Qwen2.5. No decode, QKV, bias, QK-Norm/RoPE, atenção e O agora usam uma submissão Vulkan; as esperas caíram de 109 para 73 por forward incremental e os IDs até EOS coincidiram nos dois modelos. Ativações de residual/MLP ainda passam pela CPU. Contextos previstos abaixo de 64 tokens ficam na CPU; com teto de pesos de 1 MiB, o fallback completou a resposta sem reservar KV na GPU. | Reduzir as 73 esperas restantes por forward; manter também ativações entre projeções no dispositivo; validar contextos próximos de 4.096 tokens, pressão prolongada e fallback por orçamento. |
| **04 · Prefill em lote** | 🟡 Em validação | Qwen3 e Qwen2.5 processam prefill em blocos de até 128 tokens. Um prompt sintético de 130 tokens produziu logits finais exatamente iguais ao forward incremental com Vulkan e CPU. A atenção causal em lote agora usa KV device-local; um prompt real de 559/580 tokens preservou os IDs do build anterior nos dois modelos. O shader reutiliza cada peso para até oito tokens; testes comparam todos os tipos suportados com GEMV individual e cobrem 17 tokens. Tile 8 teve ganho pequeno frente ao tile 4 em prompts curtos e longos; tile 16 regrediu e foi descartado. | Repetir a comparação em ordem alternada e com mais repetições, exercitar contextos próximos de 4.096 tokens e observar memória sob pressão. O GEMM geral e os critérios de release continuam abertos. |
| **05 · Testes, referência e documentação** | 🟡 Em andamento | Build Release e `ctest` passaram após os kernels de token em lote; o roadmap e os relatórios registram resultados e limitações. | Ampliar testes automatizados e fechar a validação numérica por camadas, mais contextos e prompts reproduzíveis. |
| **06 · API e release v1.0** | ⬜ Pendente | CLI, servidor HTTP e SSE já existem. | Fechar todos os critérios de aceite do roadmap, validar API e streaming nos modelos-alvo, build reproduzível, benchmarks longos e documentação de entrega. |

## Marco técnico atual: projeções de vários tokens

O prefill aplica cada grupo de projeções independentes de Q/K/V, atenção e MLP a vários tokens por submissão Vulkan. A atenção continua causal: os tokens são inseridos e consultados em ordem no KV cache. O Qwen3.5 permanece no caminho recorrente token a token nesta implementação.

A RX 580 usa dispatches por token registrados juntos no command buffer para limitar a pressão simultânea sobre a GPU. Cada grupo de projeções espera a fence uma vez ao fim da submissão. O tamanho do lote está limitado a 128 tokens para manter buffers de entrada e saída dentro dos limites de armazenamento Vulkan; lotes menores são usados automaticamente no fim do prompt.

Os testes sintéticos comparam as saídas do GEMV de vários tokens com chamadas individuais para Q4_K, Q5_K, Q6_K e Q8_0. Outro teste compara o MLP fundido por lote com a referência CPU em três tokens. O teste de runtime compara prefill e execução incremental em 130 tokens, atravessando o limite de 128 e o lote parcial final; os logits coincidem exatamente nos fixtures Qwen2/Qwen3, tanto com Vulkan quanto com o ICD desabilitado.

## Próximos marcos

1. Manter ativações e residuais entre camadas no device e reduzir as 73 esperas Vulkan atuais por forward até uma fence no fim do forward quando a camada inteira couber na GPU.
2. Retirar a cópia sombra de K/V para a CPU sem perder fallback; manter o cache híbrido coerente quando uma camada não puder executar na GPU.
3. Fundir residual e RMSNorm com QKV/MLP e reduzir as transferências que ainda obrigam o host a esperar a cada camada.
4. Repetir os benchmarks do tile de oito tokens em ordem alternada. Depois, avaliar GEMM tiled geral para Q4_K/Q6_K, registrando que a implementação atual ainda calcula uma linha de saída por grupo de trabalho.
5. Repetir benchmarks de prompts longos, exercitar contextos próximos de 4.096 tokens e continuar a comparação de logits/estados por camada.
6. Atualizar os critérios do [roadmap](../ROADMAP.md) somente quando houver evidência suficiente.

## Histórico recente

- `8634c6a` — omite logits intermediários durante o prefill.
- `6d07364` — registra benchmarks repetidos dos dois modelos-alvo.
- `51e7f70` — documenta o gargalo de sincronização Vulkan.
