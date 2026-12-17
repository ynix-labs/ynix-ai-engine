# Validação numérica de referência

Este registro acompanha comparações do runtime CPU com `llama.cpp`, usado apenas como referência local de desenvolvimento. A engine não depende do llama.cpp para executar modelos.

## Procedimento

- Modelos GGUF locais em `V:\Dev\local-ai-assistant\models\language`.
- Referência: `llama-server` local, CPU (`-ngl 0`), greedy (`temperature=0`), sem penalidade de repetição.
- Para isolar o template, os prompts de geração foram enviados pelo endpoint `/completion` como ChatML literal e as sequências foram comparadas por ID.
- Os metadados `rms_norm_eps` e `rope_freq_base` são lidos diretamente dos GGUFs.

## Resultados

| Modelo | Prompt | IDs Ynix | IDs llama.cpp | Resultado |
| --- | --- | --- | --- | --- |
| Huihui-Qwen3-4B-Instruct-2507-Abliterated Q4_K_M | `Oi`, prompt ChatML literal | `81096 0 26525 232` | `81096 0 26525 232` | 4 IDs greedy iguais; texto `Oi! 😊` |
| Qwen3-4B-Instruct-2507 Q4_K_M | `Oi`, prompt ChatML literal | `81096 0 26525 232` | `81096 0 26525 232` | 4 IDs greedy iguais; texto `Oi! 😊` |
| Qwen2.5-Coder-3B-Instruct-Abliterated Q4_K_M | `Oi`, template do modelo | `42719 1953 0 45674` | `42719 1953 0 45674` | 4 IDs greedy iguais; texto `Olá! Como` |

### Correção do template Qwen3

O extrator de mensagem padrão identificava um trecho de concatenação Jinja (`messages[0].content`) como se fosse texto estático. A CLI acabava avaliando um prompt diferente do endpoint de referência. O extrator agora aceita somente texto literal e ignora essa expressão dinâmica. Um teste automatizado cobre esse caso. Após a correção, a sequência greedy de quatro IDs coincide nos dois arquivos Qwen3 acima.

## Logits e metadados

Os IDs do prompt `Oi` foram comparados antes do score; os vetores de entrada correspondem e têm 9 tokens no Qwen3 e 30 no Qwen2.5. As cinco maiores logprobs são:

| Modelo | ID | Logprob Ynix | Logprob referência |
| --- | ---: | ---: | ---: |
| Huihui Qwen3 | 81096 | `-0.050627` | `-0.034825` |
| Huihui Qwen3 | 42719 | `-3.010954` | `-3.378079` |
| Qwen2.5-Coder | 42719 | `-0.139399` | `-0.139152` |
| Qwen2.5-Coder | 81096 | `-2.354574` | `-2.276786` |
| Qwen2.5-Coder | 9707 | `-3.759442` | `-4.105197` |

## Vulkan

O dispositivo enumerado pelo loader é `AMD Radeon RX 580 2048SP`; o driver informa 8 GiB de memória local. O shader de GEMV Q4_K/Q6_K passou comparação com a referência CPU em fixtures sintéticas (4 linhas, largura 256, tolerância absoluta `5e-4`). Após integrar o kernel, o caminho automático da CLI também gerou quatro IDs iguais à referência nos dois GGUF-alvo. O cache de pesos tem limite configurável; com `--gpu-memory-limit-mib 1`, ambos os modelos geraram o primeiro token pelo fallback CPU e coincidiram com a referência (`81096` no Qwen3 Huihui, `42719` no Qwen2.5 Coder). Isso valida esses casos de fallback, não pressão real de VRAM, desempenho em prompts longos nem o modo híbrido completo.

O antigo valor Qwen2.5 `-0.060557` foi produzido pelo prompt incorreto antes da correção do extrator de template. Com a entrada corrigida, a logprob do token líder fica a cerca de `0.000247` da referência; outros candidatos ainda apresentam diferenças maiores. No Qwen3, a logprob do líder difere cerca de `0.015802`. A comparação numérica permanece aberta até que a distribuição completa, estados intermediários e tolerâncias sejam validados.

| Modelo | `rms_norm_eps` | `rope_freq_base` | Bias Q/K/V |
| --- | ---: | ---: | --- |
| Qwen2.5-Coder-3B | `1e-6` | `1e6` | presentes |
| Qwen3-4B Instruct-2507 | `1e-6` | `5e6` | ausentes; QK-Norm presente |

A igualdade dos IDs gerados em um prompt curto não aprova o forward completo nem substitui a comparação dos logits. O critério de validação numérica permanece aberto.

## Próximas verificações

1. Comparar a distribuição completa do próximo token nos dois Qwen, não somente os cinco maiores candidatos.
2. Registrar logits por etapa de geração e por camada para estabelecer tolerâncias numéricas reproduzíveis.
3. Repetir as comparações dos dois modelos-alvo em prompts curtos e longos, incluindo terminadores e limite de contexto.
4. Só depois de fechar o core Qwen, iniciar a arquitetura `llama` da etapa pós-v1.0.
