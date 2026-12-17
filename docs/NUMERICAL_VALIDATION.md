# Validacao numerica de referencia

Este registro acompanha comparacoes reproduziveis do runtime CPU com `llama.cpp` usado apenas como oraculo local de desenvolvimento. A engine nao depende do llama.cpp para executar modelos.

## Ambiente e procedimento

- Modelos GGUF locais em `V:\Dev\local-ai-assistant\models\language`.
- Referencia: `llama-server` local, CPU (`-ngl 0`), greedy (`temperature=0`), sem penalidade de repeticao.
- Prompt do caso Qwen3: `<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n`.
- A sequencia foi comparada pelo endpoint `/completion`, que retorna IDs de tokens e evita transformacoes do endpoint de chat.

## Resultados

| Modelo | Prompt | Ynix IDs | Referencia IDs | Resultado |
| --- | --- | --- | --- | --- |
| Qwen2.5-Coder-3B Instruct Abliterated Q4_K_M | conversa `Oi`, incluindo system default do GGUF | `42719 1953 0 45674` | `42719 1953 0 45674` | 4 IDs greedy iguais; texto `Olá! Como` |
| Qwen3-4B Instruct-2507 Q4_K_M | prompt ChatML literal acima | `81096 0 45674 1133` | `81096 0 26525 232` | primeiros 2 IDs iguais; divergencia a partir do terceiro |

Para o Qwen3, repetir a referencia com uma thread (`llama-server -t 1`) produziu os mesmos IDs `81096 0 26525 232`. Isso descarta a contagem de threads como causa observada neste caso, mas nao identifica a origem da divergencia numerica.

## Logits e metadados

No Qwen2.5, a pontuacao do proximo token no prompt `Oi` foi `token_id=42719` nos dois runtimes. O Ynix reportou logprob `-0.0605567`, enquanto a referencia do endpoint de chat reportou `-0.1391521`. O token greedy coincide, mas a distribuicao ainda nao foi validada. O endpoint de chat da referencia tambem informa 30 tokens de prompt; esse dado, sozinho, nao prova que o vetor de IDs de entrada seja igual ao do Ynix.

Os metadados lidos diretamente dos GGUFs foram:

| Modelo | `rms_norm_eps` | `rope_freq_base` | Bias Q/K/V |
| --- | ---: | ---: | --- |
| Qwen2.5-Coder-3B | `1e-6` | `1e6` | presentes |
| Qwen3-4B Instruct-2507 | `1e-6` | `5e6` | ausentes; QK-Norm presente |

Os valores sao carregados dos metadados GGUF no runtime. A execucao do forward Qwen3 continua incompleta como validacao: coincidencia de dois tokens nao basta para aprovar logits ou a sequencia.

## Proximas verificacoes

1. Expor uma forma de registrar logits por etapa de geracao e comparar o vetor completo, com identificacao exata do prompt tokenizado.
2. Comparar estados intermediarios por camada no Qwen3 para localizar a primeira divergencia.
3. Repetir prompts curtos e longos nos dois Qwen antes de ampliar suporte arquitetural.
4. Depois de fechar esses casos, iniciar a arquitetura `llama` com o `Llama-3.2-1B-Instruct-Q4_K_M` local.
