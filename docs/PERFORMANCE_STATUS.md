# 📈 Desempenho do runtime

[← Índice da documentação](README.md) · [Validação numérica](NUMERICAL_VALIDATION.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md)

Verificação manual do fluxo em 19/12/2026 com `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`, localizado em `%USERPROFILE%\Documents\Models`. O Ynix AI Engine Server estava sendo executado em uma Radeon RX 580 2048SP com o driver 31.0.21927.6001.

Solicitação em `POST /v1/chat/completions`, amostragem greedy, oito tokens de saída e fluxo SSE habilitado:

| Medição | Resultado |
|---|---:|
| Tempo até os cabeçalhos HTTP/SSE | 0,02 s |
| Tempo inicial até o primeiro token | 58,55 s |
| Tempo até o primeiro token após trocar a espera global da fila por uma cerca de submissão | 49,20 s |
| Tempo do primeiro token até o fim, após a alteração | 13,08 s |
| Taxa aproximada de decodificação após a alteração | 0,61 token/s |

O fluxo enviou blocos conforme os tokens eram gerados e terminou com `finish_reason: length` e `[DONE]`. A troca da espera global da fila por uma cerca de submissão reduziu o tempo até o primeiro token em cerca de 16%; a taxa de decodificação mudou pouco.

## Benchmark sustentado em Vulkan e comparação

O comando `Ynix AI Engine.exe benchmark` mantém uma instância do runtime e do modelo carregada, repete a geração greedy determinística, informa tokens por segundo no prefill e no decode e conta chamadas em lote Vulkan, chamadas individuais de GEMV e operações que recorreram à CPU. Na RX 580, três execuções de uma resposta de oito tokens ao prompt `Oi` produziram estas médias sustentadas, sem contar a primeira execução:

| Modelo | Tokens do prompt | Prefill Ynix | Decode Ynix | Chamadas em lote Vulkan | Chamadas GEMV Vulkan | Fallbacks para CPU |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 9 | 5,04 tokens/s | 5,71 tokens/s | 1.152 | 1.168 | 0 |
| Qwen2.5 Coder 3B | 30 | 6,20 tokens/s | 6,99 tokens/s | 2.664 | 2.701 | 0 |

Os mesmos arquivos GGUF foram executados na mesma RX 580 pela CLI local do `llama.cpp` (`-n 8 --temp 0 -st -dev Vulkan0 -ngl all --no-warmup --perf`). A referência informou 20,8 tokens/s para Qwen3 e 24,4 tokens/s para Qwen2.5. Portanto, o decode do Ynix está cerca de 3,6 e 3,5 vezes mais lento, respectivamente. São benchmarks curtos de verificação na GPU, não uma suíte completa; a formatação dos prompts varia entre as CLIs, então as taxas de prefill não são diretamente comparáveis. As repetições do Ynix mantiveram os mesmos IDs greedy e registraram zero fallback de GEMV para CPU, confirmando o uso do backend Vulkan. O comando `benchmark` exclui a construção do modelo dos tempos por execução e desconsidera a primeira execução ao calcular a média sustentada.

**Linha de base anterior ao prefill em lote:** a diferença de desempenho continua sendo um alvo importante. O runtime ainda cruza a fronteira entre CPU e GPU após cada projeção dependente e não tem kernels fundidos para camadas completas do Transformer. O benchmark registra working set, commit e alocações device-local do engine nos dois modelos-alvo. O fallback híbrido foi validado com limites explícitos e pressão concorrente; ainda faltam contextos próximos ao limite configurado e comparações de desempenho com mais execuções.

### Reuso dos fatores trigonométricos do RoPE

O RoPE da CPU agora calcula seno, cosseno e potência uma vez por par rotativo e reutiliza os fatores em todas as cabeças. Antes, o mesmo cálculo era repetido para cada cabeça, apesar de depender somente da posição, dimensão e base. A alteração cobre também o RoPE parcial usado na atenção completa do Qwen3.5. Um teste compara os valores multi-cabeça com a fórmula anterior e exige igualdade exata.

Gerações com cache Vulkan limitado a 1 MiB preservaram os IDs greedy observados antes da alteração: 9 no Huihui Qwen3 e 11 no Qwen2.5 Coder, ambos até EOS. Em uma execução por modelo, o decode passou de 2,59 para 2,64 tokens/s no Qwen3 e de 3,03 para 3,07 no Qwen2.5. A amostra única é curta e a diferença não confirma aceleração mensurável. No Qwen3.5, a geração de oito IDs também foi exercitada após a mudança, sem comparação de tempo antes/depois. Uma medição repetida e perfis de CPU ainda são necessários.

### Lote de projeções no fallback CPU

Quando uma tentativa em lote Vulkan não cobre todas as projeções, o runtime ainda tenta cada tensor que couber na GPU. As projeções restantes que compartilham a mesma entrada agora são distribuídas em uma única passagem paralela da CPU, em vez de iniciar e sincronizar os workers uma vez por tensor. O comando `benchmark` aceita `--gpu-memory-limit-mib` para medir esse modo com um teto de cache reproduzível; definir `VK_ICD_FILENAMES` para um ICD inexistente desativa Vulkan completamente.

Comparei quatro rodadas no mesmo computador, com o mesmo build Release, mesmo prompt e mesmos modelos. A primeira rodada foi excluída da média; antes e depois usaram Vulkan desativado. Os IDs permaneceram idênticos em todas as execuções.

| Modelo | CPU antes | CPU após lote | Variação | IDs iguais por rodada |
|---|---:|---:|---:|---:|
| Huihui Qwen3 4B | 2,69 tokens/s | 2,86 tokens/s | +6,3% | 9, até EOS |
| Qwen2.5 Coder 3B | 3,15 tokens/s | 3,43 tokens/s | +8,9% | 11, até EOS |

O benchmark atual contou 4.554 e 10.373 operações de matvec CPU por geração, respectivamente. Os ganhos são das médias de três rodadas aquecidas e podem variar com carga do sistema; não representam uma aceleração equivalente no caminho Vulkan integral. No modo Vulkan automático, quatro rodadas mantiveram 9/11 IDs repetíveis e mediram 5,33/6,73 tokens/s, valores próximos às amostras anteriores.

### Reuso da ativação Q8_K em lotes CPU

As projeções Q4_K de um mesmo lote recebem a mesma ativação. O fallback CPU agora quantiza essa ativação para Q8_K uma vez e compartilha o resultado imutável entre as projeções, em vez de reconstruir os mesmos blocos para Q, K, V ou para gate/up. O cálculo inteiro de cada produto escalar não mudou. Build Release e `ctest` passaram.

Com Vulkan desativado por `VK_ICD_FILENAMES`, cinco rodadas aquecidas do benchmark, prompt `Oi` e limite de 16 tokens, mediram 2,94 tokens/s de decode no Qwen3 4B e 3,48 no Qwen2.5 Coder. As médias anteriores eram 2,86 e 3,43 tokens/s; a diferença é pequena e não confirma ganho de desempenho. As cinco rodadas repetiram a mesma saída até EOS. A geração direta repetiu estes IDs:

| Modelo | IDs gerados no caminho CPU |
|---|---|
| Huihui Qwen3 4B | `81096 0 26525 232 45674 39486 30 26525 232` |
| Qwen2.5 Coder 3B | `42719 1953 0 45674 1133 704 86059 277 24709 73158 30` |

Os IDs coincidem com as sequências de referência previamente validadas até EOS. A mudança elimina quantizações e armazenamento temporário repetidos; ainda é necessário medir mais repetições sob carga controlada para quantificar seu efeito no tempo total.

### Cache Vulkan limitado e execução híbrida — 19/12/2026

Reduzi artificialmente o limite do cache Vulkan e executei três rodadas por modelo (a primeira foi descartada da média), com prompt `Oi` e limite de 16 tokens. O contador de fallbacks mostra projeções atendidas pela CPU enquanto outras continuam no Vulkan. O engine manteve os mesmos IDs das execuções de referência até EOS.

| Modelo | Limite configurado | Pico device-local do engine | Lotes Vulkan | MLPs fundidos | GEMVs isolados | Fallbacks CPU | Decode aquecido |
|---|---:|---:|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 1.536 MiB | 1.534,8 MiB | 990 | 468 | 522 | 1.080 | 3,40 tokens/s |
| Qwen2.5 Coder 3B | 1.024 MiB | 1.023,9 MiB | 2.009 | 943 | 1.189 | 3.157 | 4,03 tokens/s |

No Qwen3, o modo híbrido gerou `81096 0 26525 232 45674 39486 30 26525 232`; no Qwen2.5, `42719 1953 0 45674 1133 704 86059 277 24709 73158 30`. Cada sequência foi reproduzida nas três rodadas e terminou por EOS. O uso device-local do engine ficou abaixo do teto configurado. Esse teste confirma o fallback com cache limitado, mas não reproduz contenção causada por outros processos da GPU nem pressão de KV cache em contexto longo.

### Pressão concorrente entre runtimes — 19/12/2026

Para testar o orçamento dinâmico do driver, mantive três servidores Ynix com pesos residentes (dois Qwen3 4B e um Qwen2.5 Coder 3B) e iniciei benchmarks dos dois modelos-alvo em paralelo, sem limite manual de cache. Durante a disputa, `vulkan-info` reportou orçamento device-local de 1.509,8 MiB e disponibilidade de 1.507,5 MiB; depois de encerrar os processos de teste, o orçamento voltou a 7.367,8 MiB. Ambos os benchmarks concluíram sem erro e repetiram os IDs greedy até EOS.

| Modelo | Cache Vulkan do processo | Lotes Vulkan | MLPs fundidos | GEMVs isolados | Fallbacks CPU | Decode observado sob disputa |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 1.551,0 MiB | 990 | 486 | 504 | 1.080 | 2,81 tokens/s |
| Qwen2.5 Coder 3B | 1.506,9 MiB | 2.870 | 1.394 | 1.476 | 287 | 5,12 tokens/s |

As sequências foram `81096 0 26525 232 45674 39486 30 26525 232` e `42719 1953 0 45674 1133 704 86059 277 24709 73158 30`, respectivamente. Os contadores confirmam que cada processo combinou trabalho Vulkan e CPU durante a concorrência. As alocações da tabela são apenas as feitas por cada instância do engine; as taxas não são comparáveis aos benchmarks isolados. Depois do teste, os três servidores foram encerrados e nenhum processo servidor permaneceu ativo. `ctest` passou.

### Prefill e crescimento do KV cache com 551 tokens — 19/12/2026

Para ultrapassar a reserva inicial de 64 posições do KV cache, gerei um prompt com 20 registros numerados, usando o texto `Registro N : a equipe valida cada peso quantizado e confere as saídas de tokens antes de iniciar a geração.` O conteúdo do usuário foi tokenizado em 551 IDs em ambos os modelos; depois do template, o runtime percorreu o prompt completo e gerou quatro tokens no Vulkan sem fallback para CPU.

| Modelo | Tokens no conteúdo | Prefill | Decode | Working set máximo | Commit privado máximo | Alocações Vulkan do engine |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 551 | 150,24 s (3,72 tokens/s) | 0,98 s (4,10 tokens/s) | 2.629,3 MiB | 2.788,9 MiB | 2.375,2 MiB |
| Qwen2.5 Coder 3B | 551 | 106,79 s (5,43 tokens/s) | 0,59 s (6,81 tokens/s) | 1.970,8 MiB | 2.050,4 MiB | 1.834,0 MiB |

Os dois prompts passaram várias vezes da reserva inicial do KV cache e chegaram à geração sem erro. Esse resultado valida somente a expansão até cerca de 551 tokens, não o limite de contexto de 4.096 nem os contextos nativos declarados nos GGUF. O prefill sequencial continua lento; a próxima otimização de alto impacto é processar tokens de entrada em lote.

### Omitir logits intermediários no prefill — 19/12/2026

Durante o prefill, o runtime precisa dos logits somente para o último token do prompt. Os passos anteriores ainda executam todas as camadas e atualizam o KV cache, mas agora pulam a normalização final e a projeção do vocabulário, cujo resultado seria descartado. A geração e o decode continuam calculando logits normalmente. Um teste sintético confirma que pular a projeção intermediária não altera os logits do token seguinte.

Repeti uma vez a geração dos mesmos prompts de 551 tokens na RX 580, com oito tokens de saída e zero fallback CPU. As sequências de IDs coincidiram com a linha de base anterior:

| Modelo | IDs gerados | Prefill antes | Prefill após | Diferença de tempo |
|---|---|---:|---:|---:|
| Huihui Qwen3 4B | `28867 3070 16 24 63527 334 54762 5553` | 150,24 s (3,72 tokens/s) | 142,21 s (3,93 tokens/s) | −5,3% |
| Qwen2.5 Coder 3B | `32 96205 91687 18862 36935 10272 25846 384` | 106,79 s (5,43 tokens/s) | 94,67 s (6,13 tokens/s) | −11,3% |

Cada valor é de uma única execução e não confirma, isoladamente, um ganho estável. O resultado mede a economia de uma projeção do vocabulário por token de entrada. O prefill ainda percorre as camadas token a token e relê os pesos; processamento em lote continua sendo o próximo alvo.

### Pico de memória no benchmark — 19/12/2026

O comando `benchmark` agora informa o pico de working set do processo, o pico de memória privada comprometida e o pico de alocações device-local feitas pelo próprio backend Vulkan. Os valores vêm das contagens de memória do Windows e dos tamanhos reais de `VkDeviceMemory` alocados pelo backend, respectivamente.

| Modelo | Working set máximo | Commit privado máximo | Pesos Vulkan residentes | Pico de alocações device-local do engine |
|---|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 2.469,9 MiB | 2.514,9 MiB | 2.375,2 MiB | 2.375,2 MiB |
| Qwen2.5 Coder 3B Q4_K_M | 1.925,9 MiB | 1.978,9 MiB | 1.833,9 MiB | 1.834,0 MiB |

Medições feitas na RX 580 pelo benchmark Release, prompt `Oi`, limite de 16 tokens, três execuções no mesmo processo; a geração encerrou por EOS após 9 IDs no Qwen3 e 11 no Qwen2.5. O pico do working set e do commit é do processo inteiro desde a carga do modelo. O contador Vulkan soma somente alocações device-local feitas por esta instância do engine; não mede uso de outros processos nem toda a ocupação reportada pelo driver. Portanto estes números servem como pico de memória do Ynix, não como leitura da VRAM total disponível/ocupada na placa. As medições de 551 tokens passaram nos dois modelos; contextos próximos ao limite configurado ainda precisam ser medidos.

O backend consulta `VK_EXT_memory_budget` na RX 580 e limita o cache de pesos a 75% do orçamento device-local que resta no momento da inicialização. Antes de carregar cada tensor novo, atualiza o orçamento e recorre à CPU se a margem segura disponível for insuficiente. `vulkan-info` mostra heap, orçamento, uso, disponibilidade e limite efetivo. Na leitura registrada, o driver reportou heap local de 8.192 MiB, orçamento de 7.367,8 MiB e uso de 2,2 MiB; o limite do cache ficou em 5.524,2 MiB. Com esse limite, ambos os GGUF-alvo executaram no Vulkan com zero fallback de GEMV para CPU; o cache residente medido foi 2.375,2 MiB no Qwen3 e 1.833,9 MiB no Qwen2.5. O valor do heap reportado pelo driver não deve ser tratado como capacidade física confirmada da placa; o orçamento dinâmico é o valor usado para a reserva.

Revalidação após a proteção dinâmica, com uma rodada curta de oito tokens por modelo: os IDs greedy foram repetíveis, houve zero fallback de GEMV para CPU e os resultados foram 6,17 tokens/s no Qwen3-4B e 7,88 tokens/s no Qwen2.5-Coder-3B. Working set máximo: 2.468,4/1.925,7 MiB; pico device-local do engine: 2.375,2/1.834,0 MiB, respectivamente. Uma rodada é apenas verificação funcional, não benchmark comparativo de desempenho.

Validação de geração CPU-only com `scripts/compare_reference_generation.ps1 -CpuOnly`: o Qwen3 produziu nove IDs até EOS e coincidiu exatamente com `llama-server`; o Qwen2.5 produziu onze IDs e também coincidiu até EOS. O Qwen3 ainda coincidiu em Vulkan automático. Os tempos de execução medidos em rodadas anteriores permanecem apenas amostras de desempenho; os resultados anteriores que apontavam divergência no terceiro ID foram invalidados porque liam IDs de `completion_probabilities`, que agrega fragmentos UTF-8. O comparador usa agora `response.tokens` para a sequência real.

### Rechecagem na RX 580 — 19/12/2026

Benchmark repetido no build atual, com o comando `benchmark`, prompt `Oi`, limite de oito tokens e três execuções por modelo. A primeira execução foi excluída da média aquecida. Os IDs greedy foram idênticos entre as três rodadas e o runtime registrou zero fallback de GEMV para CPU.

| Modelo | Tokens de prompt | Prefill aquecido | Decode aquecido | Lotes Vulkan | GEMVs Vulkan |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 9 | 4,81 tokens/s | 5,30 tokens/s | 1.152 | 1.168 |
| Qwen2.5 Coder 3B | 30 | 6,06 tokens/s | 6,77 tokens/s | 2.664 | 2.701 |

Esta rechecagem não demonstra ganho frente à medição anterior (5,71 e 6,99 tokens/s de decode). A variação reforça que oito tokens são uma amostra curta; a próxima otimização precisa reduzir as esperas CPU/GPU entre as projeções dependentes e deve ser avaliada com mais tokens e repetições antes de alegar aceleração.

### KV cache da CPU e scratch da atenção — 19/12/2026

O `CpuKvCache` agora reserva inicialmente até 64 tokens por camada e reutiliza um único vetor de scores entre cabeças, camadas e passos. Isso elimina as realocações iniciais dos vetores K/V durante a primeira janela e a alocação de scores a cada chamada de atenção; contextos maiores continuam crescendo sob demanda. A reserva inicial do Qwen3 4B fica em aproximadamente 18,9 MiB para K/V, sem alocar a capacidade máxima do contexto antecipadamente.

Build Release e `ctest` passaram. No benchmark de três rodadas com limite de 32 tokens e prompt `Oi`, o Qwen3 encerrou após 9 IDs por EOS, com decode aquecido de 5,24 tokens/s; o Qwen2.5 encerrou após 11 IDs, com 6,85 tokens/s. Os IDs greedy foram repetíveis e houve zero fallback de GEMV para CPU. Como essa mudança afeta alocações/scratch da CPU e o fluxo medido executa as projeções na GPU, os números não demonstram ganho de velocidade; a melhoria confirmada aqui é reduzir alocações no caminho de atenção da CPU. Os prompts de 551 tokens validaram a expansão acima de 64; ainda faltam testes próximos ao limite de 4.096 tokens e no fallback exclusivamente CPU.

### Varredura do tamanho do grupo Vulkan

Em cinco execuções por configuração (a primeira excluída da média), comparei `local_size_x` 64, 128 e 256 no mesmo shader GEMV e na RX 580. O teste `ctest` passou nas três configurações. A versão de 128 lanes apresentou a maior média nos dois modelos e foi mantida como padrão; as diferenças são pequenas e não conclusivas, portanto não devem ser tratadas como um ganho confirmado.

| Lanes por grupo | Qwen3-4B decode | Qwen2.5-Coder-3B decode |
|---:|---:|---:|
| 64 | 5,43 tokens/s | 6,89 tokens/s |
| 128 (atual) | 5,52 tokens/s | 6,92 tokens/s |
| 256 | 5,47 tokens/s | 6,85 tokens/s |

O resultado aponta que o tamanho do grupo não é o gargalo dominante: o melhor valor ficou cerca de 1% acima de 256 lanes, dentro da variação observada. A fusão do MLP foi implementada depois desta varredura; as sincronizações de atenção e as operações CPU/GPU restantes ainda limitam o decode.

### MLP SwiGLU fundido na GPU

O caminho Vulkan agora executa gate/up, a ativação SwiGLU e down em uma única submissão, usando buffer temporário device-local. O caminho anterior continua como fallback para formatos incompatíveis ou falha de alocação. A comparação corrigida com `response.tokens` confirmou nove IDs do Qwen3 até EOS iguais à referência em Vulkan automático; no Qwen2.5, onze IDs também coincidiram em CPU-only. Não houve fallback de GEMV para CPU nas medições Vulkan anteriores.

Benchmark da mesma RX 580, shader de 128 lanes, prompt `Oi`, oito tokens greedy e cinco execuções por modelo (primeira execução excluída da média):

| Modelo | Decode antes | Decode com MLP fundido | Variação | GEMVs Vulkan antes/depois | MLPs fundidos por execução |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 5,52 tokens/s | 5,73 tokens/s | +3,8% | 1.168 / 880 | 288 |
| Qwen2.5 Coder 3B | 6,92 tokens/s | 7,36 tokens/s | +6,4% | 2.701 / 2.035 | 666 |

O resultado reduz em cerca de 25% as chamadas isoladas de GEMV no benchmark e melhora o decode nos dois modelos. Como a amostra é curta, essa taxa ainda requer confirmação com respostas longas; o MLP fundido não fecha a diferença para a referência Vulkan.

### Fusão com quantizações mistas

O MLP fundido agora aceita quantizações diferentes em gate, up e down, incluindo Q4_K e Q6_K. Isso removeu a restrição que deixava metade das camadas no caminho separado. O fixture sintético Q4_K/Q6_K passou. A comparação corrigida confirmou igualdade dos IDs gerados até EOS no Qwen3 e no Qwen2.5; as notas anteriores de divergência do Qwen3 vinham do alinhamento incorreto de tokens em `completion_probabilities`.

Nova rodada de cinco execuções no mesmo hardware e condições (primeira execução excluída da média):

| Modelo | Decode com fusão de tipo uniforme | Decode com tipos mistos | Variação | MLPs fundidos por rodada | GEMVs isolados |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B | 5,73 tokens/s | 6,05 tokens/s | +5,6% | 576 (antes: 288) | 592 (antes: 880) |
| Qwen2.5 Coder 3B | 7,36 tokens/s | 7,76 tokens/s | +5,4% | 1.332 (antes: 666) | 1.369 (antes: 2.035) |

Em relação ao caminho original sem fusão, o decode medido subiu de 5,52 para 6,05 tokens/s no Qwen3 e de 6,92 para 7,76 no Qwen2.5. A redução próxima de 49% nas chamadas isoladas de GEMV confirma que as projeções SwiGLU dos alvos agora usam a fusão; ainda faltam respostas longas e medição estatística maior.

## Verificação do GEMV Vulkan paralelo

Em 19/12/2026, o shader Q4_K/Q6_K foi alterado de uma invocação serial por linha de saída para uma redução cooperativa com 256 lanes por grupo de trabalho. Após regenerar o SPIR-V embutido, o teste de fixture CPU/Vulkan passou na RX 580. Em seguida, cada GGUF gerou oito tokens greedy para `Oi` pela CLI:

| Modelo | Primeira execução | Repetição | Quatro primeiros IDs |
|---|---:|---:|---|
| Huihui Qwen3 4B | 15,55 s | 7,20 s | `81096 0 26525 232` |
| Qwen2.5 Coder 3B | 15,92 s | 9,43 s | `42719 1953 0 45674` |

Esses tempos incluem a inicialização da CLI, o mapeamento do GGUF, o pré-processamento do prompt e a geração. A repetição também se beneficia do cache de pipeline do driver. São verificações pontuais, não benchmarks controlados, e não podem ser comparadas diretamente com a medição HTTP anterior. Depois do ajuste UTF-8, os dois modelos foram executados novamente; quando o limite de tokens corta um caractere, os bytes finais incompletos são descartados e a resposta não termina com `�`. O desempenho dos dois modelos ainda fica abaixo de runtimes maduros: faltam medições controladas de pré-processamento/decodificação, pico de memória e sequências maiores, além de novas otimizações.

### Benchmark repetido após o prefill seletivo — 19/12/2026

Executei quatro rodadas por modelo com a CLI Release, prompt `Oi`, oito tokens de saída e uma instância do runtime por modelo. A primeira rodada foi excluída da média aquecida. Os IDs greedy foram idênticos entre as quatro execuções e houve zero fallback de GEMV para CPU.

| Modelo | Prefill aquecido | Decode aquecido | Pico working set | Pico device-local do engine |
|---|---:|---:|---:|---:|
| Huihui Qwen3 4B | 5,82 tokens/s | 6,00 tokens/s | 2.473,7 MiB | 2.375,2 MiB |
| Qwen2.5 Coder 3B | 7,37 tokens/s | 7,58 tokens/s | 1.930,2 MiB | 1.834,0 MiB |

O comando foi `benchmark <modelo> Oi 8 4`. A média de prefill aquecida usa três rodadas; as taxas de decode variaram de 5,96 a 6,07 tokens/s no Qwen3 e de 7,51 a 7,72 no Qwen2.5. O resultado é repetível nessa carga curta, mas não mede respostas longas nem confirma a aceleração de prompts extensos. A próxima etapa de desempenho continua sendo prefill em lote e redução das sincronizações entre CPU e GPU.

Cada linha da medição base, anterior ao prefill em lote, registrou por geração 1.152 chamadas Vulkan em lote e 584 GEMVs isolados no Qwen3; no Qwen2.5, 2.664 chamadas em lote e 1.340 GEMVs isolados. Cada caminho Vulkan encerra a submissão esperando uma fence antes de devolver resultados ao host. Isso confirma que a frequência de ida e volta CPU/GPU é um alvo concreto: manter ativações intermediárias no dispositivo e agrupar etapas dependentes continua como trabalho futuro, mesmo com a redução inicial de chamadas no prefill.

### Prefill em lote por camada — validação inicial — 19/12/2026

O prefill de Qwen3 e Qwen2.5 agora calcula as projeções independentes de vários tokens por lote de até 128. O runtime registra os dispatches por token no mesmo command buffer, preserva a ordem causal ao atualizar/consultar o KV cache e espera uma fence por grupo de projeções. O MLP SwiGLU também ganhou caminho fundido que processa vários tokens em uma submissão.

Build Release e `ctest` passaram. Fixtures Vulkan comparam o novo GEMV por tokens com chamadas individuais nos tipos quantizados testados; outro fixture compara o MLP fundido com o resultado CPU para três tokens. No fixture de runtime, os logits do último token em prefill coincidem exatamente com a execução incremental para Qwen2 e Qwen3.

Adicionei um fixture de 130 tokens para atravessar o limite do lote (128 + 2). Os logits finais coincidiram exatamente com 130 chamadas incrementais tanto em Qwen2 quanto em Qwen3; o teste passou com Vulkan e com o backend desabilitado para exercitar o fallback CPU.

Quatro rodadas curtas por modelo repetiram os mesmos IDs greedy e registraram zero fallback de GEMV para CPU. Em cada execução curta, as chamadas em lote/isoladas caíram de 1.152/584 para 612/260 no Qwen3 e de 2.664/1.340 para 612/260 no Qwen2.5. Comparando com as quatro rodadas documentadas na seção anterior:

| Modelo | Prefill aquecido antes → após | Ganho medido | Decode aquecido antes → após |
|---|---:|---:|---:|
| Huihui Qwen3 4B | 5,82 → 6,65 tokens/s | +14,3% | 6,00 → 6,14 tokens/s |
| Qwen2.5 Coder 3B | 7,37 → 8,75 tokens/s | +18,7% | 7,58 → 7,73 tokens/s |

Também repeti os prompts longos que exercitam a expansão do KV cache. O Qwen3 processou 559 tokens incluindo template em 131,13 s (4,26 tokens/s), ante 142,21 s (3,93 tokens/s) na medição anterior; os oito IDs foram `28867 3070 16 24 63527 334 54762 5553`. O Qwen2.5 processou 580 tokens em 91,81 s (6,32 tokens/s), ante 94,67 s (6,13 tokens/s); os oito IDs foram `32 96205 91687 18862 36935 10272 25846 384`. Ambos tiveram zero fallback CPU e mantiveram as sequências observadas na linha de base.

Nos prompts longos, as chamadas em lote/isoladas foram de 40.752/20.384 para 900/260 no Qwen3 e de 42.264/21.140 para 900/260 no Qwen2.5. Isso reduz em mais de 97% os contadores de operações GPU registrados para essas gerações. O contador não mede sozinho a latência de cada submissão nem inclui o custo do trabalho CPU, então a redução de operações não equivale diretamente à mesma redução no tempo total.

As amostras curtas repetidas sugerem melhora no prefill, e os prompts longos confirmam a execução funcional. O resultado longo ainda é uma execução por modelo; faltam repetição estatística, contextos próximos de 4.096, pressão de memória e uma medição isolada do tempo de fence. A mudança permanece em validação, não é uma declaração de conclusão do critério v1.0.

## 🔗 Navegação

[CLI e benchmark](CLI.md) · [API HTTP](API.md) · [Respostas em fluxo](STREAMING.md) · [Roadmap](../ROADMAP.md) · [Índice](README.md)

### Contadores reais de submissão e fence — 19/12/2026

O backend agora contabiliza submissões de fila Vulkan e esperas bem-sucedidas de fence, separando prefill de decode. Na RX 580, rodei `benchmark <modelo> Oi 8 2` em cada modelo-alvo. A primeira execução carrega os pesos; a segunda usa o cache aquecido:

| Modelo | Prefill aquecido: envios/esperas | Decode: envios/esperas | Passos de decode | Esperas por passo | Uploads de pesos na rodada fria | Decode aquecido |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 109/109 | 763/763 | 7 | 109 | 290 | 6,13 tokens/s |
| Qwen2.5 Coder 3B Q4_K_M | 109/109 | 763/763 | 7 | 109 | 286 | 7,68 tokens/s |

As sequências greedy repetiram nos dois modelos e houve zero fallback CPU. O limite de oito tokens terminou após sete forwards incrementais porque a resposta encerrou por EOS. As 109 esperas por passo mostram que a execução atual ainda aguarda a GPU depois de muitas projeções; o objetivo de uma espera ao fim do forward ainda não foi alcançado. A execução fria inclui submissões para cópia de pesos (contabilizadas separadamente), portanto as taxas sustentadas usam a segunda rodada.

#### Ordem técnica derivada das medições

1. **Decode sem retorno à CPU entre projeções:** manter ativações intermediárias no dispositivo, encadear kernels com barreiras de memória dentro do command buffer e ler logits apenas ao final do forward. A redução deve ser medida em esperas por passo, além de tokens/s.
2. **Ajustar o tile 2D do GEMM quantizado no prefill:** o kernel já processa tiles de tokens × linhas de saída. Agrupar 2 ou 4 linhas reutiliza ativações entre elas, mas os testes atuais não mostram uma aceleração consistente. Medir com contexto longo e ajustar o esquema de redução/ocupação antes de mudar o padrão.
3. **KV cache e atenção causal Vulkan:** alocar K/V no dispositivo e executar RoPE, QK-Norm quando aplicável, softmax e soma ponderada em GPU, evitando cópias host↔device no caminho Q/K/V até O.
4. **Fusão de operações auxiliares:** avaliar `residual + RMSNorm` e RoPE fundidos ou encadeados, preservando barreiras e comparações numéricas.

Esses passos dependem uns dos outros: eliminar a espera após cada projeção requer que o próximo operador consuma os dados no dispositivo; mover apenas a fence sem essa residência não remove a transferência do resultado à CPU. A validação deve continuar comparando logits/IDs com a linha de base, e os quatro itens permanecem em andamento.

### Dimensionamento do tile GEMV no prefill — 19/12/2026

O shader do prefill calcula até oito tokens por grupo de trabalho. Para cada linha da matriz, cada lane decodifica um peso quantizado e o reutiliza nas ativações dos oito tokens; o último tile mascara tokens ausentes. O teste Vulkan usa 17 tokens para cobrir dois tiles e a cauda parcial. A variante atual também aceita tiles de 2 ou 4 linhas de saída, reutilizando cada tile de ativação entre linhas; o padrão continua em uma linha até que as medições confirmem ganho.

Build Release e `ctest` passaram na RX 580, também com o backend Vulkan desabilitado. Os testes comparam os resultados tiled com GEMV individual para F16, F32, Q8_0, Q4_K, Q5_K, Q6_K e os demais tipos escalares aceitos.

Comparei tiles de quatro e oito tokens na mesma RX 580, com o mesmo build Release MinGW e três rodadas aquecidas por processo:

| Modelo | Prefill curto tile 4 → 8 | Prefill longo aquecido tile 4 → 8 | Esperas por geração | Fallback CPU |
|---|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 7,57 → 7,71 tokens/s (+1,9%) | 108,28 → 106,22 s (+1,9%) | sem alteração | 0 |
| Qwen2.5 Coder 3B Q4_K_M | 9,26 → 9,28 tokens/s (+0,2%) | 79,14 → 78,62 s (+0,7%) | sem alteração | 0 |

As rodadas curtas repetiram IDs greedy; respostas e contadores de submissões/esperas foram iguais. O decode não mudou de forma consistente. O ganho de tile 8 sobre tile 4 foi pequeno, mas positivo nos dois prompts longos medidos.

Também experimentei tile 16. Em três rodadas curtas, o prefill caiu de 7,71 para 5,90 tokens/s no Qwen3 e de 9,28 para 6,89 no Qwen2.5 comparado com tile 8. Esse tamanho foi descartado por regressão observada, compatível com pressão de registradores/ocupação. Tile 8 permanece como configuração atual. O shader ainda sincroniza depois de grupos de projeções, e KV cache/atenção continuam na CPU; reduzir esperas no decode e implementar GEMM multidimensional permanecem abertos.

### Agrupamento de uploads frios de pesos — 19/12/2026

Quando Q/K/V ou gate/up/down são usados juntos, a engine agora tenta copiar seus pesos em um só command buffer, se o total couber no staging de 16 MiB. Se o conjunto for maior ou o orçamento não comportar o lote, volta às cópias individuais para preservar o fallback híbrido por tensor.

Na RX 580, prompt `Oi`, oito tokens solicitados, com a mesma configuração Release:

| Modelo | Submissões de upload frias antes → depois | Esperas no prefill frio antes → depois | Esperas no prefill aquecido | Esperas no decode | Fallback CPU |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 290 → 218 (−24,8%) | 399 → 327 (−72) | 109 | 763 | 0 |
| Qwen2.5 Coder 3B Q4_K_M | 286 → 214 (−25,2%) | 395 → 323 (−72) | 109 | 763 | 0 |

As duas execuções repetiram os IDs greedy em cada processo e preservaram as respostas observadas. O número menor decorre da cópia Q/K/V agrupada; os tempos medidos nessa rodada oscilaram e não sustentam uma afirmação de redução de latência. Depois do cache aquecido, as esperas de prefill e decode não mudam. O próximo alvo segue sendo manter ativações/KV no dispositivo para retirar as 109 esperas por passo do decode.

### Upload ligado à projeção Vulkan — 20/12/2026

As cópias frias de pesos em lote agora são registradas no mesmo command buffer da projeção que as consome. Uma barreira de memória transferência→shader garante a visibilidade dos dados; a fence continua no fim da projeção, quando a CPU precisa ler a saída. O teste Vulkan de pesos frios confirma que três pesos F32 são copiados e calculados com uma submissão e uma espera, mantendo os resultados iguais à CPU.

Build Release e `ctest` passaram com Vulkan ativo na RX 580 e com o ICD desativado. Benchmark de duas rodadas, prompt `Oi`, oito tokens solicitados; a primeira rodada é fria e a segunda usa cache aquecido:

| Modelo | Esperas no prefill frio antes → depois | Esperas no prefill aquecido | Esperas no decode | Decode aquecido | Fallback CPU |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 399 → 255 (−144) | 109 | 763 | 6,38 tokens/s | 0 |
| Qwen2.5 Coder 3B Q4_K_M | 395 → 251 (−144) | 109 | 763 | 7,32 tokens/s | 0 |

Os IDs greedy repetiram; a resposta encerrou por EOS após sete forwards incrementais. O contador `Weight uploads` agora inclui submissões mistas que contêm cópias e cálculo. Essa alteração reduz 144 esperas durante a primeira carga, mas não muda a contagem de esperas no cache aquecido nem no decode. Não há evidência de aceleração sustentada; eliminar as 109 esperas por passo exige executar atenção e operadores intermediários na GPU.

### Atenção causal e KV cache na GPU — 20/12/2026

Adicionei um shader Vulkan de atenção causal GQA. Para Qwen2 e Qwen3, o runtime copia os K/V do lote atual para buffers device-local, calcula a atenção causal e executa a projeção O no mesmo command buffer. O prefill usa blocos de até 128 tokens; o decode envia um token por vez. O cache GPU é mantido por camada e reiniciado junto com o KV da CPU. O caminho ainda depende da saída QKV na CPU e da fence para receber a projeção O, então não reduz o número de esperas por passo. Qwen3.5 e contextos acima de 4.096 continuam no caminho CPU.

O teste sintético compara a atenção causal GQA e a projeção contra `CpuKvCache` + `cpu_matvec` em dois lotes (5 e 2 tokens), incluindo o prefixo causal dentro de cada lote. O erro absoluto fica abaixo de `2e-4`; cada lote usa exatamente uma submissão e uma espera. Build Release e `ctest` passaram na RX 580 e com o ICD Vulkan desativado.

A/B na RX 580, mesmo prompt gerado por 20 registros numerados, mesma build Release, oito tokens solicitados. O executável base era uma cópia local do commit `8ebd359`, anterior ao shader de atenção. Os IDs gerados coincidiram integralmente em cada par:

| Modelo | Tokens de prompt (inclui template) | Prefill base → novo | Decode base → novo | IDs greedy (iguais) | Fallback CPU |
|---|---:|---:|---:|---|---:|
| Huihui Qwen3 4B Q4_K_M | 559 | 118,55 s → 82,69 s (−30,2%) | 3,45 → 5,11 tokens/s | `28867 3070 16 24 63527 334 54762 5553` | 0 |
| Qwen2.5 Coder 3B Q4_K_M | 580 | 80,39 s → 70,59 s (−12,2%) | 5,82 → 6,77 tokens/s | `28867 63527 220 16 264 220 17 15` | 0 |

Na medição longa de quatro tokens, o pico de alocações device-local do engine foi 3.568,7 MiB no Qwen3 e 2.170,6 MiB no Qwen2.5, incluindo pesos e KV. A proteção de orçamento recusa a reserva do cache quando não há margem, e o runtime usa o caminho CPU para aquela camada. O conjunto atual cabe na RX 580 de 8 GiB; placas menores, competição por VRAM e alocação sob pressão ainda precisam de teste dedicado. O caminho GPU é selecionado quando a soma de tokens do prompt e do limite de geração alcança 64; abaixo disso, atenção e KV permanecem na CPU para evitar o dispatch e a reserva de cache. No benchmark `Oi` + oito tokens, essa configuração executou 576 tokens de atenção na CPU, zero lotes de atenção GPU e mediu 5,95 tokens/s no decode aquecido, contra 6,38 na linha anterior. A amostra curta não mostra ganho; a aceleração medida é para contexto longo.

Com o orçamento de pesos limitado a 1 MiB, o Qwen2.5 executou a geração de `Oi` até EOS com 11 IDs e sem alocações do KV no device: `GPU attention = 0`, pesos Vulkan residentes `0,0 MiB` e pico device-local `2,5 MiB` (buffers básicos do backend). O prompt tinha 41 tokens e o limite solicitado de 64 ativou a tentativa GPU; o limite de pesos foi detectado antes da reserva do KV, e o runtime concluiu no caminho CPU. Essa verificação cobre fallback forçado pelo cache de pesos, não pressão concorrente real do driver.

O shader de atenção foi ajustado para calcular e guardar cada probabilidade softmax uma vez por consulta, reutilizando-a ao acumular todas as dimensões de V. No Qwen2.5, uma execução do benchmark longo com quatro tokens solicitados processou 580 tokens de prompt a 8,88 tokens/s e decodificou a 7,96 tokens/s; foram 288 lotes de atenção GPU, 20.988 tokens de consulta GPU e zero tokens no caminho CPU. A geração repetiu os IDs greedy dentro da rodada. Como esta amostra não foi alternada contra um build anterior sob as mesmas condições, ela registra o estado medido, sem atribuir um ganho numérico à micro-otimização.

### Reserva do KV cache pelo tamanho da requisição — 20/12/2026

O runtime agora informa ao backend a capacidade necessária para `tokens do prompt + max_tokens`, em vez do contexto máximo do modelo. Buffers K/V são alocados sob demanda por camada; se uma nova geração pedir mais contexto que a anterior, o cache cresce antes do prefill. Crescimento no meio de uma sequência é recusado com fallback CPU para não perder o prefixo existente. O teste Vulkan valida a expansão entre gerações e compara a saída numérica com a atenção CPU.

Na RX 580, uma rodada com prompt `Oi` e limite de 64 tokens terminou por EOS antes do limite em ambos os modelos. O pico device-local medido foi 2.396,4 MiB no Qwen3 (peso residente: 2.375,2 MiB) e 1.843,0 MiB no Qwen2.5 (peso residente: 1.833,9 MiB). O Qwen3 gerou nove IDs e o Qwen2.5, onze; ambos usaram atenção GPU sem tokens de atenção CPU. Em medições anteriores, com o cache reservado para 4.096 posições, os picos foram 3.568,7 MiB e 2.170,6 MiB, respectivamente. A diferença observada foi −32,9% e −15,1%; as execuções tiveram prompts e limites de saída diferentes, então os números indicam a redução de reserva, mas não formam um A/B controlado de latência. A redução de VRAM é coerente com as dimensões GQA de cada modelo.

### QKV e atenção no mesmo submit de decode — 20/12/2026

O decode Qwen2/Qwen3 agora registra as projeções Q/K/V, bias, QK-Norm quando presente, RoPE, cópia K/V para o cache device-local, atenção causal GQA e projeção O no mesmo command buffer Vulkan. As dependências usam barreiras de memória; a única fence desse trecho fica depois da saída O, que ainda é lida pela CPU para residual e MLP. A engine copia K/V já transformados para uma sombra CPU na mesma submissão, permitindo fallback se outra camada não puder continuar na GPU. O prefill mantém o caminho em lote anterior.

O shader novo foi comparado em teste sintético com `cpu_matvec`, `cpu_rms_norm`, `cpu_rope` e `CpuKvCache`, cobrindo dois passos, bias Q/K/V, QK-Norm e atenção causal. Cada passo usou uma submissão e uma espera. Na RX 580, comparei binários Release antes/depois com `Oi`, limite de 64 e um processo por execução:

| Modelo | IDs greedy até EOS | Decode waits antes → depois | Esperas por forward antes → depois | Decode tokens/s antes → depois |
|---|---|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | iguais, 9 IDs | 981 → 657 | 109 → 73 | 5,07 → 5,38 |
| Qwen2.5 Coder 3B Q4_K_M | iguais, 11 IDs | 1.199 → 803 | 109 → 73 | 6,86 → 7,02 |

As esperas caíram em 36 por forward, uma a menos por cada uma das 36 camadas; as esperas de prefill ficaram em 255 (Qwen3) e 251 (Qwen2.5). As taxas de decode são amostras únicas e não demonstram ganho estável de velocidade. Permanecem 73 esperas por forward: uma para o bloco atenção+O em cada camada, uma para o MLP fundido em cada camada e uma para logits. Residual, RMSNorm de entrada e saída, MLP final da camada, além de logits, ainda fazem a engine voltar à CPU. O caminho fundido é usado só para decode Qwen2/Qwen3 quando a requisição prevê pelo menos 64 tokens; prefill, Qwen3.5, contexto fora do limite ou recusa por orçamento usam os caminhos já existentes.

Com `--gpu-memory-limit-mib 1`, o Qwen2.5 recusou o cache de pesos Vulkan, usou o caminho CPU e ainda gerou os mesmos onze IDs até EOS (`42719 1953 0 45674 1133 704 86059 277 24709 73158 30`).

### Camada de decode completa no mesmo submit — 20/12/2026

Ampliei a fusão para incluir, depois da atenção+O, soma residual, RMSNorm de entrada do FFN, gate/up, SiLU, down e a segunda soma residual. Todos os kernels ficam no mesmo command buffer; a fence só ocorre quando o hidden final da camada precisa voltar ao host para iniciar a próxima. O KV cache continua device-local e K/V transformados também são copiados para a sombra CPU no mesmo submit, mantendo fallback coerente. A nova etapa não se aplica ao prefill, Qwen3.5 ou sequências previstas abaixo de 64 tokens.

O teste Vulkan sintético compara a camada completa com os operadores CPU, incluindo QKV, bias, QK-Norm, RoPE, atenção causal, residuals, RMSNorm e SwiGLU; uma chamada usa uma submissão e uma espera. Na RX 580, comparei o binário anterior à fusão QKV (`c094fb6`) com o build atual, `Oi`, limite 64, uma rodada por modelo:

| Modelo | IDs greedy até EOS | Decode waits antes → depois | Esperas/forward antes → depois | Decode tokens/s antes → depois |
|---|---|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | iguais: `81096 0 26525 232 45674 39486 30 26525 232` | 981 → 333 | 109 → 37 | 5,07 → 5,27 |
| Qwen2.5 Coder 3B Q4_K_M | iguais: `42719 1953 0 45674 1133 704 86059 277 24709 73158 30` | 1.199 → 407 | 109 → 37 | 6,86 → 6,93 |

As esperas de prefill ficaram em 255 (Qwen3) e 251 (Qwen2.5). As taxas de decode são amostras únicas e não comprovam aceleração estável. Cada uma das 36 camadas agora espera uma vez pelo hidden final; os logits ainda exigem uma espera adicional. Embedding, RMSNorm antes de QKV e preparação da próxima camada ainda usam o host, portanto o objetivo de uma só fence no forward inteiro não foi atingido. Com `--gpu-memory-limit-mib 1`, o Qwen2.5 voltou ao fallback CPU e repetiu os mesmos onze IDs. Build Release e `ctest` passaram com Vulkan ativo e com ICD indisponível.

### Comparação controlada do tile GEMV 4 vs. 8 — 20/12/2026

Adicionei `YNIX_TOKEN_TILE_WIDTH` (4, 8 ou 16) e uma validação de build que exige que a largura usada pelo C++ corresponda ao SPIR-V embutido. As duas variantes foram compiladas da mesma revisão, com GCC/MinGW Release, e passaram em `ctest` com a RX 580. Rodei quatro processos por variante em ordem alternada, usando o Huihui Qwen3-4B, o mesmo prompt formado por 256 repetições de `teste` e oito tokens greedy de saída. Os contadores Vulkan foram idênticos (504 lotes, 399 esperas no prefill, 259 esperas no decode, zero fallback CPU); os oito IDs gerados também coincidiram entre as variantes.

| Tile | Prefill — média / mediana | Decode — média / mediana | Faixa de prefill | Faixa de decode |
|---|---:|---:|---:|---:|
| 4 tokens | 6,69 / 6,98 tokens/s | 5,40 / 5,57 tokens/s | 5,76–7,06 tokens/s | 4,81–5,65 tokens/s |
| 8 tokens | 6,81 / 6,92 tokens/s | 5,58 / 5,59 tokens/s | 6,18–7,21 tokens/s | 5,49–5,67 tokens/s |

As medianas diferem menos de 1% no prefill e cerca de 0,4% no decode; uma amostra tile 4 sofreu uma queda ampla de velocidade e aumentou a dispersão. Não há evidência de ganho consistente para trocar o padrão. Tile 8 permanece como default. Separadamente, `generate` com prompt de 40 repetições de `teste` produziu os mesmos 64 IDs greedy nos dois tiles. A opção de largura serve para reproduzir comparações e futuros ajustes, não implica que tiles maiores sejam sempre mais rápidos. Os passos para compilar as variantes estão em [requisitos e compilação](REQUIREMENTS.md).

### GEMM de prefill com tiles de linhas de saída — 20/12/2026

Adicionei um segundo pipeline Vulkan exclusivo do prefill. O shader calcula 1, 2 ou 4 linhas de saída por grupo de trabalho, reutilizando o tile de ativações entre linhas. O pipeline de decode permanece compilado para uma linha, evitando que o aumento de memória compartilhada da variante GEMM reduza a ocupação no caminho token a token. Os parâmetros são `YNIX_OUTPUT_ROW_TILE` no CMake e `-OutputRowTile` no gerador; o build falha se o SPIR-V não corresponder à configuração C++.

Os fixtures Vulkan passaram para tiles de 1, 2 e 4 linhas; a matriz sintética agora tem cinco linhas para cobrir a última linha incompleta nos tiles 2/4. Em Qwen3-0.6B e Qwen3-1.7B Q4_K_M, tile 1, 2 e 4 produziram os mesmos 64 IDs greedy para `Oi`. Cada medição de prefill usou três rodadas, descartou a primeira de aquecimento e usou um prompt com 256 repetições de `teste`:

| Modelo | Tile 1 | Tile 2 | Tile 4 |
|---|---:|---:|---:|
| Qwen3 0.6B | 59,54 tokens/s (média de 2 processos) | 60,35 (+1,4%) | 56,37 |
| Qwen3 1.7B | 19,29 tokens/s (média de 2 processos) | 19,52 (+1,2%) | 18,94 |

No prompt dobrado para 512 repetições, tile 2 ficou praticamente igual no 0.6B (54,31 vs. 54,22 tokens/s) e cerca de 1% mais lento no 1.7B (18,48 vs. 18,66). Os resultados não justificam mudar o padrão de uma linha: a pequena vantagem nos prompts menores desapareceu no contexto mais longo, e tile 4 regrediu. Os IDs não mudaram, mas ainda é preciso testar contextos próximos de 4.096 tokens e reduzir o uso de registradores/compartilhada para obter um ganho estável. O recurso fica disponível como opção experimental; não há alegação de aceleração confirmada.

Uma rodada exploratória posterior no Qwen3 4B Q4_K_M usou exatamente 512 tokens de prompt (`teste` repetido), limite de 64 tokens de saída e seis execuções por tile; a primeira ficou separada e as cinco aquecidas foram medidas com o mesmo Release `build-gcc`. Tile 1 deu média/mediana de **21,84/21,85 tok/s**, faixa **21,61–22,11**; tile 2 deu **23,06/23,02**, faixa **22,93–23,24** (+5,6% na média). Decode ficou em 5,81/5,79 tok/s, sem mudança observável. Os IDs repetiram dentro de cada variante. A ordem foi bloco tile 1 seguido de bloco tile 2, sem alternância, portanto a diferença ainda pode incluir mudança de carga do sistema. Não alterei o padrão: falta repetir em ordem alternada e medir Qwen2.5/Qwen3.5, quantizações Q6_K e contextos de 1.024–4.096 antes de aceitar o tile 2 como ganho geral.

### Linha de base no build atualizado — Qwen3 0.6B — 20/12/2026

Depois de atualizar o cache CMake para o caminho atual do repositório, recompilei em Release com MinGW 16.2.0, Vulkan na RX 580 e tiles 8×1. O comando `benchmark` executou três rodadas aquecidas com `Oi` e limite de oito tokens; a primeira rodada ficou separada:

| Rodada | Prefill | Decode | Esperas Vulkan no prefill | Esperas Vulkan no decode |
|---|---:|---:|---:|---:|
| 1, aquecimento | 12,57 tokens/s | 24,14 tokens/s | 93 | 595 |
| 2 | 56,46 tokens/s | 26,54 tokens/s | 85 | 595 |
| 3 | 56,03 tokens/s | 25,70 tokens/s | 85 | 595 |
| Média aquecida | **56,25 tokens/s** | **26,12 tokens/s** | **85** | **595** |

Os oito IDs greedy se repetiram nas três rodadas, sem fallback de matvec para CPU. O decode contabilizou sete forwards de token, portanto as 595 esperas equivalem a 85 por forward nesta carga. Isso é mais que uma espera por camada; o caminho de submissão precisa ser analisado para localizar esse custo antes de priorizar mudanças. Esta é uma linha de base local, não uma comparação equivalente com `llama.cpp`; prompt curto e modelo 0.6B também não representam o Qwen3-4B ou outras arquiteturas. A comparação justa para a meta global está pendente.

Na mesma build e com o mesmo prompt/limite, medi também os dois modelos-alvo. Cada linha mostra a média das rodadas 2 e 3; ambos repetiram os oito IDs greedy e não registraram fallback de matvec CPU:

| Modelo | Prefill | Decode | Esperas Vulkan no prefill | Esperas Vulkan no decode | Working set máximo |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B Q4_K_M | 56,25 tokens/s | 26,12 tokens/s | 85 | 595 | 465,1 MiB |
| Huihui Qwen3 4B Q4_K_M | 8,01 tokens/s | 6,26 tokens/s | 109 | 763 | 2.469,6 MiB |
| Qwen2.5 Coder 3B Q4_K_M | 9,63 tokens/s | 7,93 tokens/s | 109 | 763 | 1.926,9 MiB |

No prompt `Oi`, a política atual mantém a atenção na CPU porque prompt mais saída prevista fica abaixo de 64 tokens; por isso esses números medem GEMV Vulkan com atenção CPU e não representam o caminho de atenção GPU de contexto longo. O decode contabilizou sete forwards. As 763 esperas nos modelos de 36 camadas correspondem a cerca de 109 por forward, e não podem ser interpretadas como apenas uma fence no fim da camada. O contador e o caminho de submissões precisam ser reconciliados antes de usar esperas como proxy de tempo. O contraste de velocidade entre 0.6B e os modelos maiores confirma que tamanho do modelo domina essa carga; as três variantes ainda precisam de comparação com a referência sob o mesmo protocolo.

### Linha de base de decode residente — cinco rodadas aquecidas — 20/12/2026

Para isolar a cadeia Vulkan usada quando o contexto previsto alcança 64 tokens, executei seis rodadas por modelo com o texto de usuário `teste ` repetido 55 vezes e `max_tokens=8`. A primeira rodada foi descartada; as faixas abaixo mostram mínimo–máximo das cinco restantes. Build, GPU e configuração permaneceram iguais (`build-gcc`, Release, MinGW 16.2.0, RX 580, tile 8×1):

| Modelo | Prefill, mediana (faixa) | Decode, mediana (faixa) | Esperas decode | Esperas/forward (7 forwards) | Tokens greedy repetidos |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 8,07 (7,97–8,17) tokens/s | 5,95 (5,85–6,07) tokens/s | 259 | 37 | 8/8 |
| Qwen2.5 Coder 3B Q4_K_M | 6,04 (5,85–6,37) tokens/s | 4,93 (4,81–5,01) tokens/s | 259 | 37 | 8/8 |

O benchmark contou 288 lotes de atenção GPU e zero tokens de atenção CPU em cada modelo. Esta é a linha de base apropriada para a proposta de manter o hidden state entre camadas. Para comparação, no prompt curto `Oi` o caminho de atenção CPU foi selecionado e o contador registrou 109 esperas por forward; não misturar os dois caminhos ao avaliar uma otimização. Ainda falta repetir pelo menos cinco rodadas após a mudança, medir a referência `llama.cpp` com os mesmos IDs de entrada e verificar paridade até EOS. Os IDs completos observados no comando `generate` antes da mudança foram Qwen3 `81096 0 26525 232 45674 39486 30 26525 232` e Qwen2.5 `42719 1953 0 45674 1133 704 86059 277 24709 73158 30`.

### Cadeia Vulkan residente de duas camadas — 20/12/2026

O decode agora grava duas camadas Qwen em um único command buffer. O hidden state da primeira camada permanece em buffers Vulkan e alimenta a segunda; o caminho mantém os pesos no cache, atualiza os dois KV caches e copia K/V para a sombra CPU ao terminar o par. Uma validação inicial exigia `query_width == hidden_width` e impedia o Qwen3 de usar esse caminho; a condição foi removida porque a largura projetada depende do número de cabeças Q e não precisa coincidir com o hidden size.

Na mesma carga longa (`teste ` repetido 55 vezes, oito tokens de saída), o Qwen2.5 Coder mediu mediana de **7,33 tokens/s** de decode (faixa 7,25–7,38) em cinco rodadas aquecidas, ante 4,93 (4,81–5,01) na linha de base anterior. O Qwen3 4B, após a correção da largura Q, mediu **5,61 tokens/s** (5,50–5,66), ante 5,95 (5,85–6,07); a execução ocorreu com carga concorrente no computador, então essa pequena queda não permite concluir regressão nem ganho de velocidade. O contador de esperas caiu de 37 para 19 por forward nos dois modelos. Ambos registraram 288 lotes de atenção GPU, zero tokens de atenção CPU e zero fallback de matvec CPU.

Os oito IDs greedy do Qwen3 no prompt longo coincidiram token a token entre Vulkan e CPU após a correção. O Qwen2.5 também coincidiu antes da correção específica do Qwen3. Os IDs de `Oi` até EOS permanecem iguais às sequências já registradas. `ctest --test-dir build-gcc` passou com Vulkan e com `VK_ICD_FILENAMES` inválido. Um fixture sintético agora compara saída e K/V de duas camadas Vulkan contra execução sequencial CPU e exige uma única submissão/fence. A cadeia reduz sincronizações, mas ainda faz uma fence por par, copia a sombra K/V ao host e mantém um retorno do hidden por par; não cumpre a meta de uma fence por forward. Ainda faltam referências `llama.cpp` equivalentes e repetição controlada sem carga concorrente. A medição do Qwen3 acima é uma nova série de cinco amostras; a medição do Qwen2.5 também teve cinco amostras aquecidas.

### RMSNorm inicial do par executada no Vulkan — 20/12/2026

A normalização do primeiro hidden state de cada par passou para o mesmo command buffer Vulkan. O caller envia o residual sem normalizar; o shader aplica RMSNorm e entrega a ativação diretamente à primeira projeção QKV. O fixture sintético valida essa operação junto com as duas camadas, saída e K/V; a suíte também passou com ICD indisponível. No prompt longo, os IDs greedy de Qwen3 e Qwen2.5 coincidiram entre GPU e CPU depois da mudança. Cinco amostras aquecidas mediram medianas de 5,72 tok/s (5,33–5,73) para Qwen3 e 6,83 tok/s (6,68–6,86) para Qwen2.5. A taxa não demonstra aceleração em relação ao par anterior; os resultados tiveram carga concorrente. O avanço remove uma normalização CPU por par e prepara a execução inteiramente GPU, mas ainda é necessário medir sem concorrência e confirmar que o custo do dispatch foi compensado no caminho completo.

### Cadeia residente de profundidade completa — 20/12/2026

O comando Vulkan agora registra a profundidade completa dos modelos Qwen (até 40 layers) em uma submissão. Cada layer usa descritores próprios; o hidden state circula em buffers Vulkan até o último layer, e a RMSNorm inicial também roda no shader. O fixture sintético executa 36 layers, compara hidden final e K/V de todos os layers com CPU e confirma uma submissão e uma fence. Build Release e `ctest` passaram com Vulkan e ICD inválido.

Com o mesmo prompt longo de 55 repetições de `teste` e oito tokens, as sequências greedy dos Qwen3 0.6B, 1.7B e 4B e Qwen2.5 Coder 3B coincidiram entre Vulkan e CPU. Em cinco rodadas aquecidas, os resultados foram:

| Modelo | Prefill, mediana (faixa) | Decode, mediana (faixa) | Esperas por forward |
|---|---:|---:|---:|
| Qwen3 0.6B Q4_K_M | 67,52 (65,98–68,00) tok/s | 26,40 (25,28–27,33) tok/s | 2 |
| Qwen3 1.7B Q4_K_M | 19,81 (19,73–20,14) tok/s | 12,20 (12,06–12,48) tok/s | 2 |
| Huihui Qwen3 4B Q4_K_M | 7,85 (7,82–7,93) tok/s | 5,62 (5,56–5,70) tok/s | 2 |
| Qwen2.5 Coder 3B Q4_K_M | 9,18 (9,14–9,20) tok/s | 7,33 (7,26–7,42) tok/s | 2 |

As esperas caíram de 37 para duas por forward em todos os quatro modelos. Uma fence concluía a cadeia de layers e copiava a sombra K/V; outra calculava logits após o hidden final voltar ao host. Estas taxas foram medidas com carga concorrente, portanto não estabelecem aceleração comparativa.

### RMSNorm final e logits na submissão Vulkan — 20/12/2026

A RMSNorm final e a projeção do vocabulário agora são gravadas no command buffer da cadeia de layers. O GEMV do vocabulário é repartido em despachos que respeitam os limites Vulkan. O teste sintético de 36 layers compara hidden final, logits e todos os K/V com CPU e exige exatamente uma submissão e uma fence. Build Release e `ctest` passaram.

Verifiquei os quatro modelos com prompt `teste ` repetido 55 vezes, oito tokens e três rodadas. Todos repetiram os IDs greedy nas rodadas, processaram atenção GPU e registraram zero tokens de atenção CPU e zero fallback. Cada decode mediu sete waits para sete forwards, isto é, uma espera por forward. Médias aquecidas (rodadas 2–3): Qwen3 0.6B 65,65 tok/s prefill e 26,63 decode; Qwen3 1.7B 20,42 e 12,20; Qwen3 4B 7,97 e 5,74; Qwen2.5 Coder 3B 9,34 e 7,34. As cargas foram feitas durante atividade concorrente e com apenas duas amostras aquecidas nessa verificação. Depois da fusão, gerei os mesmos oito tokens por GPU e CPU estritamente sem Vulkan em cada modelo: as quatro sequências coincidiram exatamente. O fixture sintético também compara logits completos. As cinco rodadas pós-fusão estão agora registradas para os dois modelos-alvo na seção seguinte; Qwen3 0.6B/1.7B ainda precisam dessa repetição e a comparação de desempenho com `llama.cpp` segue preliminar.

### Repetição pós-fusão e triagem do tile de prefill — 20/12/2026

Repeti seis execuções no build Release atual (tile de tokens 8, uma linha de saída), separei a primeira e calculei a mediana/faixa das cinco aquecidas. Com o prompt de 55 repetições de `teste` e oito tokens de geração, Qwen3 4B mediu prefill **7,92 (7,88–7,99)** e decode **5,66 (5,56–5,76)** tok/s; Qwen2.5 Coder 3B mediu **9,23 (9,18–9,29)** e **7,29 (7,22–7,36)** tok/s. IDs repetidos, zero fallback e uma espera por cada um dos sete forwards nos dois modelos. Os processos ChatGPT estavam ativos durante a rodada; isso limita a comparação com outras sessões.

Uma execução isolada de `llama-cli` da instalação `V:\Dev\llama\bin`, com os mesmos arquivos, texto e oito tokens, reportou 68,6/19,0 tok/s (prompt/geração) no Qwen3 4B e 117,1/26,8 no Qwen2.5 Coder 3B. É somente uma amostra por modelo e os IDs não foram alinhados nessa medição; não prova o cumprimento do alvo de 90%. Ela indica que o prefill é o principal déficit e que o decode também precisa de trabalho. A comparação válida ainda requer rodadas pareadas com carga controlada, mesma sequência de entrada e paridade de IDs até EOS.

Também medi seis execuções por modelo com tile de duas linhas de saída. Medianas aquecidas: Qwen3 4B 8,10 tok/s prefill e 5,63 decode; Qwen2.5 Coder 3B 9,31 e 7,23. Contra tile 1, o prefill subiu cerca de 2,3% e 0,9%, enquanto o decode variou cerca de −0,5% e −0,8%. Como o ganho é pequeno e os testes anteriores em contexto mais longo não mostraram benefício consistente, mantive tile 8×1 como padrão. O build existente foi restaurado à configuração padrão e `ctest` passou com Vulkan ativo e ICD inválido.

### Prefill: atenção, projeção O e MLP em uma submissão — 20/12/2026

O caminho batelado de prefill agora pode executar atenção causal, projeção O, soma residual, RMSNorm, gate/up, SiLU, down e a soma residual do FFN dentro da mesma submissão Vulkan. O GEMV de QKV continua numa submissão anterior; normalização Q/K e RoPE ainda passam pela CPU entre QKV e atenção. A fusão elimina a submissão separada do FFN. Entradas maiores são divididas em blocos de 128, com fallback CPU quando pesos, formato ou memória não permitem a execução Vulkan.

O fixture sintético de três tokens compara a saída completa com CPU dentro da tolerância `5e-4` e exige uma submissão e uma fence. Build Release e `ctest` passaram com Vulkan ativo e com `VK_ICD_FILENAMES` inválido. No prompt de 55 repetições de `teste` (63 tokens no Qwen3 e 84 no Qwen2.5) e oito tokens de saída, seis execuções por modelo, primeira descartada:

| Modelo | Prefill mediana (faixa) | Decode mediana (faixa) | Esperas no prefill | CPU atenção / fallback |
|---|---:|---:|---:|---:|
| Qwen3 0.6B Q4_K_M | 133,35 (126,84–135,15) tok/s | 24,46 (23,80–25,24) tok/s | 57 | 0 / 0 |
| Qwen3 1.7B Q4_K_M | 52,15 (52,02–52,78) tok/s | 11,91 (11,72–12,17) tok/s | 57 | 0 / 0 |
| Huihui Qwen3 4B Q4_K_M | 21,64 (21,59–21,76) tok/s | 5,78 (5,76–5,80) tok/s | 73 | 0 / 0 |
| Qwen2.5 Coder 3B Q4_K_M | 28,89 (28,53–29,04) tok/s | 7,30 (7,25–7,38) tok/s | 73 | 0 / 0 |

Os IDs greedy se repetiram nas seis execuções. Nos dois modelos de 36 layers, as esperas do prefill caíram de 109 para 73; nos Qwen3 de 28 layers, de 85 para 57. A mediana do prefill aumentou 2,7× no Qwen3 4B e 3,1× no Qwen2.5 Coder contra a série de seis rodadas tile 8×1 anterior; os ganhos nos Qwen3 0.6B/1.7B foram aproximadamente 2,0×/2,6× contra duas amostras aquecidas anteriores. A carga do computador não foi isolada.

Após a mudança, os oito IDs iniciais do prompt longo coincidiram entre GPU e CPU estritamente sem Vulkan nos dois modelos-alvo. Um teste posterior de 64 tokens no Huihui Qwen3 4B coincidiu nos primeiros 18 IDs e divergiu no 19º; isso revela que a coincidência curta não comprova paridade em geração longa. A rodada longa não foi feita ainda para o Qwen2.5 Coder. O limite Vulkan de cache de 1 MiB preservou os oito IDs iniciais. Uma entrada de 129 tokens atravessou dois blocos no Qwen3 4B, concluiu sem tokens de atenção CPU nem fallback e usou o caminho fundido nos dois blocos. Os contextos 512, 1.024 e próximos de 4.096 tokens continuam sem benchmark pós-mudança. O QKV e o RoPE ainda passam pelo host, e a taxa continua abaixo da referência preliminar `llama-cli`; a meta de 90% permanece aberta. A divergência longa precisa ser localizada em logits/estados por camada antes de considerar a validação de precisão concluída.

### Diagnóstico incremental de ativações por camada — 20/12/2026

`dump-logits-raw --incremental --layer-trace <arquivo>` agora processa o texto do prompt em lote e cada ID do sufixo pelo forward incremental de decode. O arquivo de trace contém os hidden states F32 após cada layer do último token, precedidos por versão, número de layers e largura. O comparador `scripts/compare_gpu_cpu_logits.ps1 -Incremental -LayerTrace` mede RMSE e erro absoluto por layer. A captura é opcional; o caminho normal não faz cópias de ativação adicionais.

Usei o prompt ChatML de 55 repetições de `teste`, Vulkan automático contra execução com ICD inválido (CPU-only), contexto 128 e o prefixo real de geração de cada modelo. Huihui Qwen3 4B: após os 18 IDs compartilhados, o próximo token diverge (GPU `7497`, CPU `311`); RMSE dos logits `0,1470823`, erro máximo `0,8221216`. O RMSE do hidden é `0,0013051` na layer 0 e aumenta até `0,3088365` na layer 35 (erro máximo de `1,6761799`). Qwen2.5 Coder 3B: os 11 IDs gerados coincidem, e ambos selecionam EOS `151645`; ainda assim, RMSE dos logits `0,0724611`, erro máximo `0,3616323`, e RMSE dos hidden `0,00332` na layer 0 e `0,2544159` na layer 35. Isso prova que IDs curtos iguais não demonstram proximidade das distribuições. O trace localiza diferença no resultado completo da layer 0, sem separar as operações.

O build Release e o CTest passaram com Vulkan ativo e ICD inválido. O fixture testa largura e contagem dos traces e garante que a captura não altera os logits. Com captura desativada, seis execuções por modelo (primeira descartada) mediram estas medianas/faixas nas cinco aquecidas: Qwen3 4B, prefill `21,70` (`21,57–21,80`) e decode `5,80` (`5,77–5,88`) tok/s; Qwen2.5 Coder 3B, prefill `29,00` (`28,93–29,46`) e decode `7,41` (`7,37–7,53`) tok/s. IDs repetidos entre rodadas, atenção CPU zero e fallback de matvec zero. As medições anteriores eram 21,58/5,76 e 29,08/7,41, dentro da variação observada; não há regressão clara. A carga concorrente não foi isolada. A amostra preliminar de `llama-cli` permanece muito acima; a meta de 90% continua pendente.

#### Primeira operação divergente e referência por backend

`diagnose-first-layer-qkv <modelo> <token_id>` compara Q/K/V com a mesma ativação, obtida do embedding do token e RMSNorm CPU. No Huihui Qwen3 4B, Q/K são Q4_K: RMSE Vulkan/CPU `0,0005633`/`0,0005773`; V é Q6_K e RMSE `0,000000033`. No Qwen2.5 Coder, Q/K Q4_K dão RMSE `0,0059365`/`0,0089662`, enquanto V Q6_K dá `0,000000247`. A implementação CPU quantiza ativações Q4_K para Q8_K; o shader Vulkan usa ativações F32. Isso identifica uma diferença numérica real no primeiro GEMV Q/K quando a entrada é idêntica. Não implica, por si só, que uma das rotas esteja errada.

Conferi cada rota contra o `llama.cpp` local usando o mesmo ChatML, modelo, hardware RX 580 e modo de execução: o Qwen3 4B coincidiu por 24 tokens tanto em CPU-only quanto em Vulkan. As referências de CPU e Vulkan também divergem no token 19 entre si. O Qwen2.5 Coder coincidiu em ambos os backends até EOS `151645`. Portanto, o teste anterior GPU/CPU detecta diferenças entre os contratos numéricos dos backends; não deve ser interpretado isoladamente como falha de paridade com `llama.cpp`. Ainda faltam geração até EOS no Qwen3 e sequências/contextos longos. Essas comparações validam IDs nos prefixos testados, não as distribuições completas.

### Repetição do benchmark com processos ChatGPT ativos — 20/12/2026

Repeti seis rodadas por modelo no mesmo build Release `build-gcc`, com o mesmo prompt (`teste ` repetido 55 vezes) e oito tokens de saída. Descartei a primeira rodada. Havia vários processos ChatGPT ativos no computador; esta é uma amostra sob essa carga, não uma comparação isolada de hardware.

| Modelo | Prefill médio (faixa) | Decode médio (faixa) | Prefill waits | Decode waits / forwards | IDs nas rodadas |
|---|---:|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 21,64 (21,52–21,78) tok/s | 5,80 (5,76–5,89) tok/s | 73 | 7 / 7 | 8/8 repetidos |
| Qwen2.5 Coder 3B Q4_K_M | 28,80 (28,63–29,01) tok/s | 7,45 (7,39–7,54) tok/s | 73 | 7 / 7 | 8/8 repetidos |

As cinco rodadas aquecidas variaram pouco nesta amostra, e cada forward de decode usou uma espera Vulkan. A primeira rodada demorou mais por incluir carregamento e aquecimento. As taxas ficaram próximas da série anterior; a presença dos processos ChatGPT, sem medir o uso instantâneo de CPU/GPU de cada processo, não permite atribuir causalmente diferenças à carga concorrente. Os oito tokens repetidos não substituem a validação greedy até EOS, registrada separadamente.

### Prefill QKV fundido por layer — 20/12/2026

O caminho Qwen2/Qwen3 agora submete QKV em lote, Q/K norm, RoPE, atenção causal, projeção O e MLP no mesmo command buffer por layer, em blocos de até 128 tokens. O fixture de três tokens compara saída e K/V com CPU e exige uma submissão/fence. Build Release e `ctest` passaram com Vulkan ativo e `VK_ICD_FILENAMES` inválido.

No prompt de 55 repetições de `teste` (63 tokens Qwen3; 84 Qwen2.5), seis execuções por modelo e primeira descartada, as cinco aquecidas mediram:

| Modelo | Prefill mediana (faixa) | Decode mediana (faixa) | Esperas prefill | CPU atenção / fallback |
|---|---:|---:|---:|---:|
| Huihui Qwen3 4B Q4_K_M | 28,84 (28,22–29,14) tok/s | 5,63 (5,61–5,65) tok/s | 37 | 0 / 0 |
| Qwen2.5 Coder 3B Q4_K_M | 37,97 (37,83–38,23) tok/s | 7,18 (7,08–7,21) tok/s | 37 | 0 / 0 |

As medianas anteriores de prefill eram 21,70 e 29,00 tok/s, com 73 esperas; os ganhos observados foram 33% e 31%. O decode atual ficou abaixo das séries anteriores (5,80 e 7,41 tok/s), mas havia carga concorrente e o uso instantâneo de CPU/GPU não foi controlado, então não é possível atribuir a diferença ao código. O Qwen3 coincidiu com `llama.cpp` Vulkan por 128 IDs no prompt longo (sem chegar a EOS dentro do limite); o Qwen2.5 coincidiu por 11 IDs e encerrou em EOS `151645`. A validação de Qwen3 até EOS segue pendente.

### Medição atual da `main` após a fusão do prefill — 20/12/2026

Repeti o benchmark no mesmo executável Release `build-gcc`, com prompt de 55 repetições de `teste`, oito tokens de saída e seis rodadas por modelo (a primeira é aquecimento e fica separada). Nas cinco aquecidas, Qwen3 4B mediu prefill mediano de **28,77 (28,36–28,96) tok/s** e decode de **5,64 (5,51–5,67) tok/s**; Qwen2.5 Coder 3B mediu **37,97 (37,75–38,13)** e **7,28 (7,17–7,34) tok/s**. O contador mostrou 37 esperas de prefill e uma espera para cada um dos sete forwards de decode; zero tokens de atenção CPU e zero fallback. Os oito IDs repetiram em todas as rodadas.

Havia processos ChatGPT e Codex ativos. Numa amostra separada de três segundos após o benchmark, esses processos acumularam 0,47 segundos de CPU e ocupavam cerca de 1,1 GiB de memória residente combinada. Não medi uso de GPU nem atividade do sistema durante cada rodada; a observação confirma carga concorrente, mas não permite atribuir a ela a diferença de throughput.

### GEMV Q4_K decodifica os dois nibbles do byte em conjunto — 20/12/2026

No caminho de um token, cada lane agora compartilha a leitura do byte Q4_K e dos metadados do bloco para acumular os dois nibbles adjacentes. O caminho batelado de prefill e os GEMVs Q5_K, Q6_K, Q8_0, F16 e BF16 continuam com o shader anterior. O SPIR-V embutido foi regenerado com tile de tokens 8 e tile de linhas 1.

Comparei baseline e variante no mesmo executável Release `build-gcc`, seis rodadas por configuração/modelo, primeira descartada, prompt de 55 repetições de `teste` e oito tokens. As medianas/faixas de decode foram:

| Modelo Q4_K_M | Baseline | Q4 pareado | Variação observada |
|---|---:|---:|---:|
| Qwen3 0.6B | 24,06 (23,68–24,35) | 25,53 (24,92–26,24) tok/s | +6% |
| Qwen3 1.7B | 12,14 (11,80–12,21) | 14,35 (14,28–14,58) tok/s | +18% |
| Huihui Qwen3 4B | 5,81 (5,79–5,86) | 7,08 (6,98–7,11) tok/s | +22% |
| Qwen2.5 Coder 3B | 7,39 (7,39–7,48) | 9,53 (9,51–9,59) tok/s | +29% |
| Huihui Qwen3.5 4B | 4,15 (4,14–4,18) | 5,12 (5,07–5,15) tok/s | +23% |

Uma comparação alternada adicional do Qwen3 4B/Qwen2.5, para reduzir o efeito de carga do sistema, confirmou medianas de 5,82/7,41 tok/s no original e 7,08/9,53 na variante. Os IDs do benchmark repetiram em todas as seis rodadas. O comparador de geração com `llama.cpp` confirmou paridade até EOS para Qwen3 4B (9 IDs, EOS `151645`) e Qwen2.5 Coder (11 IDs, EOS `151645`); Qwen3.5 coincidiu nos primeiros 16 IDs, sem atingir EOS. CTest passou com Vulkan ativo e com ICD inválido; o contador de fallback ficou em zero.

A medida de prefill variou substancialmente entre sessões e não é atribuída a essa alteração, que só muda o ramo de um token. O ganho ainda precisa ser medido em Qwen2 adicional, quantizações Q5_K/Q6_K/Q8_0/F16/BF16, contextos longos e comparação pareada de logits. O alvo de 90% do `llama.cpp` segue distante.

### GEMV Q5_K decodifica os dois nibbles e bits altos em conjunto — 20/12/2026

O ramo de um token agora lê cada byte Q5_K uma vez e combina os dois nibbles com seus bits altos correspondentes, acumulando os dois pesos em cada lane. O teste usou `Qwen_Qwen3-4B-Instruct-2507-Q5_K_M.gguf`, seis rodadas, primeira descartada, mesmo prompt e oito tokens: a mediana/faixa de decode subiu de **5,15 (5,14–5,23)** para **6,69 (6,61–6,79) tok/s**, aproximadamente **30%**. Os IDs repetiram nas seis rodadas, sem fallback CPU; a comparação greedy com `llama.cpp` coincidiu nos sete IDs até EOS `151645`. O CTest passou com Vulkan ativo e ICD inválido. Ainda falta medir Q5_K nos outros modelos e quantizações Q6_K, Q8_0, F16 e BF16.

### GEMV Q6_K decodifica grupos adjacentes em conjunto — 20/12/2026

O caminho de um token pareia grupos Q6_K adjacentes: lê os dois bytes `ql` correspondentes e compartilha o byte `qh` com seus campos de dois bits, escalas assinadas e fator do bloco. No `Qwen_Qwen3-4B-Instruct-2507-Q6_K.gguf`, seis rodadas com a primeira descartada mediram mediana/faixa de decode de **6,09 (6,06–6,20)** tok/s no baseline e **8,73 (8,72–8,77)** tok/s na variante (+43%). IDs repetíveis, zero fallback e comparação greedy coincidente nos sete IDs até EOS `151645`. CTest passou com Vulkan ativo e ICD inválido. O fixture Q6 usa tolerância absoluta `0,002` para a ordem de soma F32 pareada; o maior erro observado foi `0,00122` num resultado de magnitude `3959,87` (erro relativo aproximado `3,1e-7`). Outras arquiteturas, contextos longos e logits alinhados continuam pendentes.

### Cobertura Qwen3 4B Q8_0 — 20/12/2026

No Qwen3 4B Q8_0, sem alteração do kernel Q8, seis rodadas no Release `build-gcc` (primeira descartada) mediram decode mediano de **9,23 (9,16–9,27) tok/s** e prefill de **30,86 (30,73–31,26) tok/s**, com zero fallback CPU e IDs repetidos. `scripts/compare_reference_generation.ps1` confirmou sete IDs greedy iguais e EOS `151645` contra `llama.cpp` Vulkan. Isso comprova a configuração testada, não todos os Q8 nem paridade de logits. O GEMV Q8 continua sem otimização pareada.

### Qwen3 4B BF16 sob pressão de VRAM — 20/12/2026

O GGUF BF16 de 8,05 GB executou com orçamento Vulkan automático e fallback híbrido. Em seis rodadas (primeira descartada), o decode mediano foi **4,06 (4,05–4,07) tok/s** e o prefill **8,23 (8,19–8,26) tok/s**. O benchmark reportou 5.544 MiB device-local, 3.298 fallbacks de GEMV e 560 tokens de atenção CPU por rodada; os IDs repetiram. A comparação com `llama.cpp` CPU coincidiu nos sete IDs de `Oi` até EOS `151645`. Isso valida a recuperação híbrida para esta carga curta, mas a taxa é baixa e contextos longos/pressão variável não foram medidos.

### GEMV F16/BF16 lê pares half em uma palavra — 20/12/2026

Para decode de um token, o shader agora carrega os dois pesos F16/BF16 adjacentes com uma leitura de 32 bits e os multiplica pelas duas ativações correspondentes. O fixture Vulkan usa pesos alternados (1,0 e 0,5) para ambos os tipos, exercitando ordem e extração dos halfs; CTest passou com Vulkan ativo e com ICD inválido.

No Qwen3 4B BF16 de 8,05 GB, sob o orçamento Vulkan automático, seis execuções (primeira descartada) mediram decode mediano de **4,39 (4,38–4,40) tok/s**, contra baseline de **4,06 (4,05–4,07)** (+8%). Prefill ficou em **8,28 (8,27–8,31)** tok/s; a variante manteve 5.544 MiB device-local, 3.298 fallbacks GEMV e 560 tokens de atenção CPU. O comparador CPU confirmou os mesmos sete IDs até EOS `151645`. Não há GGUF F16 local para validar throughput real desse formato; apenas o fixture sintético cobre F16.

### Correção de stride no MLP do prefill dividido — 20/12/2026

O comparador exige igualdade entre os IDs ChatML realmente formatados por `generate` (`--prompt-ids`) e os IDs enviados ao `llama-server`. A divergência que começava ao passar de 128 tokens vinha da rota alternativa de attention+MLP, usada quando `try_qkv_attention_output` não aceita o lote acima de 128. O descritor de entrada de gate/up já começava na metade normalizada de `qkv_workspace`, mas o GEMV usava stride `2 * hidden_width`; a partir do segundo token, lia outra linha normalizada e, em lotes maiores, passava do intervalo do descritor. O stride agora é `hidden_width`.

Um fixture Vulkan de 129 tokens compara attention+projeção O e attention+MLP nos blocos 128+1 com CPU; ambos passam. Contra `llama-server` Vulkan, oito IDs greedy coincidiram após a correção no Qwen3 4B Q4_K_M em prompts de 129, 137, 512, 1.016 e 4.000 tokens, tanto com orçamento automático quanto com limite híbrido de 1.024 MiB no prompt de 129; no Qwen2.5 Coder 3B Q4_K_M, coincidiram em 129 tokens (incluindo o system prompt padrão do modelo). O processo Ynix chegou a cerca de 3,8 GB de memória residente na rodada de 4.000 tokens. Esses são prefixos de oito tokens, não paridade até EOS.

No Qwen3 4B, prompt de 129 tokens, saída de oito tokens, seis execuções com a primeira separada: antes, prefill médio aquecido **25,30 tok/s (25,05–25,70)** e decode **7,46 (7,38–7,52)**; depois, prefill **23,75 (23,51–24,13)** e decode **7,50 (7,45–7,54)**. O prefill variou −6,1% nesta comparação e o decode +0,5%; a carga geral do sistema não foi isolada, então a diferença de prefill não pode ser atribuída ao stride. Build Release e CTest passaram com Vulkan ativo e ICD inválido.

### Revalidação da cadeia Vulkan completa de decode — 20/12/2026

O backend atual encadeia todas as 36 camadas Qwen2/Qwen3, RMSNorm final e projeção de logits em um command buffer. O hidden intermediário permanece em buffers Vulkan; a engine espera a fence uma vez ao final do forward. Isso já está coberto pelo fixture de cadeia de 36 camadas, que compara hidden, logits e K/V com referência CPU e exige exatamente uma submissão e uma espera.

Revalidei o binário Release `build-gcc` na RX 580 com `Oi`, limite de saída 64 (ambas as respostas terminaram por EOS) e três rodadas por modelo. No Qwen3 4B Q4_K_M, os nove forwards de decode fizeram 9 submissões/9 esperas (uma por forward), sem atenção CPU ou fallback GEMV; a taxa aquecida foi 6,87 tok/s (6,80–6,95). No Qwen2.5 Coder 3B Q4_K_M, foram 11/11, também uma por forward e sem atenção CPU ou fallback; a taxa aquecida foi 9,72 tok/s (9,66–9,78). Os IDs se repetiram nas três rodadas em cada modelo. O prefill registrou 37 esperas por execução nessa carga curta; isso não contradiz a redução do decode. O working set de pico foi 2.477,5 MiB e 1.932,9 MiB, respectivamente. CTest passou com Vulkan ativo e com `VK_ICD_FILENAMES` inválido. A primeira rodada foi mantida separada do resumo aquecido.

### QKV+atenção+MLP fundidos em blocos do prefill longo — 20/12/2026

O fast path agora divide prompts maiores que 128 tokens em blocos de até 128 e chama a operação Vulkan que funde QKV, bias, QK-Norm/RoPE, atualização KV, atenção causal, projeção O e FFN. Os resultados e K/V de cada bloco são anexados antes do próximo; se um bloco não puder usar essa rota, o fallback processa o sufixo a partir dos K/V já acumulados. Isso reduz de duas para uma espera por camada e bloco no caminho fundido.

Com seis execuções no Release `build-gcc`, tile 8×1, `max_tokens=64` e a primeira rodada separada, a carga Qwen3 4B de 512 tokens reduziu as esperas de prefill de 289 para 145 e mediu mediana **21,85 → 23,12 tok/s** (faixas 21,61–22,11 → 22,88–23,60; +5,8%). O Qwen2.5 Coder, prompt de 510 tokens, também passou de 289 para 145 esperas; a mediana foi **32,33 → 32,25 tok/s** (faixas 31,86–33,03 → 32,18–32,47), sem ganho mensurável. Decode permaneceu dentro da variação das amostras.

O comparador com `llama-server` Vulkan confirmou oito IDs iguais no Qwen3 em 4.000 tokens (`2132 4977 1075 498 3003 3267 291 264`) e no Qwen2.5 Coder em 510 tokens (`9707 0 1084 5868 1075 498 3003 10636`). Para o prompt Qwen3 de 4.000 tokens, `llama-server` CPU divergiu no segundo ID; esse resultado não é usado como falha do caminho Vulkan porque o mesmo prompt coincide com a referência Vulkan. `Oi` manteve os IDs de ambos os modelos até EOS. Com limite Vulkan de 1 MiB, um benchmark de uma rodada no Qwen3/512 tokens concluiu o prompt e gerou oito tokens pelo fallback CPU (18.684 tokens de atenção CPU, 130.796 fallbacks de GEMV, zero submissões Vulkan); o prefill foi 2,88 tok/s. Isso confirma a recuperação funcional, mas mostra que o fallback sob orçamento severo continua lento. Build Release e CTest passaram com Vulkan ativo e ICD inválido. Os resultados de throughput foram obtidos em blocos de medição separados com atividade do sistema não isolada.

Ampliei a validação para os Qwen3 0.6B e 1.7B. Com prompt efetivo de 512 tokens, seis rodadas (primeira separada), ambos registraram 113 esperas de prefill, atenção CPU zero e fallback zero. Qwen3 0.6B mediu prefill mediano **130,02 (124,02–131,82)** e decode **20,57 (19,91–21,42)** tok/s; Qwen3 1.7B mediu **60,31 (59,46–60,51)** e **12,94 (12,78–13,19)**. Oito IDs coincidiram com `llama-server` Vulkan em cada modelo (`151667 198 32313 11 1077 594 1490 1128` e `151667 198 32313 11 279 1196 702 3897`, respectivamente). No Qwen3 4B com prompt efetivo de 1.024 tokens, seis rodadas mediram prefill mediano **19,83 (19,64–19,96)** e decode **5,58 (5,55–5,63)** tok/s, com 289 esperas de prefill; oito IDs coincidiram com Vulkan (`2132 5868 1075 498 3003 3267 291 264`). O decode de sete forwards usou sete esperas nos três benchmarks.

### Tentativa descartada de parear Q4_K no GEMM de prefill — 20/12/2026

O caminho batelado genérico decodificava cada peso Q4_K separadamente, embora o caminho de um token já use o empacotamento dos nibbles em pares. Testei uma especialização Q4_K que reutiliza os metadados e acumula os dois pesos empacotados por lane. O fixture de GEMV batelado já cobre Q4_K com dois tiles completos e um token de cauda. A compilação Release e CTest passaram com Vulkan ativo e ICD inválido; Qwen3 4B e Qwen2.5 Coder mantiveram as IDs de `Oi` até EOS (`151645`).

No Qwen3 4B, com 512 tokens, a mediana de prefill foi 21,85 tok/s antes e 21,18 depois (−3,1%); decode variou de 5,79 para 6,08. No Qwen2.5 Coder, com 510 tokens, prefill foi 32,33 antes e 30,13 depois (−6,8%); decode variou de 8,42 para 8,07. Cada lado usou cinco amostras aquecidas após uma primeira rodada separada, mas as séries foram executadas em blocos sequenciais e a carga do sistema não foi controlada. Como o decode também variou apesar de a especialização afetar apenas o ramo batelado, esses dados não isolam o efeito do shader. Descartei a alteração e reconstruí `build-gcc` com o SPIR-V original tile 8×1; CTest passou de novo nos modos Vulkan e CPU-only. Repetir com ordem alternada e carga controlada antes de reconsiderar o caminho pareado.

### Prefill longo: amostra isolada de 4.000 tokens — 20/12/2026

Uma execução do Qwen3 4B Q4_K_M com prompt efetivo de 4.000 tokens e oito tokens gerados registrou **11,59 tok/s** de prefill e **3,43 tok/s** de decode, com 1.443 esperas de prefill, zero atenção CPU e zero fallback. O working set atingiu 3.636,9 MiB, o commit privado 4.815,7 MiB e as alocações locais Vulkan da engine 3.514,9 MiB. Como foi uma única execução em sistema compartilhado, esse número documenta custo e funcionamento, mas não é uma medição de throughput comparável às séries aquecidas nem comprova a meta de 90%.

### Comparação pareada de Qwen3 4B em 4.000 tokens — 20/12/2026

No Release `build-gcc` tile 8×1, Qwen3 4B Q4_K_M, prompt `teste` repetido 3.991 vezes, 4.000 tokens efetivos e saída greedy de oito tokens, medi seis execuções Ynix e seis no `llama-server` Vulkan da RX 580. A primeira execução Ynix ficou separada. Nas cinco aquecidas da Ynix, prefill teve mediana **11,16 tok/s (10,76–11,45)** e decode **3,49 (3,39–3,51)**. As cinco do `llama-server`, todas com `cache_n=0`, mediram **132,86 (132,34–135,15)** e **15,41 (15,36–15,43)** tok/s. O prompt efetivo foi 4.000 tokens em ambos; a resposta textual greedy foi a mesma (`It seems like you've pasted a`). A taxa Ynix equivale a **8,4%** do prefill e **22,6%** do decode da referência. As séries foram executadas em blocos, com processos ChatGPT e demais cargas do sistema ativos; não isolam o efeito de carga nem de ordem. A distância é grande o bastante para tornar prioritárias a redução de submissões/fences do prefill longo e a otimização do GEMV batelado. O pico de working set Ynix foi 3.763,3 MiB, commit privado 4.815,6 MiB e alocação device-local 3.514,9 MiB.

### Estatísticas do GEMV quantizado no driver AMD — 20/12/2026

O driver expõe `VK_AMD_shader_info`. A engine consulta estatísticas do pipeline GEMV quantizado no benchmark sem alterar os kernels. No Release tile 8×1, o driver retornou **36 VGPR, 36 SGPR, 4.096 bytes LDS, zero scratch** e workgroup 128×1×1. Isso confirma que esse pipeline não usa memória scratch; a próxima comparação deve medir tiles/layouts e submissões no mesmo protocolo.

### Tile 16×1 no GEMV — experimento rejeitado — 20/12/2026

No Qwen3 4B, prompt efetivo de 512 tokens e oito tokens greedy, seis execuções no Release tile 8×1 (primeira separada) deram prefill aquecido **23,28 tok/s (23,04–23,68)** e decode **6,53 (6,20–6,68)**. O tile 16×1, compilado pelo script e medido no mesmo diretório `build-gcc`, subiu o prefill para **25,18 (24,82–25,40)** (+8,2%), mas baixou decode para **4,89 (4,84–4,97)** (−25,1%). Ambos ficaram em 145 esperas de prefill e repetiram a resposta textual greedy. O profiler reportou 52 VGPR e 8.192 bytes LDS para 16×1, contra 36 VGPR e 4.096 bytes no 8×1; scratch permaneceu zero. Rejeitei o tile global e restaurei 8×1. O resultado sugere testar tile prefill independente do tile decode, com validação de paridade por IDs.

### Tiles separados para prefill e decode — 20/12/2026

Separei `YNIX_TOKEN_TILE_WIDTH` (decode) de `YNIX_PREFILL_TOKEN_TILE_WIDTH` e fiz o gerador GLSL aceitar `-PrefillTokenTileWidth`. O padrão medido fica decode 8×1 e prefill 16×1. No Qwen3 4B/512, seis rodadas (primeira separada) deram prefill aquecido **25,86 tok/s (25,71–26,16)** e decode **6,57 (6,44–6,66)**: +11,1% de prefill contra 8×1, com decode praticamente igual no bloco medido (6,53). Oito IDs foram iguais ao `llama-server` Vulkan (`2132 5868 1075 498 3003 3267 291 264`). No Qwen2.5 Coder, a entrada `teste`×501 produz 531 tokens efetivos. Com seis rodadas em cada configuração e `max_tokens=8`, tile 8×1 mediu prefill **33,79 (33,00–33,99)** e decode **9,63 (9,60–9,74)**; 8×1 decode/16×1 prefill mediu **36,48 (36,25–36,92)** e **8,86 (8,66–9,14)**. O prefill subiu 8,0%; o decode caiu 8,0% nessa ordem de blocos, sem mudança no shader decode, então a causa não está isolada. Os oito IDs do prompt de 531 tokens coincidiram exatamente com a referência (`9707 0 1084 5868 1075 498 3003 10636`). Em ambos os modelos, atenção CPU e fallback ficaram em zero; as esperas foram 145 (Qwen3) e 181 (Qwen2.5), iguais entre tiles. `Oi` manteve as sequências dos dois alvos até EOS. As estatísticas no build separado são 36 VGPR/4 KiB LDS no decode e 52 VGPR/8 KiB no prefill, sem scratch. CTest passou com Vulkan ativo e ICD inválido. As séries foram coletadas em blocos no sistema compartilhado; repetir em ordem alternada e ampliar para Qwen3 0.6B/1.7B, Qwen3.5 e quantizações adicionais.

### Lote de prefill Vulkan de 256 tokens — 20/12/2026

Aumentei o limite dos blocos de prefill de 128 para 256 tokens em GEMV e nos caminhos de atenção/QKV suportados. Fixtures verificam a passagem pelos tokens 256→257 e um prefill sintético de 257 tokens contra forwards incrementais. O fixture sintético de QKV+MLP continua em três tokens, pois expandi-lo para 256 produziu diferença de 0,0048 contra a referência CPU, maior que a tolerância existente; isso não é usado como prova de paridade nesse tamanho. Build Release e CTest passaram com Vulkan ativo e com ICD inválido. No Qwen3 4B Q4_K_M/512 tokens, seis rodadas com a primeira separada registraram 73 esperas de prefill (antes 145); o throughput aquecido foi **26,40 tok/s**, contra **25,86** com lote 128 (+2,1%), e decode foi **6,52 tok/s**. Os oito IDs repetiram em todas as rodadas. No Qwen2.5 Coder 3B Q4_K_M/531 tokens, seis rodadas deram 109 esperas (antes 181), mediana aquecida **36,71 tok/s** contra **36,48** (+0,6%) e decode **9,38 tok/s**. Os oito IDs repetiram (`9707 0 1084 5868 1075 498 3003 10636`), iguais aos previamente comparados com `llama-server` Vulkan nesse prompt. Ambos os benchmarks tiveram zero atenção CPU e zero fallback. Os ganhos são pequenos e foram medidos com atividade de sistema concorrente, inclusive processos ChatGPT; não dá para separar esse efeito da variação normal. Ainda falta medir lote 256 em prompts próximos de 4.096 tokens.

Completei a comparação longa no Qwen3 4B Q4_K_M: prompt efetivo de 4.000 tokens, seis rodadas e primeira separada. O lote 256 registrou **12,54 tok/s** de prefill mediano aquecido (12,51–12,55), ante **11,16** com lote 128 (+12,4%); esperas caíram de 1.153 para 577. Decode mediu **3,56 tok/s** (3,55–3,58) e oito IDs repetiram em todas as execuções, iguais à referência Vulkan já validada (`2132 4977 1075 498 3003 3267 291 264`). Não houve fallback nem atenção CPU. Cada prefill levou cerca de 319 segundos e a carga do sistema estava ativa; isso limita a atribuição causal do throughput. Frente à série pareada anterior de `llama-server` (132,86/15,41 tok/s), esta mediana equivale a 9,4% do prefill e 23,1% do decode, portanto a meta de 90% continua distante.

### Tile de prefill 4×1 — experimento rejeitado — 20/12/2026

No mesmo `build-gcc`, com decode 8×1, lote 256, Qwen3 4B Q4_K_M, prompt efetivo de 512 tokens e seis rodadas, o prefill 4×1 mediu **18,15 tok/s** aquecidos (17,93–18,52), contra **26,40** no 16×1 (+45% para 16×1). Decode foi 6,32 tok/s contra 6,52 na série 16×1; ambos tiveram 73 esperas de prefill e IDs greedy estáveis. O driver informou 28 VGPR/2 KiB LDS para 4×1, contra 52 VGPR/8 KiB para 16×1, sem scratch. Menos uso de registradores/LDS não compensou a menor taxa; rejeitei 4×1. Restaurei o tile 16×1, reconstruí e CTest passou com Vulkan e ICD inválido. O teste ocorreu sob carga concorrente do sistema.

No mesmo protocolo e build, o tile 8×1 mediu **24,19 tok/s** aquecidos (23,89–24,49), contra 26,40 no 16×1 (−8,4%). Decode foi 6,64 tok/s nessa série; os oito IDs foram estáveis. O driver reportou 36 VGPR/4 KiB LDS, contra 52 VGPR/8 KiB no 16×1, sem scratch. O menor tile reduziu recursos, mas também reduziu prefill; mantive 16×1. Build reconstruído na configuração padrão e CTest passou em Vulkan e CPU-only.

Também comparei duas linhas de saída com token tile 16×1 no mesmo prompt de 512 tokens. Tile 2×16 mediu **25,20 tok/s** aquecidos (25,02–25,33), 4,5% abaixo do tile 1×16 (**26,40**). Decode foi 6,52 tok/s; os oito IDs repetiram. O driver indicou 68 VGPR/16 KiB LDS, contra 52 VGPR/8 KiB, sem scratch. Rejeitei a variante de duas linhas, restaurei 1×16 e CTest passou com Vulkan e CPU-only.

### Foco Qwen3 0.6B: comparação com llama.cpp Vulkan — 20/12/2026

O escopo ativo de desempenho passa a ser somente Qwen3 0.6B Q4_K_M no Ynix e no `llama-server` Vulkan da RX 580, com prompt efetivo de 512 tokens e geração greedy de oito IDs. Em cinco rodadas aquecidas, Ynix com GEMV de prefill token tile 8, workgroup 64 e lote 512 mediu mediana **138,50 tok/s** de prefill e **21,24 tok/s** de decode. A referência llama.cpp, com o mesmo prompt e sem reutilização do cache, mediu **906,97 tok/s** e **32,67 tok/s**. Ynix alcança 15,3% do prefill e 65,0% do decode; os oito IDs coincidem exatamente (`151667 198 32313 11 1077 594 1490 1128`). Atenção CPU e fallback foram zero. O grupo 64 reduziu recursos do shader para 36 VGPR e 2 KiB LDS, sem scratch; tile 16 deu 139,49/20,64 tok/s e 52 VGPR/4 KiB LDS, portanto não é ganho claro. Em 1.024 tokens, Ynix ficou em 103,54/15,25 tok/s contra 903,29/31,14 no llama.cpp (11,5%/49,0%), mostrando que o gap de prefill cresce com o contexto.

A leitura da rota Vulkan do llama.cpp aponta o gargalo estrutural: `mul_mm.comp` distribui tiles de M/N/K por workgroup, acumula blocos em memória compartilhada e aplica multiplicação de matrizes; a rota Ynix atual faz GEMV quantizado repetido por token durante o prefill. Reduzir fences não explica uma diferença de 6,5× no prefill. A próxima investigação deve ser um caminho de produto matriz-peso por múltiplos tokens para Q4_K, com paridade numérica e medição no mesmo protocolo. A referência consultada foi [o shader Vulkan mul_mm do llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp); nenhuma implementação foi copiada. Build Release e CTest passaram na configuração atualmente selecionada. A meta de velocidade semelhante ao llama.cpp ainda está distante.

### Q4_K emparelhado no prefill do Qwen3 0.6B — 20/12/2026

Especializei o caminho batelado Q4_K para decodificar os dois nibbles por lane, reutilizando o byte empacotado e carregando escalas/minima em pares. O CTest cobriu os tipos quantizados e passou; a comparação com `llama-server` em 512 tokens manteve exatamente os oito IDs. Duas séries por configuração, alternadas base→candidato→candidato→base, deram médias aquecidas agregadas de **135,01 tok/s** na base e **138,24 tok/s** na variante (+2,4%) para prompt efetivo de 512 tokens. A 1.024 tokens, a variante marcou **103,47 tok/s**, praticamente igual à referência Ynix anterior de **103,54**. Não há ganho demonstrado nesse contexto maior, então a especialização é um ajuste pequeno para prompts de 512 tokens, não a solução do gargalo. Workgroup 128 caiu a 130,85 tok/s e tile de duas linhas a 125,94; ambos rejeitados. Mantive workgroup 64 e uma linha. O driver informa 39 VGPR/2 KiB LDS para o novo GEMV de prefill, sem scratch. A referência externa segue muito acima: cerca de 907 tok/s no llama.cpp para 512 tokens.

A validação de geração da variante em 1.024 tokens também coincidiu exatamente com o llama.cpp nos oito IDs (`151667 198 32313 11 1077 594 1490 1128`).

### Tile de prefill e reutilização de ativações por linha — experimentos rejeitados no Qwen3 0.6B

Com a especialização Q4_K emparelhada como base e o prompt efetivo de 512 tokens, testei tile de 16 tokens/workgroup 64: média aquecida **127,10 tok/s**, abaixo dos **138,24** do tile 8. O tile de duas linhas de saída ficou em **128,70 tok/s** antes da tentativa de compartilhar ativações no LDS. Com as ativações no LDS para evitar registradores por lane, caiu ainda mais para **105,09 tok/s**; o driver reportou 53 VGPR e 8 KiB LDS. Uma variante que guardou arrays locais por lane caiu para **121,48 tok/s** com uma linha e 59 VGPR. Rejeitei essas mudanças e restaurei tile 8, workgroup 64, uma linha, Q4_K emparelhado. O build Release e CTest passaram após a restauração. Esses resultados indicam que compartilhar ativações entre linhas exige um mapeamento de lanes melhor; simplesmente colocar arrays no shader aumenta registradores/LDS e não produz GEMM eficiente.

### Broadcast de metadados Q4_K via subgroup shuffle — experimento rejeitado

No Qwen3 0.6B/512, compilei o GEMV quantizado para Vulkan 1.1/SPIR-V 1.3 e fiz uma lane carregar escalas/minima Q4_K por half wave, distribuindo os valores com `subgroupShuffle`. O pipeline foi criado e executado na RX 580 e o CTest passou. A média aquecida foi **127,81 tok/s**; uma série da base imediatamente após restaurar o shader marcou **137,16 tok/s**. A perda de cerca de 6,8% rejeita a variante. O broadcast reduz leituras redundantes, mas adiciona shuffle e controla menos o conjunto de instruções que o driver AMD gera. Mantive a implementação Q4_K emparelhada sem shuffle, em SPIR-V 1.0, no commit anterior.

### Mapeamento de bytes Q4_K por lane: divergência em geração — 20/12/2026

Testei outro layout para Qwen3 0.6B: cada lane recebeu dois bytes Q4_K contíguos e processou quatro pesos, sem o loop de pares anterior. A média aquecida ficou em **97,62 tok/s**, bem abaixo dos **137,16 tok/s** da implementação restaurada. Mais grave, a comparação com `llama-server` no prompt efetivo de 512 tokens divergiu no segundo ID (Ynix `151667 27554 27554 120280...`; referência `151667 198 32313 11 1077...`) e o texto saiu corrompido. O teste sintético do CTest passou, mas não cobriu esse caso de geração. Rejeitei o layout e restaurei o shader Q4_K emparelhado do commit `395186c`; build Release e CTest passaram após restaurar. Para as próximas variantes, exigir comparação de geração exata com llama.cpp além dos fixtures sintéticos antes de aceitar throughput.

### Q4_K com dois bytes por lane e half wave por saída — novos descartes

Reorganizei as 64 lanes de uma linha em quatro grupos de 16 e dei dois bytes contíguos a cada lane. O fixture sintético passou, mas o prefill caiu para **97,62 tok/s** e a geração real divergiu no segundo ID, portanto a variante foi removida. Também testei duas half waves de 32 lanes calculando duas linhas em paralelo, com quatro bytes Q4_K por lane: o CTest passou, mas o prefill ficou em **67,66 tok/s** e o driver mostrou 61 VGPR/4 KiB LDS. Esses resultados reforçam que distribuir mais valores quantizados por lane reduz o paralelismo útil na RX 580. Restaurei o shader do commit `395186c`; o build Release e CTest passaram novamente.

### Qwen3 0.6B: entrada de prefill residente em VRAM — 20/12/2026

Testei copiar uma vez por lote a entrada do prefill do buffer host-visível para um buffer device-local antes das projeções QKV/MLP. A hipótese é reduzir leituras repetidas da memória host durante os GEMVs. Build Release e CTest passaram antes da medição; o caminho de decode (um token) continua no buffer anterior. Em seis rodadas no Qwen3 0.6B Q4_K_M, com primeira rodada separada, 512 tokens mediu 143,05 tok/s aquecidos contra 137,16 da base recente (+4,3%); decode mediu 21,64 contra 20,96, mas a variação não permite atribuir ganho. Em 1.024 tokens, o prefill foi 106,11 contra 103,54 (+2,5%); decode 15,42 contra 15,25, também sem atribuição segura. IDs greedy repetiram nas seis execuções em cada tamanho; a rota teve zero atenção CPU e zero fallback. O pico device-local da engine foi 510,4 MiB em 512 tokens e 622,4 MiB em 1.024, aumentos de cerca de 4 MiB sobre a série anterior. O ganho de prefill é pequeno e as medições ocorreram com carga concorrente. A referência llama.cpp Vulkan permanece ~907 tok/s em 512 e ~903 em 1.024; ainda é necessário validar a geração exata contra o servidor após esta alteração.

### Redução Q4_K por subgroup no prefill — descartada — 20/12/2026

Na RX 580 (subgroup de 64 lanes com `SUBGROUP_FEATURE_ARITHMETIC_BIT`), compilei uma variante do GEMV de prefill que substituiu a redução compartilhada de 64 valores, com quatro barreiras, por `subgroupAdd` e uma barreira para publicar o resultado. No Qwen3 0.6B/512, seis execuções por variante, com a primeira separada, mediram 141,62 tok/s na variante (140,01–143,15) e 140,28 na base (139,09–141,35). A diferença de 0,96% fica dentro da sobreposição das faixas; decode também oscilou para baixo na variante (20,89 contra 21,41), embora use outro shader. Não há evidência suficiente de ganho, então descartei a alteração. Restaurei o SPIR-V validado, fiz rebuild limpo em `build-gcc` e CTest passou. Próximo foco: reduzir repetição de leitura de pesos e custo do caminho GEMV batelado; a redução em LDS não é gargalo dominante isolado.

### Qwen3 0.6B: consolidar Q/K Q4_K em um GEMV — rejeitado — 20/12/2026

No Qwen3 0.6B, as projeções Q e K de cada camada usam Q4_K, enquanto V usa Q6_K. Testei concatenar os pesos Q/K em um buffer device-local e processar ambos numa só série de dispatches por tile de tokens; V continuou no dispatch próprio. O buffer persistente foi copiado uma vez por camada e reutilizado nas rodadas aquecidas. Com 512 tokens, seis rodadas e a primeira separada, o prefill aquecido foi **138,69 tok/s**, contra **140,28** na base recente. Com 1.024 tokens, foi **105,00**, contra **106,11**. A redução de três para dois dispatches por tile não melhorou throughput; o buffer persistente elevou pico device-local de 510,4 para **557,7 MiB**. Em 512 tokens, os oito IDs coincidiram exatamente com llama.cpp Vulkan (`151667 198 32313 11 1077 594 1490 1128`). Rejeitei a consolidação e restaurei a rota anterior. Build Release limpo e CTest passaram. O resultado aponta que o custo de launch Q/K não domina; o próximo passo precisa aumentar eficiência do kernel quantizado em si ou reduzir o tráfego/reprocessamento de pesos.

### Tile 32×1 para prefill Qwen3 0.6B — rejeitado — 20/12/2026

Ampliei temporariamente o gerador de SPIR-V e a validação CMake para tile de 32 tokens, mantendo workgroup 64 e uma linha de saída. No Qwen3 0.6B Q4_K_M, prompt efetivo de 512 tokens, seis rodadas (primeira separada), tile 32 mediu **109,57 tok/s** aquecidos. Recompilado o tile 8 no mesmo diretório e repetido o protocolo, marcou **139,34 tok/s** (−21,4% para tile 32). O driver reportou 87 VGPR/8 KiB LDS em 32 contra 39 VGPR/2 KiB em 8; decode também oscilou de 20,70 para 20,19, sem alteração no shader decode. IDs repetiram dentro das rodadas, mas não usei isso como prova de paridade externa; o throughput rejeita a variante. Restaurei CMake, gerador e SPIR-V ao tile 8, fiz rebuild Release limpo e CTest passou. O tile maior aumenta a reutilização potencial dos pesos, mas a pressão de registradores e LDS e o custo de manter 32 acumuladores superam essa vantagem nessa implementação. O shader do llama.cpp confirma o uso de tiles M/N/K com pesos e ativações preparados em shared memory; isso aponta para redesenhar o mapeamento, não apenas aumentar o acumulador por linha.

### Reutilizar ativações Q4_K entre linhas de saída — tiles 2/4 rejeitados — 20/12/2026

No shader Q4_K de prefill, movi as leituras das duas ativações de cada byte emparelhado para fora do loop de linhas, permitindo que um workgroup reutilize esses valores em 2 ou 4 linhas de saída. Com Qwen3 0.6B/512, tile 1 (base, seis rodadas, primeira separada) mediu **139,34 tok/s** (137,88–140,25). A variante tile 2 marcou **129,55** (128,75–130,26; −7,0%) e tile 4 **120,13** (119,19–121,46; −13,8%). O driver mostrou 39 VGPR/2 KiB LDS em tile 1, 65/4 KiB em tile 2 e 81/8 KiB em tile 4. A redução de loads de ativações por saída não compensou mais acumuladores e trabalho por lane. IDs repetiram em todas as rodadas, sem serem usados como prova externa da variante. Restaurei o shader/SPIR-V tile 8×1, reconfigurei `build-gcc`, fiz rebuild limpo e CTest passou.
