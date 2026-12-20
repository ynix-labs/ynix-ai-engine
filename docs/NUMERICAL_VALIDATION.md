# 🧪 Validação numérica de referência

[← Índice da documentação](README.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Desempenho](PERFORMANCE_STATUS.md)

Este registro acompanha comparações do runtime CPU com `llama.cpp`, usado apenas como referência local de desenvolvimento. A engine não depende do llama.cpp para executar modelos.

## Matvec Q4_K na CPU

O caminho CPU de `Q4_K` quantiza cada bloco de 256 ativações para `Q8_K` antes do produto escalar, seguindo o formato intermediário usado pelo [backend CPU do GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/quants.c) e sua [quantização de referência Q8_K](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c). Os demais tipos mantêm o caminho atual. O teste sintético compara esse resultado com os pesos desquantizados e ativações quantizadas, além de manter testes separados para o caminho F32 do Vulkan.

Uma comparação reproduzível de geração revelou um erro no validador: `completion_probabilities` pode agrupar bytes UTF-8 incompletos e não serve sempre para reconstruir a sequência de IDs. No Qwen3, o emoji é produzido pelos tokens `26525 232`, mas a linha de probabilidades aparece associada ao token final `232`. A sequência correta vem de `response.tokens`. Com essa fonte, CPU-only e Vulkan automático geraram os mesmos nove IDs do Qwen3 até EOS. Os resultados anteriores que apontavam divergência após `81096 0` e RMSE `4,12` comparavam posições diferentes e estão invalidados. O comparador de logits agora verifica o alinhamento entre o primeiro ID gerado e a linha de probabilidades e recusa esse caso de agregação UTF-8. A comparação numérica segue aberta para posições alinhadas e estados intermediários.

## Qwen3.5 Claude Opus abliterated

O comparador agora solicita `n_probs` igual ao tamanho do vocabulário do GGUF, em vez de fixar 200.000 entradas. Isso permite comparar também o Qwen3.5, cujo vocabulário tem 248.320 tokens. No modelo `Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated.Q4_K_M.gguf`, com prompt ChatML `Oi` seguido por `<think>`, os 248.320 logprobs foram comparados. O top ID coincidiu (`760`); a diferença da logprob líder foi `0,0173905`, o RMSE total `0,097666` e o erro absoluto máximo `0,479157`. Em geração greedy de oito tokens, os IDs e o texto coincidiram exatamente com a referência. Essa validação é curta, usa cache Vulkan limitado a 1 MiB e não cobre prompts longos.

## Validação do MLP Vulkan fundido

O kernel combinado executa projeções gate/up, SwiGLU e down em uma submissão e permite quantização diferente por matriz. Fixtures Q4_K uniforme e misto Q4_K/Q6_K comparam a saída com os operadores CPU e passam com tolerância absoluta `2e-4`. A comparação corrigida de `response.tokens` confirmou correspondência exata até EOS nos dois modelos-alvo: nove IDs no Qwen3 e onze no Qwen2.5 Coder, em CPU-only. O Qwen3 também coincidiu no caminho Vulkan automático. A fusão não fecha a validação numérica por camada nem substitui a comparação completa dos logits.

## Alinhamento do prompt e correção do MLP após 128 tokens

`compare_reference_generation.ps1` pede à CLI `--prompt-ids` e compara os IDs ChatML efetivamente usados por `generate` com os IDs enviados à referência. O teste diferencial mostrou paridade aos 128 tokens e divergência aos 129. Na rota alternativa do prefill dividido, o descritor de gate/up começava na metade normalizada do buffer, mas o stride ainda contava o par residual+normalizado; o GEMV lia a linha de outro token. Ajustei o stride para uma linha de hidden state.

O fixture Vulkan compara CPU e GPU nos blocos 128+1, tanto em attention+projeção O quanto em attention+MLP, e passou. Com `llama-server` usando Vulkan, os oito IDs greedy coincidiram no Huihui Qwen3 4B Q4_K_M para prompts de 129, 137, 512, 1.016 e 4.000 tokens; no Qwen2.5 Coder 3B Q4_K_M, coincidiram para 129 tokens com o system prompt do template. No Qwen3 Q4 de 129 tokens, o limite híbrido de cache Vulkan de 1.024 MiB também preservou os oito IDs. A rodada de 4.000 tokens terminou com texto e IDs iguais nos oito tokens gerados, mas ainda não chega a EOS nem verifica todos os logprobs por posição.

Antes da correção, o trace alinhado com sufixo `2132` mediu RMSE hidden `0,0015396` na camada 0 e `0,0410466` na camada 1; o RMSE final de logits era `3,1855` e o top ID diferia (`374`/`5868`). Esses valores registram o defeito corrigido, não o estado atual. Ainda faltam comparar logits e estados por camada após a correção, executar fallback híbrido nos prompts longos e validar contexto próximo a 4.096 tokens.

## 🔬 Procedimento

- Modelos GGUF no diretório compartilhado `%USERPROFILE%\Documents\Models`.
- Referência: `llama-server` local, em CPU (`-ngl 0`), com seleção greedy (`temperature=0`) e sem penalidade de repetição.
- Para isolar o template, os prompts de geração foram enviados pelo endpoint `/completion` como ChatML literal e as sequências foram comparadas por ID.
- Os metadados `rms_norm_eps` e `rope_freq_base` são lidos diretamente dos GGUFs.

Para repetir a comparação em uma máquina de desenvolvimento:

```powershell
.\scripts\validate_tokenizer.ps1 `
  -ReferenceTokenizer "caminho\llama-tokenize.exe" `
  -Qwen3Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" `
  -Qwen25Model "caminho\Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf" `
  -Qwen35Model "caminho\Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated.Q4_K_M.gguf"
```

O script executa 23 prompts nos modelos Qwen3, Qwen2.5 e, opcionalmente, Qwen3.5 contra o binário externo `llama-tokenize.exe`. Nesta rodada, os três modelos passaram (69/69 pares). A lista inclui acentos, emoji, CJK, pontuação, espaços e ChatML com quebras de linha reais. O comparador é opcional e não é usado pelo build nem pelo runtime Ynix. A suíte unitária agora testa todos os 256 valores de byte no vocabulário byte-level sintético, a igualdade de ID por byte, o round-trip sem perdas, entrada vazia e rejeição de ID inválido; também mantém fixtures separados de BPE UTF-8, tokens especiais e regras do pré-tokenizador Qwen2. Isso fortalece a cobertura das regras locais, mas não substitui a comparação diferencial de todas as entradas dos vocabulários GGUF reais, que permanece aberta. A pré-tokenização Qwen2 difere da GPT-2 genérica registrada em `tokenizer.ggml.model`; o identificador relevante é `tokenizer.ggml.pre` (ver [regex do tokenizer Qwen2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py#L421) e [mapeamento de pré-tokenizadores no llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp#L2837)).

Para comparar uma distribuição completa, use o comparador opcional (ele chama `llama-perplexity` somente como referência de desenvolvimento):

```powershell
.\scripts\compare_reference_logits.ps1 `
  -ReferencePerplexity "caminho\llama-perplexity.exe" `
  -Qwen3Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" `
  -Qwen25Model "caminho\Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf"
```

## 📊 Resultados

| Modelo | Prompt | IDs Ynix | IDs llama.cpp | Resultado |
| --- | --- | --- | --- | --- |
| Huihui-Qwen3-4B-Instruct-2507-Abliterated Q4_K_M | `Oi`, prompt ChatML literal | `81096 0 26525 232` | `81096 0 26525 232` | comparação histórica de 4 IDs; substituída pela rodada passo a passo abaixo |
| Qwen3-4B-Instruct-2507 Q4_K_M | `Oi`, prompt ChatML literal | `81096 0 26525 232` | `81096 0 26525 232` | comparação histórica de 4 IDs; repetir com referência atual |
| Qwen2.5-Coder-3B-Instruct-Abliterated Q4_K_M | `Oi`, template do modelo | `11 IDs iguais` | `11 IDs iguais` | `Olá! Como posso ajudar você hoje?`; EOS `151645` |

### Correção do template Qwen3

O extrator de mensagem padrão identificava um trecho de concatenação Jinja (`messages[0].content`) como se fosse texto estático. A CLI acabava avaliando um prompt diferente do endpoint de referência. O extrator agora aceita somente texto literal e ignora essa expressão dinâmica; um teste automatizado cobre esse caso. A suposta divergência do terceiro ID do Qwen3 também foi um erro do comparador, que usava `completion_probabilities` em vez da sequência bruta `response.tokens`. Com o template correto e a fonte de IDs corrigida, os nove IDs do Qwen3 e os onze IDs do Qwen2.5 Coder coincidem com a referência até EOS `151645`.

### Correção da pré-tokenização Qwen2

A comparação por texto revelou IDs diferentes em espaços repetidos e pontuação adjacente a letras. O GGUF declara `tokenizer.ggml.pre = qwen2`, mas o runtime aplicava o splitter GPT-2 genérico. O runtime agora seleciona as regras pelo metadado do GGUF; números são isolados e um caractere prefixo pode permanecer junto à sequência de letras, conforme esse pre-tokenizador. O caso sintético virou teste unitário. O script diferencial comparou 26 prompts nos dois GGUF-alvo originais (52 pares históricos). A versão atual compara 23 prompts em cada um dos três modelos, incluindo Qwen3.5 (69 pares confirmados nesta rodada), com acentos, emoji, CJK, pontuação, espaços repetidos, números, contrações e ChatML com quebras reais; todos os IDs coincidiram com `llama-tokenize` nessa amostra. A cobertura integral do tokenizer segue aberta.

## Logits e metadados

Os IDs do prompt `Oi` foram comparados antes do score; os vetores de entrada correspondem e têm 9 tokens no Qwen3 e 30 no Qwen2.5. As cinco maiores logprobs são:

| Modelo | ID | Logprob Ynix | Logprob referência |
| --- | ---: | ---: | ---: |
| Huihui Qwen3 | 81096 | `-0.050627` | `-0.034825` |
| Huihui Qwen3 | 42719 | `-3.010954` | `-3.378079` |
| Qwen2.5-Coder | 42719 | `-0.139399` | `-0.139152` |
| Qwen2.5-Coder | 81096 | `-2.354574` | `-2.276786` |
| Qwen2.5-Coder | 9707 | `-3.759442` | `-4.105197` |

### Sensibilidade à posição no contexto

Repeti a comparação de logits com prefixos de tamanhos diferentes, sempre copiando os IDs exatos do arquivo de referência para o runtime Ynix. O token-alvo e o top ID foram `506` em todas as linhas. A referência salva logprobs em uint16 com cauda limitada a `-16`; por isso o RMSE é uma métrica aproximada, não uma medida de erro dos logits FP32 brutos.

| Contexto | Modelo | IDs no prefixo | Erro absoluto da logprob líder | RMSE acima de `-16` | Entradas |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Huihui Qwen3 4B | 9 | `0.388384` | `1.337840` | 15,211 |
| 16 | Qwen2.5 Coder 3B | 9 | `0.041013` | `0.872334` | 24,362 |
| 32 | Huihui Qwen3 4B | 17 | `0.023281` | `1.191292` | 9,555 |
| 32 | Qwen2.5 Coder 3B | 17 | `0.017027` | `0.980887` | 9,839 |
| 64 | Huihui Qwen3 4B | 33 | `0.012319` | `1.164616` | 5,517 |
| 64 | Qwen2.5 Coder 3B | 33 | `0.003345` | `0.857477` | 5,490 |

A diferença das logprobs líderes diminui nestas amostras com prefixos maiores, enquanto o RMSE continua alto e não monotônico. Essa tabela usa o dump comprimido descrito acima e serve como histórico; a comparação FP32 direta foi adicionada adiante. Nenhuma dessas medições localiza a primeira camada divergente.

## Vulkan

O dispositivo enumerado pelo loader é `AMD Radeon RX 580 2048SP`; o driver informa 8 GiB de memória local. O shader de GEMV Q4_K/Q6_K passou comparação com a referência CPU em fixtures sintéticas (4 linhas, largura 256, tolerância absoluta `5e-4`). A comparação corrigida de geração confirmou igualdade até EOS nos dois GGUF-alvo no modo CPU-only; o Qwen3 também coincidiu em Vulkan automático. A divergência anteriormente atribuída ao terceiro token resultou do alinhamento incorreto de `completion_probabilities`, não dos IDs efetivamente gerados. A comparação de logits após esse prefixo permanece indisponível por esse endpoint quando ele agrega bytes UTF-8 incompletos; o script agora identifica e recusa a posição desalinhada.

### Logits completos: GPU versus CPU

`scripts/compare_gpu_cpu_logits.ps1` exporta o vocabulário completo dos dois caminhos para o mesmo prompt ChatML, contexto 64 e token de sufixo fixo `506`. O caminho GPU usa o backend normal. A versão anterior do comparador chamava de CPU uma execução com cache Vulkan de 1 MiB, mas tensores menores ainda podiam usar a GPU; os valores antigos abaixo foram substituídos por esta execução estritamente CPU-only, que desativa o ICD Vulkan apenas no processo comparado. Na RX 580, os dois caminhos mantiveram o mesmo top ID, mas as diferenças completas são relevantes:

| Modelo | Top ID GPU/CPU | Erro absoluto máximo de logit | RMSE de logit | Entradas |
| --- | ---: | ---: | ---: | ---: |
| Huihui Qwen3 4B | `72 / 72` | `0.7322981` | `0.1626688` | 151,936 |
| Qwen2.5 Coder 3B | `72 / 72` | `0.8623744` | `0.1749663` | 151,936 |

O top ID coincidente não implica que os vetores de logits sejam próximos: o RMSE agora mede uma execução Vulkan automática contra CPU sem ICD. A diferença pode incluir a matemática do kernel, acumulação e o produto CPU `Q4_K × Q8_K` versus ativação F32 no Vulkan. Os números não isolam qual componente causa o erro e não resolvem a diferença frente ao `llama.cpp`; o critério numérico continua aberto.

### Distribuição completa direta por `llama-server`

O script `scripts/compare_reference_server_logits.ps1` consulta o endpoint local `/tokenize` e compara os IDs com o tokenizer Ynix. Depois envia essa sequência explícita de IDs ao endpoint `/completion` com `n_probs=200000`, que retorna a distribuição completa do vocabulário em logprobs FP32. Isso evita a quantização uint16 e o corte em `-16` do arquivo de `llama-perplexity`. A API documenta `n_probs` como o limite de candidatos e o servidor limita a resposta ao tamanho do vocabulário ([documentação do servidor](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [implementação do quantizador de perplexity](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/perplexity.cpp#L2299)). O Ynix roda com o cache de pesos Vulkan limitado a `1 MiB`; tensores que excedem esse limite recorrem à CPU, mas tensores menores ainda podem usar Vulkan, portanto esta coleta não é estritamente CPU-only.

Inicie o `llama-server` local com o modelo correspondente, por exemplo:

```powershell
llama-server.exe -m "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" --host 127.0.0.1 --port 18082 -ngl 0 -c 256 -t 8 --no-webui
```

Em outro terminal, rode:

```powershell
.\scripts\compare_reference_server_logits.ps1 `
  -ReferenceServerUrl "http://127.0.0.1:18082" `
  -Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf"
```

Para Qwen2.5, passe no parâmetro `-Prompt` o template exato, incluindo a mensagem de sistema estática lida do GGUF. A rodada reproduzível com o prompt `Oi` gerou:

| Modelo e contexto | IDs líderes | Logprob líder Ynix / referência | Erro absoluto líder | RMSE das 100 maiores | RMSE de todo o vocabulário | Erro máximo |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Huihui Qwen3-4B, ChatML `Oi` sem sistema | `81096 / 81096` | `-0.0506266 / -0.0348252` | `0.0158014` | `0.2126965` | `0.2112789` | `0.9775311` |
| Qwen2.5-Coder-3B, template com sistema e `Oi` | `42719 / 42719` | `-0.1393989 / -0.1391521` | `0.0002468` | `0.2874554` | `0.4571257` | `1.0634295` |

Os 151.936 tokens foram comparados em cada linha; os IDs do prompt coincidiram antes do forward. Os tokens líderes são estáveis, mas as diferenças da distribuição completa continuam grandes, em especial em tokens de menor probabilidade. O critério de paridade numérica permanece aberto. A validação ainda cobre somente uma posição por prompt e não localiza o primeiro estado divergente por camada.

### Geração CLI, divergência por posição e encerramento

`scripts/compare_reference_generation.ps1` compara a geração greedy do comando `generate` com `/completion`, após confirmar que os IDs do prompt coincidem. O comparador agora solicita `return_tokens=true` e usa `response.tokens`; `completion_probabilities` pode agrupar fragmentos UTF-8 e não é uma fonte confiável para reconstruir IDs. No Qwen2.5 Coder, os 11 IDs e o texto coincidiram até EOS `151645`. No Huihui Qwen3, os nove IDs também coincidiram até EOS `151645`, tanto com Vulkan automático quanto com Vulkan desativado. A sequência do emoji é `26525 232` nos dois runtimes e decodifica como `😊`.

Os dois scripts de comparação encerram no primeiro erro HTTP da referência. A URL deve apontar para um servidor ativo; uma falha de conexão não pode ser interpretada como divergência do tokenizer nem produzir resultados numéricos.

As comparações anteriores de distribuição completa após `81096 0` usaram a primeira linha de `completion_probabilities` como se estivesse alinhada ao primeiro token gerado. Nesse caso, o `llama-server` gerou `26525 232`, mas a linha de probabilidades reportada correspondia ao token final após agrupar os bytes do emoji. O top ID `232`, o RMSE `4,0174` e o erro máximo `30,37` dessas execuções não mediam a mesma posição do Ynix e foram invalidados. O comparador agora verifica esse alinhamento e interrompe com uma mensagem explícita; ainda é necessário obter logits de referência por token sem agregação de bytes.

### Rechecagem por posição e backend — 19/12/2026

As medições por posição que dependiam de `completion_probabilities` também precisam desse cuidado: após somente `81096`, o token seguinte `0` é um token completo e a linha pode ser alinhada; após `81096 0`, a geração começa com o fragmento UTF-8 `26525`, que o servidor combina com `232` antes de retornar probabilidades. O comparador foi atualizado para pedir `return_tokens=true`, confirmar que o primeiro token bruto corresponde à linha de probabilidades e recusar as distribuições desalinhadas. Assim, as alegações anteriores de divergência de IDs e de RMSE `4,12` após `81096 0` não são válidas. As diferenças de logits no primeiro token e entre os backends em prefixos alinhados ainda requerem análise.

O script `scripts/compare_reference_server_logits.ps1` agora aceita `-CpuOnly`, que desabilita o ICD Vulkan somente no processo Ynix lançado para exportar os logits; a saída identifica o backend efetivo. Exemplo para repetir a medição no terceiro token:

```powershell
.\scripts\compare_reference_server_logits.ps1 `
  -ReferenceServerUrl "http://127.0.0.1:18082" `
  -Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" `
  -SuffixTokenIds 81096 -Context 256 -CpuOnly
```

Com `-SuffixTokenIds 81096,0`, esse comando agora interrompe a comparação: a referência retorna os IDs gerados `26525 232`, mas agrega os bytes do emoji na linha de probabilidades do segundo ID. Essa posição exige uma interface de logits que não agrupe tokens incompletos em UTF-8.

O comparador `scripts/compare_reference_generation.ps1` também aceita `-CpuOnly` para comparar sequências greedy com Vulkan desativado somente no processo de geração do Ynix. `-GpuMemoryLimitMiB N` limita o cache Vulkan e mantém fallback por tensor; `0` (padrão) seleciona o orçamento automático. Com o prompt `Oi` e `-MaxTokens 16`, a rodada CPU-only e a rodada Vulkan automática do Huihui Qwen3 coincidiram em nove IDs e EOS `151645`. No Qwen2.5 Coder, a rodada CPU-only coincidiu em onze IDs e no mesmo EOS. Esses resultados confirmam a sequência de geração nesses prompts; a comparação de logits em estados intermediários continua aberta.

Exemplo de comparação reproduzível do Qwen3:

```powershell
$referencePrompt = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n"
.\scripts\compare_reference_generation.ps1 `
  -ReferenceServerUrl "http://127.0.0.1:18082" `
  -Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" `
  -ReferencePrompt $referencePrompt -UserPrompt "Oi" -MaxTokens 16
```

Para Qwen2.5, o parâmetro `-ReferencePrompt` precisa incluir também a mensagem de sistema estática do template GGUF. A igualdade do texto gerado não substitui a igualdade dos IDs ou dos logits; os critérios de paridade numérica permanecem abertos.

### Logprobs históricas do arquivo comprimido

`dump-logits-raw` exporta o vetor de logits F32 do Ynix para IDs fixos (`-` indica prompt textual vazio). `scripts/compare_reference_logits.ps1` compara uma posição usando o dump de logprobs quantizados produzido por `llama-perplexity`. O script lê os IDs do próprio arquivo de referência e os envia ao Ynix sem retokenização; assim ambos recebem exatamente o mesmo prefixo. As logprobs da referência são compactadas em 16 bits e limitadas à cauda `-16`, portanto esta comparação mede a distribuição representável pelo arquivo, não igualdade bit a bit dos logits brutos. O cache Vulkan do Ynix foi limitado a 1 MiB; tensores maiores recorrem à CPU, embora os menores ainda possam usar Vulkan. A rodada usou contexto 64 e prefixo de 33 IDs, com o corpus repetível de `Oi` separado por espaços.

| Modelo | Top ID Ynix/referência | Erro absoluto da logprob do líder | Maior erro, logprob > -16 | RMSE, logprob > -16 | Itens comparados |
| --- | --- | ---: | ---: | ---: | ---: |
| Huihui Qwen3 4B | `506 / 506` | `0.012319` | `6.089189` | `1.164616` | 5.517 |
| Qwen2.5 Coder 3B | `506 / 506` | `0.003345` | `2.799549` | `0.857477` | 5.490 |

Os IDs líderes coincidem, mas a comparação do restante da distribuição revela divergência numérica significativa. O RMSE inclui logprobs quantizadas acima de `-16`; por isso não deve ser interpretado como erro dos logits brutos. Esses resultados foram substituídos pela comparação FP32 direta acima para medir a distribuição completa; permanecem úteis como registro histórico. Ainda faltam mais posições/prompts e estados por camada.

O antigo valor Qwen2.5 `-0.060557` foi produzido pelo prompt incorreto antes da correção do extrator de template. Com a entrada corrigida, a logprob do token líder fica a cerca de `0.000247` da referência; outros candidatos ainda apresentam diferenças maiores. No Qwen3, a logprob do líder difere cerca de `0.015802`. A distribuição completa foi medida na seção direta acima; a validação numérica permanece aberta até que posições adicionais, estados intermediários e tolerâncias sejam analisados.

| Modelo | `rms_norm_eps` | `rope_freq_base` | Bias Q/K/V |
| --- | ---: | ---: | --- |
| Qwen2.5-Coder-3B | `1e-6` | `1e6` | presentes |
| Qwen3-4B Instruct-2507 | `1e-6` | `5e6` | ausentes; QK-Norm presente |

A igualdade dos IDs gerados em um prompt curto não aprova o forward completo nem substitui a comparação dos logits. O critério de validação numérica permanece aberto.

## Próximas verificações

1. Repetir a distribuição FP32 completa em várias posições e prompts dos dois modelos-alvo, incluindo geração de terminadores e prompts longos.
2. Capturar o último hidden state após cada layer com `dump-logits-raw --incremental --layer-trace` e `scripts/compare_gpu_cpu_logits.ps1 -Incremental -LayerTrace`. `diagnose-first-layer-qkv` confirmou erros em Q/K Q4_K quando CPU e Vulkan recebem a mesma entrada. Os caminhos correspondem às referências CPU/Vulkan do `llama.cpp` nos prefixos testados; faltam sequências mais longas, contextos adicionais e logits FP32 alinhados em mais posições.
3. Comparar as mesmas sequências nos caminhos CPU e Vulkan, registrando a memória e o backend efetivamente usados.
4. Só depois de fechar o core Qwen, iniciar a arquitetura `llama` da etapa pós-v1.0.

## 🔗 Navegação

[CLI e comparadores](CLI.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Roadmap](../ROADMAP.md) · [Índice](README.md)

## GEMV Vulkan Q4_K pareado

No caminho de decode de um token, cada lane processa os nibbles baixo/alto de um byte Q4_K em conjunto e compartilha leitura dos fatores de bloco. A implementação não altera a rota de prefill nem os formatos Q5_K, Q6_K, Q8_0, F16 e BF16. Em cinco modelos Q4_K_M (Qwen3 0.6B/1.7B/4B, Qwen2.5 Coder 3B e Qwen3.5 4B), as cinco rodadas aquecidas mostraram ganhos de decode entre 6% e 29%, sem fallback CPU. A comparação com a referência confirmou IDs até EOS nos dois modelos-alvo Qwen3 4B e Qwen2.5; para Qwen3.5, os 16 IDs testados coincidiram, sem chegar a EOS. Isso não valida logits completos nem estabilidade em contexto longo, que continuam pendentes.

## GEMV Vulkan Q5_K pareado

A rota de decode de um token compartilha a leitura dos dois nibbles e bits altos Q5_K por byte. No Qwen3 4B Q5_K_M, a mediana do decode passou de 5,15 para 6,69 tok/s nas cinco rodadas aquecidas (+30%); greedy coincidiu com `llama.cpp` até EOS. É evidência para uma configuração, não para todos os modelos Q5_K. Q6_K, Q8_0, F16, BF16, estados/logits e contexto longo continuam sem validação completa.

## GEMV Vulkan Q6_K pareado

O ramo Q6_K lê os dois bytes `ql` dos grupos adjacentes e reutiliza o byte `qh` para extrair os campos de dois bits, com escalas assinadas independentes. No Qwen3 4B Q6_K, decode passou de 6,09 para 8,73 tok/s nas cinco rodadas aquecidas (+43%) e coincidiu com `llama.cpp` até EOS. O fixture compara GEMV simples e batelado com CPU; usa limite absoluto `0,002` para a diferente ordem de soma, com erro observado de `0,00122` em valor próximo de `3960`. A cobertura não prova estabilidade de logits nem generaliza para todos os tamanhos/quantizações Q6_K.

## Cobertura Qwen3 4B Q8_0

O runtime atual gera com Qwen3 4B Q8_0 no backend Vulkan; os sete IDs de `Oi` coincidiram com `llama.cpp` até EOS `151645`. A mediana decode foi 9,23 tok/s em cinco execuções aquecidas. Não houve alteração do kernel Q8 nesta medição, e as distribuições completas de logits e contextos longos seguem por validar.

## Qwen3 4B BF16 e fallback híbrido

O GGUF BF16 de 8,05 GB excede o orçamento Vulkan disponível e executa em modo híbrido: benchmark observou 5.544 MiB device-local, 3.298 fallbacks de GEMV e 560 tokens de atenção CPU. O decode marcou 4,06 tok/s. A sequência greedy de sete IDs coincidiu com `llama.cpp` CPU até EOS `151645`. Isso comprova fallback funcional para uma geração curta; desempenho e estabilidade sob contextos longos ainda precisam de trabalho.

## GEMV F16/BF16 pareado

O shader carrega uma palavra de 32 bits com dois valores F16 ou BF16 e acumula os dois produtos. Fixtures Vulkan com pesos alternados validam ambos os formatos. No Qwen3 4B BF16 em modo híbrido, decode subiu de 4,06 para 4,39 tok/s (+8%) e os sete IDs de `Oi` coincidiram com `llama.cpp` CPU até EOS. F16 foi validado somente no fixture; uma execução GGUF F16 e cenários mais longos seguem pendentes.
