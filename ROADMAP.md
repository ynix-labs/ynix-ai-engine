# Roadmap — Ynix AI Engine

## Meta da v1.0: Core de linguagem

A v1.0 será considerada **100% pronta** quando todos os critérios de aceite abaixo forem implementados e validados para os dois modelos-alvo:

- `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`
- `Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf`

## Critérios de aceite — v1.0

- [ ] **GGUF e memória:** abrir GGUF v2/v3; validar metadados, tokenizer e limites de todos os tensores via mapeamento de memória (`mmap`), sem duplicar os pesos em RAM.
- [ ] **Tokenizer:** tokenizar e decodificar texto, bytes UTF-8, espaços, pontuação e tokens especiais com igualdade de IDs frente ao tokenizer de referência.
- [ ] **Templates de conversa:** aplicar o template correto de cada modelo, lido do GGUF quando disponível, incluindo BOS/EOS e terminadores de turno.
- [ ] **Forward Qwen3 e Qwen2.5:** executar embeddings, RMSNorm, RoPE, atenção causal GQA, MLP, residuals e logits completos, incluindo QK-Norm no Qwen3 e bias em QKV no Qwen2.5.
- [ ] **KV Cache incremental:** manter KV cache sem recalcular todo o contexto a cada passo de geração.
- [ ] **Sampling configurável:** greedy, `temperature`, `top-k`, `top-p`, `seed` determinística e limites de contexto/tokens.
- [ ] **Fallback CPU:** executar na CPU cada tipo de tensor presente nos dois GGUF-alvo.
- [ ] **Vulkan e modo híbrido (RX 580):** executar kernels Vulkan e permitir offload CPU/GPU por camada quando a VRAM não comportar o modelo/contexto.
- [ ] **Validação numérica e benchmarks:** comparar logits e estados intermediários com a referência (`docs/NUMERICAL_VALIDATION.md`), justificar tolerâncias, garantir repetibilidade greedy e registrar tokens/s de prefill/decode e pico de RAM/VRAM.
- [ ] **Testes e build:** suíte automatizada de formato, quantização, operadores, tokenizer e geração; compilação reproduzível no Windows.
- [ ] **Servidor HTTP (`Ynix AI Engine Server.exe`):** `GET /health`, `GET /api/tags`, `GET /v1/models`, `POST /v1/completions` e `POST /v1/chat/completions`, com streaming SSE, metadados organizados e bind seguro por padrão (`127.0.0.1`); exigir `--api-key` para bind em `0.0.0.0`.
- [ ] **Documentação:** CLI/API, opções, formatos suportados, limites conhecidos, compilação e diagnóstico.

## Etapas de execução — v1.0

1. **Fundação GGUF e CPU (base implementada):** parser, `mmap`, decodificadores `Q4_K`/`Q6_K`, GEMV `F16`/`F32` e operadores RMSNorm/SiLU/softmax. Critérios gerais ainda dependem da validação de ponta a ponta.
2. **Tokenizer e conversa (em andamento):** arrays GGUF preservados; a seleção de pré-tokenização agora respeita `tokenizer.ggml.pre = qwen2`. Um script opcional comparou 26 prompts em cada GGUF-alvo com IDs iguais à referência; o teste unitário cobre espaços, números e prefixos de pontuação. Ainda falta ampliar a cobertura Unicode/bytes, fechar os templates e validar terminadores.
3. **Forward Qwen na CPU (em andamento):** caminho incremental composto; os dois modelos-alvo coincidiram nos quatro IDs greedy do prompt `Oi`. Foi corrigida a extração de template Qwen3 que confundia uma concatenação Jinja dinâmica com texto estático. Esses casos curtos não aprovam o critério completo.
4. **Validação numérica (em andamento):** `Q4_K`/`Q6_K` comparados bloco a bloco com erro absoluto máximo `0`. Um comparador de logprobs por vocabulário completo envia ao Ynix os mesmos IDs lidos do dump da referência. Nos contextos 16/32/64, o top ID permaneceu `506`; o erro absoluto da logprob líder variou de `0.388384` a `0.012319` no Qwen3 e de `0.041013` a `0.003345` no Qwen2.5, enquanto o RMSE das logprobs quantizadas acima de `-16` ficou entre `0.857477` e `1.337840`. Uma comparação adicional do vocabulário completo entre os caminhos GPU e CPU do Ynix, nos dois GGUF-alvo, obteve top ID igual (`72`) e RMSE dos logits entre `1.41e-5` e `1.81e-5`. A divergência frente à referência segue aberta: faltam logits de referência FP32 sem compressão e estados por camada. Detalhes em `docs/NUMERICAL_VALIDATION.md`.
5. **Vulkan e modo híbrido (em andamento):** shader Vulkan de GEMV `Q4_K`/`Q6_K`, cache de pesos, GEMV em grupos de 256 lanes e fallback CPU por tensor integrados. Q/K/V e gate/up são submetidos em lotes compartilhando a mesma entrada; matrizes com mais linhas que o limite de dispatch são divididas em até três grupos por submissão. Testes CPU/Vulkan, projeções em lote de larguras diferentes e tensor acima do limite do dispatch passaram na RX 580. O cache tem teto configurável (`--gpu-memory-limit-mib`), usa 75% do heap local reportado por padrão e rejeita novos pesos ao atingir o limite; falhas de alocação também recorrem à CPU. Ambos os GGUF-alvo geraram respostas de oito tokens com zero fallback CPU. `benchmark` mediu decode sustentado em 5,71 tokens/s no Qwen3 e 6,99 no Qwen2.5, frente a 20,8 e 24,4 na referência Vulkan local; a diferença de cerca de 3,5x segue aberta. Ainda faltam geração completa com diferentes orçamentos, consulta ao orçamento de memória disponível do driver, planejamento de KV cache/temporários, offload por camada, prefill em lote, kernels fundidos, benchmarks longos e testes sob pressão real de VRAM.
6. **Entrega v1.0 (pendente):** streaming SSE e CLI `benchmark` estão implementados; faltam suite controlada de desempenho, CLI final, documentação completa e validação de todos os critérios.

## Roadmap pós-v1.0: expansão e multimodal

Os itens abaixo não bloqueiam a v1.0 e começam após fechar a validação numérica e o backend Vulkan nos dois modelos Qwen-alvo:

- [ ] **Arquiteturas LLM adicionais:** `llama` (Llama-3.2-1B, ALLaM-7B, MiniCPM5-1B), `phi3` (Phi-4-mini), `gemma3` e `qwen35`.
- [ ] **Embeddings:** `nomic-bert` GGUF com tokenizer WordPiece, encoder bidirecional e pooling validados.
- [ ] **Áudio:** transcrição Whisper (GGML) e síntese Kokoro (ONNX).
- [ ] **Imagem e visão:** checkpoint safetensors DreamShaper8_LCM (CLIP, UNet, scheduler e VAE) e encoders multimodais (`mmproj`/`qwen2vl`).

Cada marco estável será publicado em commits no repositório público `ynix-labs/ynix-ai-engine`.
