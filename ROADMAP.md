# 🗺️ Roadmap — Ynix AI Engine

[← README do projeto](README.md) · [Índice da documentação](docs/README.md) · [Compatibilidade de modelos](docs/MODEL_COMPATIBILITY.md) · [Validação numérica](docs/NUMERICAL_VALIDATION.md) · [Desempenho](docs/PERFORMANCE_STATUS.md)

## 🎯 Meta da v1.0: core de linguagem

A v1.0 será considerada **100% pronta** quando todos os critérios de aceite abaixo forem implementados e validados para os dois modelos-alvo:

- `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`
- `Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf`

## ✅ Critérios de aceite — v1.0

- [ ] **GGUF e memória:** abrir GGUF v2/v3; validar metadados, tokenizer e limites de todos os tensores via mapeamento de memória (`mmap`), sem duplicar os pesos em RAM.
- [ ] **Tokenizer:** tokenizar e decodificar texto, bytes UTF-8, espaços, pontuação e tokens especiais com igualdade de IDs frente ao tokenizer de referência.
- [ ] **Templates de conversa:** aplicar o template correto de cada modelo, lido do GGUF quando disponível, incluindo BOS/EOS e terminadores de turno.
- [ ] **Passagem direta (forward pass) de Qwen3 e Qwen2.5:** executar embeddings, RMSNorm, RoPE, atenção causal GQA, MLP, conexões residuais e logits completos, incluindo QK-Norm no Qwen3 e bias em QKV no Qwen2.5.
- [ ] **KV Cache incremental:** manter KV cache sem recalcular todo o contexto a cada passo de geração.
- [ ] **Amostragem configurável:** estratégia greedy, `temperature`, `top-k`, `top-p`, `seed` determinística e limites de contexto e tokens.
- [ ] **Fallback CPU:** executar na CPU cada tipo de tensor presente nos dois GGUF-alvo.
- [ ] **Vulkan e modo híbrido (RX 580):** executar kernels Vulkan e distribuir camadas entre CPU/GPU quando a VRAM não comportar o modelo ou o contexto.
- [ ] **Validação numérica e desempenho:** comparar logits e estados intermediários com a referência ([validação numérica](docs/NUMERICAL_VALIDATION.md)), justificar tolerâncias, garantir repetibilidade greedy e registrar tokens/s no pré-processamento e na decodificação, além do pico de RAM/VRAM.
- [x] **Qwen3.5 4B — suporte funcional inicial:** executar Gated DeltaNet recorrente e atenção completa, com template `<think>`, em CPU e modo híbrido. O fixture F32 reproduz os 64 primeiros logits com erro máximo `7,16e-6`; no Huihui Q4_K_M, 16 IDs greedy coincidem com a referência e o logprob líder difere em cerca de `0,00054`. O teste não cobre contextos longos nem todos os modelos/quantizações. As atualizações recorrentes DeltaNet continuam na CPU; kernels Vulkan dedicados seguem pendentes.
- [ ] **Testes e build:** suíte automatizada de formato, quantização, operadores, tokenizer e geração; compilação reproduzível no Windows.
- [ ] **Servidor HTTP (`Ynix AI Engine Server.exe`):** `GET /health`, `GET /api/tags`, `GET /v1/models`, `POST /v1/completions` e `POST /v1/chat/completions`, com fluxo SSE, metadados organizados e interface local por padrão (`127.0.0.1`); exigir `--api-key` para aceitar conexões em `0.0.0.0`.
- [ ] **Documentação:** CLI/API, opções, formatos suportados, limites conhecidos, compilação e diagnóstico.

## 🛠️ Etapas de execução — v1.0

1. **Fundação GGUF e CPU (base implementada):** parser, mapeamento de memória, decodificadores `Q4_K`/`Q6_K`, GEMV `F16`/`F32` e operadores RMSNorm/SiLU/softmax. A validação estrutural dos GGUF-alvo confirmou 398/434 tensores dentro dos limites mapeados; fixtures cobrem GGUF v2/v3 e offsets corrompidos. A soma dos offsets agora rejeita overflow e a construção do mapeamento libera handles se a validação falhar. A aceitação integral ainda depende dos outros critérios de memória descritos em [formato GGUF](docs/GGUF_FORMAT.md).
2. **Tokenizador e conversa (em andamento):** vetores do GGUF preservados. Qwen3.5 usa a regra de pré-tokenização Qwen2. O script `scripts/validate_tokenizer.ps1` comparou 23 prompts em cada um dos três modelos (Qwen3, Qwen2.5 e Qwen3.5), incluindo texto Unicode e ChatML com quebras reais: 69/69 sequências de IDs coincidiram com `llama-tokenize`. A suíte automatizada agora testa os 256 valores de byte no vocabulário sintético, o round-trip byte a byte, entrada vazia, IDs fora do vocabulário, BPE UTF-8, tokens especiais e regras de pré-tokenização Qwen2. Permanecem pendentes a validação dos templates e terminadores de todos os modelos e a cobertura diferencial integral dos tokenizers GGUF reais.
3. **Passagem direta de Qwen na CPU (em andamento):** a comparação CLI com o `llama-server` usa prompts ChatML e IDs conferidos. No Qwen2.5 Coder, os 11 IDs gerados coincidiram e o texto `Olá! Como posso ajudar você hoje?` encerrou com EOS `151645`. No Huihui Qwen3, os IDs divergiram no terceiro token (Ynix `26525`, referência `232`), mas o texto final curto coincidiu (`Oi! 😊 Como vai? 😊`); ambos terminaram com `151645`. A comparação completa da distribuição nesse terceiro passo também diverge, com RMSE `4,0174`; a escolha de token e os estados internos do Qwen3 ainda precisam ser investigados. Os registros anteriores de quatro IDs iguais para esse modelo foram substituídos por esta rodada reproduzível.
4. **Validação numérica (em andamento):** `Q4_K`/`Q6_K` comparados bloco a bloco com erro absoluto máximo `0`. Corrigido `dump-logits-raw`: o marcador documentado `-` agora representa prompt vazio, sem inserir o hífen como token. O comparador consulta o `llama-server`, confirma igualdade dos IDs de entrada e agora pede a distribuição completa conforme o tamanho do vocabulário (incluindo Qwen3.5, 248.320 tokens). No Huihui Qwen3, o top ID coincide (`81096`), RMSE total `0.2112789` e erro absoluto máximo `0.9775311`; no Qwen2.5 Coder, o top ID coincide (`42719`), RMSE `0.4571257` e erro máximo `1.0634295`. No Qwen3.5 Claude Opus abliterated, o top ID também coincide (`760`), RMSE total `0.097666` e os oito IDs greedy coincidem. O matvec CPU de `Q4_K` agora quantiza ativações para `Q8_K`, como o caminho CPU do GGML, mas isso não eliminou a divergência do terceiro token do Qwen3: as posições após o prompt e após `81096` ainda têm top IDs iguais; após `81096 0`, Ynix escolhe `26525` e a referência `232`. Repetir com Vulkan indisponível confirmou que o top divergente persiste na CPU. Os caminhos CPU e Vulkan também diferem entre si nas logprobs completas nessa posição (RMSE de logits `0,209034`), então ambos requerem análise. A concordância no topo em outras posições não elimina as diferenças no restante da distribuição; ainda faltam localizar estados intermediários divergentes e validar mais prompts/posições. Comparações antigas via `llama-perplexity` usam logprobs uint16 limitadas a `-16` e são apenas históricas. Detalhes e comandos em `docs/NUMERICAL_VALIDATION.md`.
5. **Vulkan e modo híbrido (em andamento):** shader Vulkan de GEMV `Q4_K`/`Q6_K`, cache de pesos, GEMV em grupos de 128 lanes (duas wavefronts na RX 580), execução alternativa na CPU por tensor integrado e caminho fundido de MLP SwiGLU com quantizações mistas. Gate/up, ativação e down rodam em uma submissão com workspace device-local; combinações Q4_K/Q6_K são aceitas e formatos incompatíveis ou falta de VRAM preservam o fallback anterior. As projeções Q/K/V continuam em lotes que compartilham a mesma entrada; matrizes maiores que o limite de envio são divididas em até três grupos por submissão. O KV cache CPU reserva uma janela inicial de 64 tokens por camada e reutiliza o scratch de scores; contextos maiores crescem sob demanda. Testes CPU/Vulkan, MLP fundido misto, projeções em lote de larguras diferentes e um tensor acima do limite passaram na RX 580. O cache tem teto configurável (`--gpu-memory-limit-mib`), usa por padrão 75% da memória local reportada e rejeita novos pesos ao atingir o limite; falhas de alocação também recorrem à CPU. Ambos os GGUF-alvo geraram respostas sem fallback de GEMV para CPU; o Qwen2.5 coincidiu nos oito IDs da referência. Em cinco execuções, o decode mediu 6,05 tokens/s no Qwen3 e 7,76 no Qwen2.5; frente ao MLP fundido de tipo uniforme, a alta foi 5,6% e 5,4%, e as chamadas isoladas de GEMV caíram cerca de 49% frente ao caminho sem fusão. Uma rodada posterior de 32 tokens encerrou por EOS após 9/11 IDs, com 5,24/6,85 tokens/s; por rodar o fluxo principal na GPU e encerrar cedo, não mede o ganho da mudança no KV cache CPU. As amostras ainda não provam ganho em geração longa. Frente à referência Vulkan local de 20,8/24,4 tokens/s, o Ynix segue aproximadamente 3,4/3,1 vezes mais lento. Ainda faltam geração completa com diferentes orçamentos, consulta à memória realmente disponível no driver, planejamento do cache KV e dos buffers temporários, distribuição de camadas entre CPU/GPU, pré-processamento em lote, fusão das operações de atenção, benchmarks longos e testes sob pressão real de VRAM.
6. **Entrega v1.0 (pendente):** fluxo SSE e comando `benchmark` estão implementados; faltam suíte controlada de desempenho, CLI final, documentação completa e validação de todos os critérios. O suporte Qwen3.5 é um marco adicional e não fecha os requisitos dos modelos-alvo da v1.0.

## 🧭 Roadmap pós-v1.0: expansão e multimodal

Os itens abaixo não bloqueiam a v1.0 e começam após fechar a validação numérica e o backend Vulkan nos dois modelos Qwen-alvo:

- [ ] **Arquiteturas LLM adicionais:** `llama` (Llama-3.2-1B, ALLaM-7B, MiniCPM5-1B), `phi3` (Phi-4-mini) e `gemma3`.
- [ ] **Embeddings:** `nomic-bert` GGUF com tokenizer WordPiece, encoder bidirecional e pooling validados.
- [ ] **Áudio:** transcrição Whisper (GGML) e síntese Kokoro (ONNX).
- [ ] **Imagem e visão:** checkpoint safetensors DreamShaper8_LCM (CLIP, UNet, scheduler e VAE) e encoders multimodais (`mmproj`/`qwen2vl`).

Cada marco estável será publicado em commits no repositório público `ynix-labs/ynix-ai-engine`.

## 🔗 Navegação

[← README do projeto](README.md) · [Índice da documentação](docs/README.md) · [Compatibilidade de modelos](docs/MODEL_COMPATIBILITY.md) · [Validação numérica](docs/NUMERICAL_VALIDATION.md) · [Desempenho](docs/PERFORMANCE_STATUS.md)
