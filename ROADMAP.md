# Meta de conclusao

Consideramos a engine 100% pronta quando todos os criterios de aceite abaixo forem atendidos para os modelos GGUF Qwen3 4B Instruct 2507 Abliterated e Qwen2.5 Coder 3B Instruct Abliterated.

## Criterios de aceite para 100%

- [ ] Abrir GGUF v2/v3, validar metadados, tokenizer e limites de todos os tensores sem carregar uma segunda copia dos pesos em RAM.
- [ ] Tokenizar e decodificar texto, bytes UTF-8, espacos, pontuacao e tokens especiais com os mesmos IDs do tokenizer de referencia.
- [ ] Aplicar o template de conversa correto de cada modelo, incluindo BOS/EOS e terminadores de turno.
- [ ] Executar o forward completo das arquiteturas Qwen3 e Qwen2.5: embeddings, RMSNorm, RoPE, atencao causal GQA, MLP, residuals e logits.
- [ ] Manter KV cache incremental e gerar tokens sem recalcular todo o contexto a cada passo.
- [ ] Implementar sampling configuravel: greedy, temperature, top-k, top-p e limites de contexto/tokens.
- [ ] Rodar toda a inferencia na CPU com fallback correto para cada tipo de tensor presente nos dois GGUF.
- [ ] Rodar kernels na Radeon RX 580 via Vulkan e permitir offload CPU/GPU por camada quando VRAM nao comportar o modelo/contexto escolhido.
- [ ] Validar logits e geracao com fixtures GGUF controladas, invariantes matematicas e repeticoes deterministicas; medir velocidade e memoria nos dois modelos.
- [ ] Ter testes automatizados de formato, quantizacao, operadores, tokenizer e geracao; compilar de forma reproduzivel no Windows.
- [ ] Documentar CLI/API, opcoes, formatos suportados, limites conhecidos, compilacao e diagnostico.
- [ ] Entregar `Ynix AI Engine Server.exe` somente com API HTTP, metadados GGUF organizados, seguranca de bind remoto e comportamento validado.
- [ ] Gerar embeddings Nomic BERT GGUF com tokenizer WordPiece, encoder bidirecional e pooling validados.
- [ ] Executar transcricao Whisper e sintese Kokoro nos arquivos de audio listados na matriz de compatibilidade.
- [ ] Executar geracao de imagem no checkpoint safetensors DreamShaper com CLIP, UNet, scheduler e VAE.

## Etapas

1. **Fundacao GGUF e CPU** - parser, mapeamento, decodificadores Q4_K/Q6_K, GEMV F16/F32 e operadores RMSNorm/SiLU/softmax; falta validacao numerica.
2. **Tokenizer e conversa** - em andamento: arrays GGUF preservados, BPE byte-level e formatacao conversacional minima no comando experimental; falta validar IDs e implementar os templates exatos dos modelos.
3. **Forward Qwen na CPU** - em andamento: busca de embeddings, GEMV, RMSNorm, SiLU, softmax, RoPE, atencao GQA e KV cache estao compostos em um forward incremental Qwen2/Qwen3. Falta validar numericamente as dimensoes/configuracoes e comparar logits com a referencia.
4. **Validacao numerica** - fixtures pequenas e independentes; comparar cada operacao/logit com resultados matematicos esperados e invariantes reproduziveis do proprio runtime.
5. **Vulkan e modo hibrido** - kernels, memoria, sincronizacao e estrategia de offload para RX 580.
6. **Entrega** - API, CLI de chat/geracao, documentacao, desempenho e todos os criterios de aceite completos.

Cada etapa concluida sera publicada em commits no repositorio `ynix-labs/ynix-ai-engine`.
