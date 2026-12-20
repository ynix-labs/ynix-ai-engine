# 🧭 Índice da documentação

Esta página organiza os guias mantidos pelo projeto e mostra como eles se relacionam. Todos os caminhos de exemplo são relativos ao repositório ou usam variáveis de ambiente; nenhum depende da estrutura de pastas de uma máquina específica.

## 🚀 Comece por aqui

1. Leia o [README do projeto](../README.md) para uma visão geral e um início rápido.
2. Confira [requisitos e compilação](REQUIREMENTS.md) antes de preparar o ambiente.
3. Use a [referência da CLI](CLI.md) ou o guia da [API HTTP](API.md) para executar um modelo.
4. Consulte a [matriz de compatibilidade](MODEL_COMPATIBILITY.md) para saber o que cada arquivo já suporta.

## 📚 Guias

| Guia | Conteúdo |
|---|---|
| [Requisitos e compilação](REQUIREMENTS.md) | Sistema, compilador, Vulkan e passos de build. |
| [CLI](CLI.md) | Inspeção de GGUF, geração, benchmark e análise de logits. |
| [Formato GGUF e memória](GGUF_FORMAT.md) | Leitura v2/v3, mapeamento dos pesos e validação dos limites dos tensores. |
| [API HTTP](API.md) | Endpoints, exemplos de solicitação e acesso pela rede. |
| [Respostas em fluxo](STREAMING.md) | SSE nos endpoints de geração. |
| [Modelos compartilhados](SHARED_MODELS.md) | Diretório comum de modelos e configurações por projeto. |
| [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) | Estado de leitura e inferência por modelo. |
| [Progresso por etapas](PROGRESS.md) | Painel visual com barra de progresso técnica, badges de situação, evidências e próximas entregas. |
| [Validação numérica](NUMERICAL_VALIDATION.md) | Comparações de tokenizer, quantização, logits e caminhos CPU/GPU. |
| [Desempenho](PERFORMANCE_STATUS.md) | Medições na RX 580, comparação e gargalos em aberto. |
| [Dependências Vulkan](../third_party/README.md) | Componentes incluídos, licenças e shader. |
| [Roadmap da v1.0](../ROADMAP.md) | Critérios de aceite, progresso e próximos marcos. |

## 🔗 Fluxo de leitura

Para avaliar um modelo, comece pelos [modelos compartilhados](SHARED_MODELS.md), verifique a [compatibilidade](MODEL_COMPATIBILITY.md), reproduza a [validação numérica](NUMERICAL_VALIDATION.md) e consulte as medições de [desempenho](PERFORMANCE_STATUS.md). Para servir o modelo, siga o guia da [API HTTP](API.md) e, em seguida, o de [respostas em fluxo](STREAMING.md). O [roadmap](../ROADMAP.md) reúne os critérios que ainda precisam ser fechados.
