# 📦 Formato GGUF e memória

[← Índice da documentação](README.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Validação numérica](NUMERICAL_VALIDATION.md) · [Roadmap](../ROADMAP.md)

## Leitura do arquivo

O leitor aceita as versões GGUF v2 e v3. Ele lê o cabeçalho, metadados e tabela de tensores para construir `GgufInfo`; os pesos permanecem no arquivo e são acessados por `MappedGguf`, que cria um mapeamento somente para leitura. `tensor_data()` devolve uma janela (`span`) para os bytes do tensor mapeado, sem copiar o bloco de pesos para outro buffer em RAM. O sistema operacional traz as páginas necessárias à medida que são acessadas.

## Validação estrutural

Antes de expor os pesos, `MappedGguf` calcula o tamanho de cada tensor a partir das dimensões e do layout do tipo GGML e verifica se sua faixa cabe no arquivo. A verificação impede overflow tanto ao calcular o tamanho quanto ao somar o início dos dados com o offset relativo do tensor. Se algum tensor for inválido, a construção falha e fecha os handles de arquivo e mapeamento.

O comando abaixo inspeciona um GGUF e valida todas as faixas de tensor sem executar o modelo:

```powershell
& ".\build\Ynix AI Engine.exe" inspect ".\modelos\modelo.gguf" --validate
```

Uma validação bem-sucedida informa a quantidade de tensores e confirma que os pesos podem ser acessados pelo mapeamento. Para GGUF v2 e v3, a suíte usa fixtures sintéticas; os dois GGUF-alvo disponíveis nesta máquina são v3.

## Verificação registrada

Em 19/12/2026, o build Release validou os arquivos compartilhados:

| Modelo | Versão | Tensores validados | Resultado |
|---|---:|---:|---|
| Huihui Qwen3 4B Instruct 2507 Abliterated Q4_K_M | v3 | 398 | Todas as faixas dentro do arquivo e acessíveis pelo mapeamento |
| Qwen2.5 Coder 3B Instruct Abliterated Q4_K_M | v3 | 434 | Todas as faixas dentro do arquivo e acessíveis pelo mapeamento |

A suíte também cria um offset corrompido em `UINT64_MAX` para garantir que ele não possa dar a volta aritmética e ser aceito como uma faixa válida. Outra fixture mapeia GGUF v2 e acessa cada tensor. Essa evidência cobre parsing e limites; não mede o pico total de memória do processo durante inferência. Esse requisito de memória permanece aberto no [roadmap](../ROADMAP.md).

## Relacionados

[Requisitos e compilação](REQUIREMENTS.md) · [CLI](CLI.md) · [Compatibilidade](MODEL_COMPATIBILITY.md) · [Validação numérica](NUMERICAL_VALIDATION.md)
