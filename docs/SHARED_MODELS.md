# 📦 Diretório compartilhado de modelos

[← Índice da documentação](README.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [CLI](CLI.md)

Todos os projetos locais devem usar um único diretório de modelos, evitando manter cópias grandes dos mesmos arquivos GGUF em cada repositório.

Neste computador, o diretório compartilhado é:

```text
%USERPROFILE%\Documents\Models
```

A CLI e o servidor do Ynix AI Engine aceitam o caminho explícito de um arquivo GGUF: use `--model` no servidor ou informe o caminho como argumento da CLI. O Ynix Code usa `Documents\Models` por padrão; defina `YNIXCODE_MODELS` para escolher outro local. O executável do servidor local do Ynix Code pode ser configurado com `YNIX_ENGINE_SERVER`. O assistente local usa `MODELS_DIR` ou `YNIX_MODELS_DIR` e também adota `Documents\Models` por padrão.

Mantenha os arquivos de modelos fora do Git. A documentação e as configurações de inicialização dos repositórios devem apontar para esse diretório, sem copiar os pesos para dentro das pastas dos projetos.

## 🔗 Navegação

[API HTTP](API.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Requisitos e compilação](REQUIREMENTS.md) · [Índice](README.md)
