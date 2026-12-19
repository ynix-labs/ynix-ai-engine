# Shared model directory

All local projects should use one model directory instead of keeping large duplicate GGUF files in each repository.

On this machine the shared location is:

```text
%USERPROFILE%\Documents\Models
```

The Ynix AI Engine CLI and server accept an explicit GGUF path with `--model` (server) or as the model argument (CLI). Ynix Code defaults to `Documents\Models`; set `YNIXCODE_MODELS` to override it. Its local server executable can be set with `YNIX_ENGINE_SERVER`. The local assistant uses `MODELS_DIR` or `YNIX_MODELS_DIR` and defaults to `Documents\Models`.

Keep model files outside Git. Repository documentation and launch settings should refer to this directory rather than copying weights into project folders.
