# 🧱 Dependências Vulkan incluídas

[← Índice da documentação](../docs/README.md) · [Requisitos e compilação](../docs/REQUIREMENTS.md)

O backend de computação usa os cabeçalhos oficiais do Vulkan e o Volk, um carregador de funções Vulkan. O Volk apenas disponibiliza as funções do driver instalado; não implementa inferência nem carrega pesos ou modelos. O backend de inferência e os kernels Q4_K/Q6_K pertencem ao Ynix AI Engine.

| Projeto | Origem | Revisão | Licença |
| --- | --- | --- | --- |
| Vulkan-Headers | [KhronosGroup/Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | `27673755cc88467e5d201001df7152475275a97f` | Apache-2.0 |
| Volk | [zeux/volk](https://github.com/zeux/volk) | `74227e5643a11e91c2c804c1fb06bbd3ce8b7ebe` | MIT |

Os cabeçalhos Vulkan e os arquivos do Volk incluídos no projeto estão limitados aos necessários para compilar o backend de computação atual. Os avisos de licença acompanham cada diretório; o aviso dos Vulkan-Headers identifica as licenças Apache-2.0/MIT e aponta para os textos integrais oficiais.

O shader de GEMV está em `shaders/quantized_gemv.comp`; o array SPIR-V incluído no código é gerado novamente por `scripts/compile_vulkan_shader.ps1` usando um executável compatível do `glslang`. O build normal não precisa compilar GLSL. A execução na GPU requer o carregador Vulkan do sistema e um driver com suporte a computação.

## 🔗 Navegação

[Requisitos e compilação](../docs/REQUIREMENTS.md) · [Desempenho](../docs/PERFORMANCE_STATUS.md) · [Índice](../docs/README.md)
