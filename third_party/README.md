# Dependências Vulkan incluídas

O backend de compute usa os headers oficiais do Vulkan e Volk, um loader de funções Vulkan. Volk apenas carrega as funções do driver instalado; não implementa inferência nem carrega pesos/modelos. O backend de inferência e os kernels Q4_K/Q6_K pertencem ao Ynix AI Engine.

| Projeto | Origem | Revisão | Licença |
| --- | --- | --- | --- |
| Vulkan-Headers | [KhronosGroup/Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | `27673755cc88467e5d201001df7152475275a97f` | Apache-2.0 |
| Volk | [zeux/volk](https://github.com/zeux/volk) | `74227e5643a11e91c2c804c1fb06bbd3ce8b7ebe` | MIT |

Os headers Vulkan e os arquivos de Volk usados pelo projeto estão reduzidos aos arquivos necessários para compilar o backend compute neste momento. Os avisos de licença acompanham cada diretório; o aviso dos Vulkan-Headers identifica as licenças Apache-2.0/MIT e aponta para os textos integrais padrão.

O shader de GEMV está em `shaders/quantized_gemv.comp`; o array SPIR-V incluído no código é regenerado com `scripts/compile_vulkan_shader.ps1` e um binário `glslang` compatível. O build normal não precisa compilar GLSL. A execução requer o loader Vulkan e um driver com suporte compute.
