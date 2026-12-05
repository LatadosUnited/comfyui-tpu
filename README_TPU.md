# comfyui-tpu

ComfyUI atual rodando em **Google TPU**, pensado para a **TPU v5e-8 do Kaggle**. Há dois backends:

| Opção | Backend | Estado |
|---|---|---|
| `--tpu` | [TorchTPU](https://github.com/google-pytorch/torch_tpu) (`torch_tpu`): PyTorch nativo em TPU, modo eager como CUDA. Suporta v5e, v5p, v6e e v7. | **Recomendado.** O Google valida diffusers, FLUX e WAN nele. |
| `--xla`, `--xla-spmd` | PyTorch/XLA (`torch_xla` 2.9) | Descontinuado; o Google arquivou o repositório em 15/11/2026. Fica como alternativa. |

O código específico de cada backend está em [comfy/torch_tpu_utils.py](comfy/torch_tpu_utils.py) e [comfy/xla_utils.py](comfy/xla_utils.py). O resto do ComfyUI só ganhou ganchos pequenos em `comfy/cli_args.py`, `comfy/model_management.py`, `comfy/samplers.py` e `main.py`.

> **Experimental:** a integração foi verificada com backends simulados (veja "Testes"), mas ainda não rodou numa TPU de verdade.

## Kaggle

Abra [kaggle/comfyui_tpu_kaggle.ipynb](kaggle/comfyui_tpu_kaggle.ipynb) no Kaggle, escolha *Accelerator: TPU VM v5e-8* e ligue a internet. Como o repositório é privado, salve também um token de leitura do GitHub nos Secrets do Kaggle com o nome `GITHUB_TOKEN`. O notebook faz o seguinte:
- cria um ambiente com Python 3.12, porque o TorchTPU pede 3.11 ou mais novo;
- instala o backend escolhido;
- baixa os modelos;
- inicia o ComfyUI;
- abre um túnel cloudflared para a interface web, ou deixa você gerar pela API.

O Kaggle já restringiu notebooks que expõem interfaces web por túnel. Confira os termos antes de usar `TUNNEL = "cloudflared"`.

## Instalação manual (Linux x86-64)

```bash
# TorchTPU (recomendado)
pip install torch_tpu torchvision --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python main.py --tpu --tpu-fuse

# PyTorch/XLA (alternativa)
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
pip install "torch_xla[tpu]==2.9.0"
python main.py --xla
```

## Opções

| Opção | O que faz |
|---|---|
| `--tpu` | Usa o TorchTPU, com um dispositivo TPU por processo. |
| `--tpu-device N` | Escolhe o chip deste processo. Para usar os 8 chips, rode 8 ComfyUI, cada um com `--tpu-device` e `--port` próprios. |
| `--tpu-fuse` | Agrupa operações eager em blocos compilados maiores (`TORCH_TPU_DEFER_AND_FUSE=1`). |
| `--tpu-cache-dir DIR` | Cache persistente de compilação do TorchTPU. Aceita pasta local ou `gs://`. |
| `--tpu-vram-gb N` | Sobrescreve o tamanho da HBM que o ComfyUI assume. |
| `--xla` | Usa o PyTorch/XLA em um chip. |
| `--xla-spmd` | Usa o PyTorch/XLA em todos os chips, dividindo o lote entre eles. |
| `--xla-shard-weights` | Com `--xla-spmd`, divide também os pesos do modelo de difusão (estilo FSDP). |
| `--xla-cache-dir DIR` | Cache de compilação do XLA. `none` desliga. |
| `--xla-vram-gb N` | Memória por dispositivo, se ela não puder ser consultada (padrão 16 GB). |
| `--xla-debug-metrics` | Mostra as métricas do PyTorch/XLA depois de cada prompt. |

## Comportamento em TPU (os dois backends)

- **Tipos de dado:** UNet, text encoder, VAE e LoRA usam bf16, que a TPU calcula nativamente. Pesos fp8 são convertidos para bf16 na hora do cálculo. Não há cálculo em fp16, fp8 ou int8.
- **Atenção:** usa o `scaled_dot_product_attention` do PyTorch.
- **Desligados:** DynamicVRAM (comfy-aimdo), memória fixada e streams assíncronos. Todos são exclusivos de CUDA ou ROCm.
- **Falta de memória:** erros `RESOURCE_EXHAUSTED` contam como OOM. Assim as recuperações do ComfyUI, como o VAE em blocos, funcionam.
- **Memória no TorchTPU:** o total vem de `torch.tpu.get_device_properties().hbm_bytes_per_device`. O uso vem de `torch.accelerator.memory_stats` quando o TorchTPU informa. Quando não informa, ele é estimado pelos modelos que o ComfyUI carregou.
- **Grafos no PyTorch/XLA:** o grafo é cortado (`torch_xla.sync()`) a cada avaliação do modelo no sampler. No modo SPMD, a entrada do modelo de difusão é dividida pelo lote quando o lote é divisível pelo número de chips.

## Desempenho

- A primeira execução de cada combinação de modelo, resolução, lote ou sampler compila as operações. As seguintes reaproveitam a compilação. Mantenha a resolução fixa e guarde o cache de compilação entre sessões.
- No `--xla-spmd` com 8 chips, use `batch_size` 4: com CFG o lote dobra para 8, um por chip.

## Limitações

- Custom nodes e modelos com caminhos só para CUDA (`.cuda()`, `torch.cuda.*`, kernels próprios) não funcionam.
- `--tpu-device` com vários processos usa as variáveis de ambiente da libtpu para limitar cada processo a um chip. Isso ainda não foi testado.
- No `--xla-spmd`, o modelo precisa caber em um chip na hora de carregar (16 GB na v5e).
- Não há builds do TorchTPU nem do PyTorch/XLA para Windows ou macOS.

## Testes

```bash
python -m pytest tests-unit/comfy_test/tpu_backends_mock_test.py
```

Os testes usam `torch_tpu` e `torch_xla` falsos. Eles verificam a escolha do dispositivo, os tipos de dado, a contagem de memória, as variáveis de ambiente, os cortes de grafo e as anotações SPMD. Não medem desempenho nem conferem se as operações de cada modelo rodam na TPU. Para isso, rode o notebook com SDXL.

## Atualizando a partir do ComfyUI

```bash
git fetch upstream
git merge upstream/master
python -m pytest tests-unit/comfy_test/tpu_backends_mock_test.py
```
