# Qwen4-35B-A3B local numa RX 9060 XT 16 GB (Radiance)

Scripts e configuração para rodar o **Qwen4-35B-A3B** localmente numa **AMD Radeon RX 9060 XT de 16 GB**, com o motor [Radiance](https://codeberg.org/StillDeadcode/radiance) em Docker.
O resultado é **~145 tok/s com 256K de contexto** numa placa de entrada, com API compatível com a OpenAI e a Anthropic.

Os modelos não estão neste repositório. Baixe-os do Hugging Face com os scripts de download (veja [Modelos](#modelos)).

**Quer que um agente de IA instale para você?** Peça a ele: "Siga o arquivo AGENTS.md deste repositório". O [AGENTS.md](AGENTS.md) tem os passos exatos, com conferências e o que fazer em cada erro.

## Plataformas

| Sistema e GPU | Motor | Onde | Estado |
|---|---|---|---|
| Linux + AMD RDNA4 (RX 9060/9070, R9700) | Radiance em Docker | raiz deste repositório | Testado: ~145 tok/s |
| Windows 11 + AMD RDNA4 | [Brilliance](https://github.com/adamczhang/Brilliance) (Radiance nativo para Windows) | [seção Windows](#windows--amd-rdna4-brilliance) | Não testado por mim |
| macOS (Apple Silicon), Windows ou Linux com NVIDIA, Intel ou outra AMD | llama.cpp | [`llamacpp/`](#macos-windows-e-outras-gpus-llamacpp) | Testado só no Linux (Vulkan): ~35–44 tok/s |

O Radiance é muito mais rápido nesta placa: tem kernels próprios para RDNA4, a quantização IQ4R e o drafter DFlash2. Se você tem uma placa RDNA4, use o Radiance (Linux) ou o Brilliance (Windows).

## Resultados

Velocidade de geração (decode) nesta máquina, por script e opção de início. Medição de 2026-12-14.

### Radiance (Linux + AMD RDNA4)

| Comando | Modelo | Imagens | Contexto | Decode (tok/s) |
|---|---|---|---|---|
| `./start.sh --api --no-images` | IQ4R | não | 256K | 144 |
| `./start.sh --api --no-images 128k` | IQ4R | não | 128K | 143 |
| `./start.sh --api --no-images 64k` | IQ4R | não | 64K | 146 |
| `./start.sh --api --no-images 32k` | IQ4R | não | 32K | 143 |
| `./start.sh --api --no-images 16k` | IQ4R | não | 16K | 149 |
| `./start.sh --api --no-images --low-ram` | IQ4R | não | 256K | 139 |
| `./start.sh --api` | IQ4R | sim | 256K | 135 |
| `./start.sh --webui` | IQ4R + Open WebUI | sim | 256K | 148 |
| `./start.sh --audio` | IQ4R + Open WebUI + Whisper | sim | 256K | 152 |
| `./start.sh --api --no-images --parallel 3 --context 128k` | IQ4R | não | 3 × 128K | 85 por agente, 255 no total |
| `./start.sh --api --no-images --parallel 4` | IQ4R | não | 4 × 64K | 81 por agente, 325 no total |
| `./start.sh --api --no-images 512k` | IQ4R | não | 512K | 145 |
| `./start.sh --api --no-images 1024k` | IQ4R, cache i4r | não | 1M | 120 |
| `./start.sh --api --no-images --quality` | IQ5R | não | 256K | 109 |
| `./start.sh --api --quality` | IQ5R | sim | 256K | 108 |
| `./start.sh --webui --quality` | IQ5R + Open WebUI | sim | 256K | não medido |
| `./start.sh --audio --quality` | IQ5R + Open WebUI + Whisper | sim | 256K | não medido |
| `./start.sh --api --no-images --parallel 3 --context 128k --quality` | IQ5R | não | 3 × 128K | não medido |
| `./start.sh --api --no-images --parallel 4 --quality` | IQ5R | não | 4 × 64K | não medido |

### llama.cpp (Vulkan, a mesma placa)

| Comando | Modelo | Imagens | Contexto | Decode (tok/s) |
|---|---|---|---|---|
| `./llamacpp/start.sh fast` | UD-Q4_K_XL | não | 256K | 37 |
| `./llamacpp/start.sh fast 128k` | UD-Q4_K_XL | não | 128K | 42 |
| `./llamacpp/start.sh fast 64k` | UD-Q4_K_XL | não | 64K | não medido |
| `./llamacpp/start.sh fast 32k` | UD-Q4_K_XL | não | 32K | não medido |
| `./llamacpp/start.sh fast 16k` | UD-Q4_K_XL | não | 16K | não medido |
| `./llamacpp/start.sh fast 64k --images` | UD-Q4_K_XL + mmproj | sim | 64K | não medido |
| `./llamacpp/start.sh agents` | UD-Q4_K_XL | não | 3 agentes, 256K somados | não medido |
| `./llamacpp/start.sh quality` | UD-Q6_K_XL | não | 256K | não medido (modelo não baixado) |
| `./llamacpp/start.sh uncensored` | Q4_K_M sem censura | não | 256K | não medido (modelo não baixado) |

- Método: respostas de 512 tokens, raciocínio desligado, média de 4 respostas (`./benchmark.sh`). Com vários agentes, os pedidos são simultâneos e o valor é por agente.
- Cada resposta varia de ~10 % a ~15 % em torno da média. Diferenças menores que isso não são significativas.
- No Radiance, o contexto quase não muda a velocidade com prompts curtos: os experts que vão para a RAM são os menos usados. No perfil de 1M, o cache i4r e os experts no disco baixam a velocidade para ~120 tok/s.
- No llama.cpp, menos contexto deixa mais experts na VRAM: 42 tok/s com 128K, contra 37 tok/s com 256K. As linhas "não medido" ficaram para depois.
- Teste needle: o modelo recuperou uma palavra-código num prompt de 215K tokens (prefill de ~3.900 tok/s) e, no perfil de 1M, num prompt de 876.350 tokens (prefill de ~3.000 tok/s, 290 s).
- No perfil de 1M, um prompt de 980K tokens falhou ("the KV pool cannot hold it"). Use prompts de até ~880K tokens.

## Máquina testada

| Item | Valor |
|---|---|
| GPU | AMD Radeon RX 9060 XT 16 GB (RDNA4, gfx1200, 320 GB/s), PCIe 4.0 x16 |
| RAM | 30 GB |
| Disco | NVMe (~6 GB/s) |
| Sistema | Ubuntu 26.04, kernel 7.0, Docker 29. O ROCm não precisa estar instalado: a imagem do Radiance traz o ROCm. |

Outras placas RDNA4 (RX 9070, RX 9070 XT, R9700) devem funcionar. Com mais VRAM, os valores de `host-pool-mib` mudam.

## Como funciona

O Qwen4-35B-A3B é um modelo MoE: 35B parâmetros no total, mas só ~3B ativos por token. Os pesos (~21 GiB sem a tabela n-gram) não cabem em 16 GB de VRAM. As otimizações principais são:

1. **Experts divididos entre VRAM e RAM** (`placement: expert_tiered`). Os experts mais usados ficam na VRAM, e os outros ficam na RAM fixada (pinned). Nenhum expert pode ficar no disco: com 6 GiB no disco, a velocidade cai para ~7 tok/s.
2. **Pool de RAM do tamanho exato** (`host-pool-mib: 9600`, `copyless-residents: false`). Isso guarda só os experts que não cabem na VRAM, sem uma cópia completa. Resultado: ~6 GB de RAM a menos, com a mesma velocidade.
3. **Tabela n-gram no NVMe** (`ngram-placement: disk`): os 19 GiB dessa tabela não ocupam RAM.
4. **Decodificação especulativa com DFlash2** (`num-speculative-tokens: 3`, `draft-window: adaptive`). O DFlash2 só aceita 1, 3 ou 7, e o 3 foi o mais rápido.
5. **Cache de contexto em 8 bits** (`kv-cache-dtype: i8`): 256K de contexto em 2,81 GiB de VRAM.
6. **Ajuste automático à RAM livre**: o `start.sh` mede a RAM e, se ela falta, reduz o contexto antes de mandar experts para o disco. Uma VRAM livre de KV recebe mais experts.
7. **Perfis só de texto** (`mm-max-patches: 0`): a torre de visão sai da VRAM, e os experts ganham ~0,85 GiB.
8. **Multiagentes**: `--parallel N` divide os 256K de contexto entre N agentes, para manter o mesmo cache na VRAM. `checkpoint-draft-window: true` deixa cada turno de agente ~30 % mais rápido.
9. **CPU em modo `performance`** (`./cpu-performance-mode.sh`).

Os detalhes, as medições e as pesquisas estão em [DOCUMENTATION.md](DOCUMENTATION.md).

## Requisitos (Linux + AMD)

- Linux com Docker, e o usuário no grupo `docker`.
- GPU AMD RDNA4 com `/dev/kfd` e `/dev/dri`.
- ~16 GB de RAM livre para o perfil rápido, ~20 GB para o perfil de qualidade.
- `curl` e `jq`.
- Para baixar os modelos: `curl`.
- Disco: ~44 GB para cada modelo.

## Modelos

Os modelos não estão neste repositório. Baixe-os com o script, ou pelos links diretos abaixo. Salve todos os arquivos na pasta `models/`. Para o GGUF, mantenha a subpasta (`models/UD-Q4_K_XL/`).

```bash
./download-models.sh uncensored           # Linux e macOS
.\download-models.ps1 gguf-uncensored     # Windows
```

O script aceita vários nomes de uma vez: `fast`, `quality`, `uncensored`, `gguf-fast`, `gguf-quality`, `gguf-uncensored` e `gguf-images`.

### Radiance (Linux e Windows com AMD RDNA4)

| Versão | Nome no script | Tamanho | Link direto | Página |
|---|---|---|---|---|
| Normal, rápida | `fast` | 42,8 GB | [qwen4-35b-a3b-iq4r-v4-df2-mlfix.rad](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2-MultilingualFix/resolve/main/qwen4-35b-a3b-iq4r-v4-df2-mlfix.rad) | [davetha](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2-MultilingualFix) |
| Normal, qualidade máxima | `quality` | 47,5 GB | [qwen4-35b-a3b-iq5r-v4-df2.rad](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/resolve/main/qwen4-35b-a3b-iq5r-v4-df2.rad) | [StillDeadcode](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4) |
| Sem censura (padrão) | `uncensored` | 42,8 GB | [qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2/resolve/main/qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad) | [davetha](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2) |

### GGUF (llama.cpp: macOS, Windows e outras GPUs)

| Versão | Nome no script | Tamanho | Links diretos | Página |
|---|---|---|---|---|
| Normal, rápida | `gguf-fast` | 36,2 GB | [parte 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) e [parte 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf), em `models/UD-Q4_K_XL/` | [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Normal, qualidade | `gguf-quality` | 52,2 GB | [parte 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf) e [parte 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf), em `models/UD-Q6_K_XL/` | [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Sem censura (padrão) | `gguf-uncensored` | 37,3 GB | [modelo Q4_K_M](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf) e [MTP](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf), em `models/` | [OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) |
| Visão (imagens), opcional | `gguf-images` | 0,9 GB | [mmproj-F16.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf), em `models/` | [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

A versão sem censura remove as recusas do modelo (técnica *abliteration*). Ela não tem a correção multilíngue. Use-a com responsabilidade.

## Início rápido

O assistente interativo confere a máquina, instala o que falta (com a sua confirmação), baixa o modelo, liga o servidor e abre a página no navegador:

| Sistema | Comando |
|---|---|
| Linux e macOS | `./setup.sh` |
| Windows (PowerShell) | `.\setup.ps1` |

Para fazer os passos à mão (Linux + AMD RDNA4):

```bash
git clone https://github.com/pedrohrqe/qwen4-local-rx9060xt.git
cd qwen4-local-rx9060xt
./download-models.sh uncensored
./start.sh --api --no-images
./benchmark.sh
```

- API: `http://127.0.0.1:8000/v1` (OpenAI) e `http://127.0.0.1:8000/v1/messages` (Anthropic). O nome do modelo é `qwen4`. Qualquer API key funciona.
- Open WebUI (chat no navegador): `http://127.0.0.1:3000`.
- Para desligar o raciocínio num pedido, envie `"chat_template_kwargs": {"enable_thinking": false}`.
- A primeira carga demora mais, porque o Radiance compila os kernels em `cache/`.

## Como ligar

Rode `./start.sh` num terminal. O script faz estas perguntas:

1. Velocidade (IQ4R) ou qualidade (IQ5R).
2. Qual modelo: sem censura, Swift ou original.
3. Uso: só a API, chat no navegador ou chat com voz.
4. Imagens: sim ou não.
5. Agentes ao mesmo tempo: 1, 3 ou 4 (só na API).
6. Contexto máximo: de 32K a 1M (só com 1 agente).

Antes de ligar, o script mostra o comando para repetir a escolha sem as perguntas. No fim, ele abre no navegador o painel do Radiance, com os dados do modelo: `http://127.0.0.1:8000/dashboard`. Cada início troca a configuração anterior. As velocidades estão na seção "Resultados".

| Modelo | Opção | Velocidade | RAM livre | Download |
|---|---|---|---|---|
| IQ4R sem censura (padrão) | `--model uncensored` | ~145 tok/s | ~16 GB | `./download-models.sh uncensored` |
| Swift-Qwen4 IQ6R sem censura: pensa menos, melhor em código e agentes | `--model swift` ou `--swift` | ~85 a 103 tok/s (só texto) | ~24 GB | `./download-models.sh swift` |
| IQ4R original, com correção multilíngue | `--model fast` ou `--fast` | ~145 tok/s | ~16 GB | `./download-models.sh fast` |
| IQ5R (~5 bits), mais fiel ao modelo original | `--model quality` ou `--quality` | ~109 tok/s | ~19 a 21 GB | `./download-models.sh quality` |

O IQ5R não é uma versão sem censura. O menu mostra os modelos que faltam baixar.

Comandos diretos, sem as perguntas:

| Uso | Comando |
|---|---|
| API, só texto (opencode, Claude Code) | `./start.sh --api --no-images` |
| API com imagens | `./start.sh --api` |
| Chat no navegador (Open WebUI) | `./start.sh --webui` |
| Chat no navegador com voz (Whisper) | `./start.sh --audio` |
| Orquestrador + 2 subagentes, 3 × 128K. No opencode, use `radiance/qwen4-agentes`. | `./start.sh --api --no-images --parallel 3 --context 128k` |
| 4 agentes, 4 × 64K | `./start.sh --api --no-images --parallel 4` |
| Documentos longos, 512K | `./start.sh --api --no-images 512k` |
| Documentos muito longos, 1M, cache i4r. Precisa de ~17 GB de RAM livre. | `./start.sh --api --no-images 1024k` |

Para usar outro modelo, adicione a opção do modelo: `./start.sh --api --no-images --swift`.

O contexto pode ir no fim: `./start.sh --api --no-images 64k`. Use de 4096 a 1048576 tokens (ou `4k` a `1024k`). Com menos contexto, mais experts ficam na VRAM, e o servidor usa menos RAM.

Se o modelo sem censura não está em `models/` e o modelo `fast` está, o `start.sh` usa o `fast`.

Acima de 512K no total, o `start.sh` troca o cache de contexto de i8 para i4r (4 bits), para o contexto caber na VRAM.

Opções do `start.sh`:

| Opção | Função |
|---|---|
| (nenhuma) | Num terminal, faz as perguntas. Fora de um terminal, liga o chat no navegador. |
| `--menu` | Faz as perguntas |
| `--model M` | Modelo: `uncensored` (padrão), `swift`, `fast` ou `quality` |
| `--webui` | Chat no navegador (Open WebUI), sem as perguntas |
| `--api` | Só a API, sem o Open WebUI |
| `--no-images` | Só texto. Libera ~0,85 GiB de VRAM para os experts. |
| `--context N` ou `N` | Contexto máximo em tokens: 4096 a 1048576, ou com `k` (`64k`). Padrão 262144. |
| `--parallel N` | N pedidos ao mesmo tempo. Sem `--context`, os 256K são divididos entre eles. Com `--context`, o valor é o de cada agente. |
| `--swift`, `--fast`, `--quality`, `--uncensored` | Atalhos de `--model` |
| `--opencast` | Liga o plugin OpenCAST (arquivos em `models/ocast/`). A porta 8081 gera 3 respostas e escolhe a melhor: 6/6 contra 4/6 em 6 problemas de código, mas ~10x mais lento. No opencode: `radiance-ttc/qwen4` |
| `--audio` | Open WebUI com transcrição do microfone (Whisper `small`, CPU) |
| `--low-ram` | Força o modo de pouca RAM |

## Outros scripts

| Script | Função |
|---|---|
| `stop-all.sh` | Para os contêineres e libera a RAM e a VRAM |
| `status.sh` | Mostra o perfil em uso, a VRAM, a RAM e os últimos pedidos |
| `benchmark.sh` | Mede a velocidade. Com `--needle`, faz o teste de ~210K tokens. |
| `cpu-performance-mode.sh` | Põe a CPU em modo `performance` (pede a senha com `pkexec`) |
| `download-models.sh` | Baixa os modelos do Hugging Face |
| `claude-local` | Abre o Claude Code com o modelo local |

## RAM cheia

O `start.sh` mede a RAM disponível antes de ligar o modelo e ajusta a configuração:

| RAM disponível | O que acontece | Velocidade medida |
|---|---|---|
| ~16 GB ou mais | Modo normal | ~145 tok/s |
| ~12,5 GB | Contexto reduzido para 64K | ~146 tok/s |
| ~10,5 GB | Contexto de 32K e 0,5 GiB de experts no NVMe | ~124 tok/s |
| ~9,5 GB | Contexto de 32K e 1,4 GiB de experts no NVMe | ~104 tok/s |
| ~8 GB | 6 GiB de experts no NVMe | ~7 tok/s |
| menos de ~6 GB | O script para e pede para fechar programas | — |

- Para limitar a RAM do modelo, use `QWEN4_RAM_MIB=12000 ./start.sh --api --no-images`.
- Se você passa `--context N`, o script não reduz o contexto.

## Windows + AMD RDNA4 (Brilliance)

O [Brilliance](https://github.com/adamczhang/Brilliance) é o Radiance compilado para Windows 11, sem WSL e sem Docker. Ele usa o mesmo arquivo `.rad` do perfil rápido. O suporte à RX 9060 e à RX 9070 está em *Preview* (testado pela comunidade, não pelos autores). Eu não testei.

1. Baixe o `.zip` do último release em [github.com/adamczhang/Brilliance/releases](https://github.com/adamczhang/Brilliance/releases).
2. Siga a instalação do README do Brilliance.
3. Baixe o modelo [davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2).
4. Use o perfil `qwen4-35b-1card-16g` numa placa de 16 GB. Ele pede um PC com 32 GB de RAM ou mais.

O repositório antigo no Codeberg (`Dad_Vibes/Brilliance`) está arquivado. Use o do GitHub.

## macOS, Windows e outras GPUs (llama.cpp)

A pasta `llamacpp/` roda o mesmo modelo em GGUF ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) com o [llama.cpp](https://github.com/ggml-org/llama.cpp) oficial. Os scripts baixam o binário pronto para a pasta do projeto e não instalam nada no sistema.

| Passo | Linux e macOS | Windows (PowerShell) |
|---|---|---|
| 1. Baixar o llama.cpp | `./llamacpp/install.sh` | `.\llamacpp\install.ps1` |
| 2. Baixar o modelo para `models/` | `./download-models.sh gguf-fast` | `.\download-models.ps1 gguf-fast` |
| 3. Ligar | `./llamacpp/start.sh fast` | `.\llamacpp\start.ps1 fast` |

- O `install` escolhe o binário: Metal no Mac, CUDA se existe `nvidia-smi`, e Vulkan nos outros casos. Para escolher, use `./llamacpp/install.sh rocm` ou `.\llamacpp\install.ps1 -Backend cpu`, por exemplo.
- Se o Windows bloqueia o script, rode `Set-ExecutionPolicy -Scope Process Bypass` antes, na mesma janela.
- A API fica em `http://127.0.0.1:8000/v1`, com o modelo `qwen4`. As integrações abaixo funcionam igual.

| Perfil | Quantização | Download | Uso |
|---|---|---|---|
| `fast` | UD-Q4_K_XL | ~36 GB | 1 agente, 256K |
| `quality` | UD-Q6_K_XL | ~52 GB | 1 agente, 256K |
| `agents` | UD-Q4_K_XL | o mesmo do `fast` | 3 agentes que dividem 256K |
| `--images` | projetor de visão `mmproj-F16` (`gguf-images`) | ~0,9 GB | adicione `--images` (ou `-Images`) ao `start` |

Os experts das primeiras `QWEN4_CPU_MOE` camadas ficam na RAM. O padrão é 28 para uma GPU de 16 GB e 0 no Mac, que tem memória unificada. Com uma GPU de 24 GB, use `QWEN4_CPU_MOE=8`. Se a VRAM acaba, aumente o valor.

As velocidades nesta máquina estão na seção "Resultados" (Vulkan, b13267, MTP com 2 tokens). A Unsloth mede ~91 tok/s num Mac M5 Max e ~175 tok/s numa RTX 5090. Não testei no Mac nem no Windows.

## Integrações

### opencode

Copie o bloco `provider.radiance` de [examples/opencode.json](examples/opencode.json) para o `~/.config/opencode/opencode.json`.

- `radiance/qwen4`: perfis de um agente (256K).
- `radiance/qwen4-agentes`: perfil de orquestrador + 2 subagentes (limite de 128K, igual ao do servidor). Os subagentes usam o mesmo modelo.

### Claude Code

1. Crie o link: `ln -s "$PWD/claude-local" ~/.local/bin/claude-local`.
2. Rode `claude-local`. Ele liga o Radiance, se for preciso, e abre o Claude Code com `claude-local.settings.json`.

O comando `claude` normal não muda.

## Qualidade das quantizações

Dados do autor (StillDeadcode), com o KL em relação ao modelo BF16. Um KL menor significa mais fidelidade ao original, não uma nota de tarefas.

| Quantização | Tamanho | KL médio | RAM livre necessária aqui | Velocidade aqui |
|---|---|---|---|---|
| IQ4R-V4 | 40,5 GiB | 0,0216 | ~16 GB | ~145 tok/s (medido) |
| IQ5R-V4 | 44,3 GiB | 0,0150 | ~20 GB | ~111 tok/s (medido) |
| IQ6R-L-V4 | 48,0 GiB | 0,0130 | ~23,5 GB | ~85–90 tok/s (estimado) |
| IQ8R-V4 | 54,5 GiB | 0,0122 | ~30 GB (não cabe) | — |

Com 30 GB de RAM, o limite prático é o IQ6R-L. Acima dele, os experts vão para o disco e a velocidade cai.

## Limitações

- Uma geração longa bloqueia os outros clientes nos perfis de um agente (`max-num-seqs: 1`).
- O modelo não ouve áudio. O perfil com voz transcreve o microfone com o Whisper do Open WebUI.
- Nenhum motor testado ou pesquisado chega a ~100 tok/s com modelos de 50B ou mais nesta placa. Os detalhes estão em [DOCUMENTATION.md](DOCUMENTATION.md).

## Créditos

- [Radiance](https://codeberg.org/StillDeadcode/radiance), de StillDeadcode: o motor de inferência para RDNA4.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), da equipe Qwen.
- Quantizações: [davetha](https://huggingface.co/davetha) e [StillDeadcode](https://huggingface.co/StillDeadcode).
- Drafter [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), da RadixArk.
- [Brilliance](https://github.com/adamczhang/Brilliance), de Adam Zhang: o Radiance para Windows.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) e os GGUF da [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- [Multilingual-Fix LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), de LPFchan.

Os modelos têm as licenças dos seus autores.
