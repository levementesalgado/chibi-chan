# chibi-chan no Kaggle

Pacote pronto para treinar `conversa.nucleo` no Kaggle com GPU T4 x2, retomável e já
exportando no formato que o runtime Rust carrega.

## Como rodar

1. Crie conta no Kaggle e verifique o telefone para liberar GPU.
2. Importe `chibi-chan-kaggle.ipynb` desta pasta num notebook novo.
3. Em Settings, escolha Accelerator GPU T4 x2 e ligue Internet.
4. Rode todas as células. O notebook clona o repositório, gera o *corpus sintético de
   conversa/anime/moe + reforço CC0* (`train/scripts/make_chat_corpus.py`), treina o
   tokenizer, tokeniza e treina o preset `large` (~96M params) nas **2 GPUs T4 com
   DDP** via `torchrun --standalone --nproc_per_node=2`.
   - A célula de instalação usa `kaggle/requirements.txt` (sem `torch`): o Kaggle já vem
     com PyTorch CUDA; o `train/requirements.txt` aponta para o índice CPU e desligaria a
     GPU.
   - O treino usa as 2 GPUs (DDP/NCCL); `--batch-size 8 --grad-accum 8` é **por GPU**,
     então o batch efetivo global é 128 sequências por step (262M tokens em 4000 steps).
   - `--grad-checkpointing` mantém o consumo dentro dos 15 GB de cada T4.
5. Checkpoint retomável fica em `/kaggle/working/chibi-conversa/checkpoint.pt` (modelo +
   otimizador + scaler + passo). Na mesma sessão, rodar de novo retoma do passo salvo; se
   a sessão morrer, suba o zip/checkpoint salvo como input antes de retomar.
6. No fim, baixe `chibi-conversa.zip`. Dentro vai **o diretório pronto para o runtime**:
   `model.safetensors`, `config.json`, `tokenizer.json`, `checkpoint.pt`,
   `train_meta.json`.
7. Sessão de GPU do Kaggle tem limite (~9–12 h). 4000 steps globais do `large`
   (262M tokens ≈ 20 épocas do corpus de 12,9M) devem levar ~3 h nas 2 T4; comece com
   `--steps 1000` se quiser validar rápido e use `--save-every 500`.
   Sem torchrun o script também roda em 1 GPU, mas aí dobre `--steps` para ver o mesmo
   total de tokens (e o tempo dobra).

## Presets

- `poc`: ~18M (vocab de conversa), prova rápida.
- `mid`: ~45M.
- `large`: ~100M, padrão recomendado para a primeira conversa.
- `nucleo300`: ~300M, só depois que o pipeline passar, com mais tempo e checkpoint
  frequente.

## Limite honesto

O corpus é sintético (templates combinatórios) + ~5 mil variações de diálogos CC0. Ele
ensina formato de chat, persona, vocabulário moe/anime e estilo, mas não é conhecimento
factual amplo; a coerência fina depende de mais steps/dados variados. Para usar o modelo
localmente, descompacte e rode `bash ui/run.sh /caminho/chibi-conversa`.
