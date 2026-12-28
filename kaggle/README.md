# chibi-chan no Kaggle

Pacote pronto para treinar `conversa.nucleo` no Kaggle com GPU T4 x2.

## Como rodar

1. Crie conta no Kaggle e verifique o telefone para liberar GPU.
2. Crie um notebook novo, importe `chibi-chan-kaggle.ipynb` desta pasta.
3. Em Settings, escolha Accelerator GPU T4 x2 e ligue Internet.
4. Rode todas as células. O notebook clona o repositório, baixa a amostra Carolina, treina o tokenizer, tokeniza e treina o preset `large`, perto de 100M de parâmetros.
   - A célula de instalação usa `kaggle/requirements.txt` (sem `torch`): o Kaggle já vem com PyTorch CUDA, e o `train/requirements.txt` aponta para o índice CPU, o que desligaria a GPU.
   - O treino usa 1 GPU (não há DDP); a segunda T4 fica ociosa.
5. Checkpoint retomável fica em `/kaggle/working/chibi-conversa/checkpoint.pt` (modelo + otimizador + scaler + passo). Dentro da mesma sessão, rodar de novo retoma do passo salvo; se a sessão morrer, é preciso subir de volta o zip/checkpoint salvo como output antes de retomar.
6. No fim, baixe `chibi-conversa.zip` da saída do notebook. Dentro vão checkpoint, `conversa-nucleo.safetensors`, metadados e tokenizer.
7. Sessão de GPU do Kaggle tem limite de tempo (≈9–12 h); 8000 steps do `large` podem não caber numa sessão só. Comece com `--steps 2000` para validar e use `--save-every 500` para não perder progresso.

## Presets

- `poc`: prova rápida.
- `mid`: perto de 45M.
- `large`: perto de 100M, padrão recomendado para a primeira conversa.
- `nucleo300`: perto de 300M, só depois que o pipeline passar, com mais tempo e checkpoint frequente.

## Limite honesto

Corpus Carolina é texto geral em português, não conversa com persona. Este treino prova língua e pipeline. Persona, diálogo e sanidade pedem corpus de conversa depois.

Pesos não vão para o GitHub a partir do Kaggle sozinhos. Baixe o zip e suba, ou mande o arquivo para a Lynnq-tan subir no repositório.
