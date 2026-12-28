# chibi-chan no Kaggle

Pacote pronto para treinar `conversa.nucleo` no Kaggle com GPU T4 x2.

## Como rodar

1. Crie conta no Kaggle e verifique o telefone para liberar GPU.
2. Crie um notebook novo, importe `chibi-chan-kaggle.ipynb` desta pasta.
3. Em Settings, escolha Accelerator GPU T4 x2 e ligue Internet.
4. Rode todas as células. O notebook clona o repositório, baixa a amostra Carolina, treina o tokenizer, tokeniza e treina o preset `large`, perto de 100M de parâmetros.
5. Checkpoint retomável fica em `/kaggle/working/chibi-conversa/checkpoint.pt`. Se a sessão cair, rode de novo que ele retoma do passo salvo.
6. No fim, baixe `chibi-conversa.zip` da saída do notebook. Dentro vão checkpoint, `conversa-nucleo.safetensors`, metadados e tokenizer.

## Presets

- `poc`: prova rápida.
- `mid`: perto de 45M.
- `large`: perto de 100M, padrão recomendado para a primeira conversa.
- `nucleo300`: perto de 300M, só depois que o pipeline passar, com mais tempo e checkpoint frequente.

## Limite honesto

Corpus Carolina é texto geral em português, não conversa com persona. Este treino prova língua e pipeline. Persona, diálogo e sanidade pedem corpus de conversa depois.

Pesos não vão para o GitHub a partir do Kaggle sozinhos. Baixe o zip e suba, ou mande o arquivo para a Lynnq-tan subir no repositório.
