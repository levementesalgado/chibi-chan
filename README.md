# chibi-chan

Sistema de conversa e entretenimento com personalidade própria (multi-orgãos): modelos
pequenos treinados do zero em português, cada um com uma especialidade, com inferência
em Rust e controle de modelo Inochi2D.

- Identidade e checklist: [`docs/CHIBI_CHAN.md`](docs/CHIBI_CHAN.md)
- Arquitetura: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Registro de órgãos: [`configs/organs.yaml`](configs/organs.yaml)
- Execução remota: Muse (gerenciador de máquinas), operada por Lynnq-tan

## Órgãos de conversa (inicial)

`conversa.nucleo` (100M–900M) + `conversa.social`, `conversa.roleplay`,
`conversa.curiosidade`, `conversa.emocional` (10M–90M cada), mais os controles
`controle.movimento`, `controle.sentimento`, `controle.entropia`, o roteador e a
memória/RAG. No piso de 2 GB, 1 órgão de conversa ativo por turno.

## Corpus de conversa sintético (sem dados de terceiros)

O corpus principal agora é **puro diálogo PT-BR** focado em conversa, anime e moe
(`chibi-chan`): 150 mil diálogos sintéticos determinísticos gerados pelo próprio repo +
reforço de ~5 mil variações dos diálogos CC0 em `train/data/cc0/` (estilo Kyaa, kaomoji e
risadinhas aplicado por fora). Sem Wikipedia/Carolina nem scraping:

```bash
.venv/bin/python train/scripts/make_chat_corpus.py --examples 150000
.venv/bin/python train/scripts/train_tokenizer.py --vocab 16384 --corpus data/processed/chat_corpus.txt
.venv/bin/python train/scripts/tokenize_corpus.py --corpus data/processed/chat_corpus.txt
.venv/bin/python train/scripts/train_lm.py --preset poc --steps 1800 --batch-size 2 \
  --max-seq-len 128 --out artifacts/chat_poc_v2
.venv/bin/python train/scripts/export_model.py artifacts/chat_poc_v2/checkpoint.pt --out artifacts/chat_model
bash ui/run.sh                                  # usa artifacts/chat_model automaticamente
```

Formato de treino (uma conversa por linha, `eos` entre exemplos):

```
<|persona|> ... <|estado|> animada <|turno_usuario|> oi <|turno_assistente|> Oiii~! ...
```

O runtime Rust monta exatamente esse template ao receber a mensagem do usuário. A
Carolina (`fetch_carolina.py`/`prepare_corpus.py`) continua no repo só como corpus
opcional de texto geral.

## Estado atual

Etapa 1 (prova de pipeline, **não** é o modelo real):

- [x] Estrutura de pastas do repo
- [x] Amostra do corpus Carolina (13 shards, ~54 MB gz → 256k parágrafos, ~91 MB, ~21,3M tokens)
- [x] Tokenizer BPE ByteLevel em PT, vocab 16.384, com tokens especiais reservados
- [x] `ChibiLM`: decoder-only com RMSNorm, SwiGLU, RoPE, GQA, sliding window opcional, embeddings amarrados
- [x] Tokenização do corpus e smoke test de treino em CPU (`smoke`, ~2,8M params)

Ambiente de desenvolvimento: sem GPU, ~7,5 GB RAM, ~14 GB livres em `/home`.
Treinar 300–500M de verdade aqui não é viável; o smoke serve para validar o pipeline.

## Comandos

```bash
cd ~/repo/chibi-chan
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r train/requirements.txt

# dados
.venv/bin/python train/scripts/fetch_carolina.py
.venv/bin/python train/scripts/prepare_corpus.py
.venv/bin/python train/scripts/train_tokenizer.py --vocab 16384
.venv/bin/python train/scripts/tokenize_corpus.py

# smoke test de treino (~36 s)
.venv/bin/python train/scripts/train_lm.py --preset smoke --steps 50 --out artifacts/smoke

# presets: smoke 2,8M | tiny 8,6M | poc 18,9M | mid 44,6M | large 97,9M
# ex. na máquina remota (4 cores AVX-512, 7,8 GiB):
.venv/bin/python train/scripts/train_lm.py --preset mid --steps 2000 \
  --batch-size 2 --grad-accum 16 --grad-checkpointing --out artifacts/mid
```

Artefatos gerados (fora do git): `data/raw/`, `data/processed/`, `artifacts/`.

## Rodando na Muse (via GitHub)

A Muse baixa o repositório e executa; `data/`, `artifacts/` e `.venv/` ficam fora do
git. Na máquina remota:

```bash
bash train/scripts/muse.sh setup    # venv + corpus Carolina + tokenizer + tokens
bash train/scripts/muse.sh bench    # 20 steps de poc/mid/large, mede tok/s
bash train/scripts/muse.sh train --preset mid --steps 2000 \
  --batch-size 2 --grad-accum 16 --grad-checkpointing --out artifacts/mid
```

Requisitos na Muse: Python >= 3.10, acesso à internet para baixar do Hugging Face, e
disco livre (~1–2 GB para a amostra atual + checkpoints). Se a Muse não tiver internet,
é preciso subir o corpus manualmente ou usar um espelho.

## Protótipo de interface (Swing + Rust via Panama/FFM)

Interface/fluxo mínimo com inferência real do `ChibiLM` em Rust (o texto vem do modelo
pequeno treinado; estados/órgão ainda são heurísticos de protótipo):

```bash
.venv/bin/python train/scripts/export_model.py artifacts/poc_ui/checkpoint.pt \
  --out artifacts/poc_ui                      # gera model.safetensors + config.json + tokenizer.json
bash ui/run.sh                                  # abre a janela (Swing Metal padrão, C2 + ZGC)
SMOKE=1 bash ui/run.sh                          # testa só a ponte FFM e imprime JSON
bash ui/run.sh /caminho/do/modelo               # diretório com safetensors/config/tokenizer
```

- `infer/src/lib.rs`: cdylib Rust com ABI C (`lynnq_open`, `lynnq_generate`, `lynnq_close`,
  `lynnq_free_string`); devolve JSON `{reply, organ, model, backend, estado:{sentimento, movimento, entropia}}`.
  `backend` é `real` quando carregou um modelo; diretório vazio cai no mock de fluxo.
- `infer/src/model.rs`: forward decoder-only em Rust puro (RMSNorm, RoPE intercalado, GQA,
  SwiGLU, KV cache) + amostragem top-k/temperatura. Validado contra os logits do PyTorch.
- `ui/src/ChibiNative.java`: chamada direta via `java.lang.foreign` (sem HTTP/JNI).
- `ui/src/ChibiUI.java`: chat + painel de estado (órgão ativo, sentimento, movimento,
  entropia, memória) e uma cara desenhada no lugar do Inochi2D. Visual no Metal padrão.
- Flags da JVM: `-XX:+UseZGC -XX:+TieredCompilation --enable-native-access=ALL-UNNAMED`.

## Próximos passos

- Runtime Rust mínimo + formato de exportação de pesos.
- Dados de conversa/persona em PT (reais com licença ou sintéticos).
- Rede de segurança de eval (coerência, persona, sanidade) e depois especialistas de controle.
