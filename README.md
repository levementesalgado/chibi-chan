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

Etapa 1 concluída (protótipo funcional):

- [x] Corpus sintético de conversa/anime/moe em PT-BR + reforço CC0 (~155k exemplos, ~12,9M tokens)
- [x] Tokenizer BPE ByteLevel próprio (16.384, tokens especiais de persona/estado/turno)
- [x] `ChibiLM`: decoder-only com RMSNorm, SwiGLU, RoPE, GQA, sliding window opcional, embeddings amarrados
- [x] Treino do preset `poc` (~18M) no corpus de conversa (`artifacts/chat_poc_v2`) e exportação para o runtime
- [x] Inferência real em Rust (`infer/src/model.rs`: safetensors, tokenizer, KV cache, top-k/temperatura)
- [x] Ponte Java↔Rust via Panama/FFM e UI Swing (Metal padrão) com painel de estados
- [x] Pacote Kaggle atualizado (corpus de conversa + export `model.safetensors`/`config.json`/`tokenizer.json`)
- [ ] Mais steps/qualidade de conversa, avaliação de persona/sanidade, especialistas de controle e memória RAG

## Comandos

```bash
cd ~/repo/chibi-chan
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r train/requirements.txt

# corpus de conversa + tokenizer + tokens
.venv/bin/python train/scripts/make_chat_corpus.py --examples 150000
.venv/bin/python train/scripts/train_tokenizer.py --vocab 16384 --corpus data/processed/chat_corpus.txt
.venv/bin/python train/scripts/tokenize_corpus.py --corpus data/processed/chat_corpus.txt

# treino no presets: smoke | tiny | poc | mid | large
.venv/bin/python train/scripts/train_lm.py --preset poc --steps 1800 --batch-size 2 \
  --max-seq-len 128 --out artifacts/chat_poc_v2
.venv/bin/python train/scripts/export_model.py artifacts/chat_poc_v2/checkpoint.pt --out artifacts/chat_model

# a máquina remota (4 cores AVX-512, 7,8 GiB):
.venv/bin/python train/scripts/train_lm.py --preset mid --steps 2000 \
  --batch-size 2 --grad-accum 16 --grad-checkpointing --out artifacts/mid
```

Artefatos gerados (fora do git): `data/raw/`, `data/processed/`, `artifacts/`.

## Rodando na Muse (via GitHub)

A Muse baixa o repositório e executa; `data/`, `artifacts/` e `.venv/` ficam fora do
git. O corpus CC0 (`train/data/cc0/`) vai junto no clone. Na máquina remota:

```bash
bash train/scripts/muse.sh setup    # venv + corpus de conversa + tokenizer + tokens
bash train/scripts/muse.sh bench    # 20 steps de poc/mid/large, mede tok/s
bash train/scripts/muse.sh train --preset mid --steps 2000 \
  --batch-size 2 --grad-accum 16 --grad-checkpointing --out artifacts/mid
```

Requisitos na Muse: Python >= 3.10 e disco livre (~1–2 GB para corpus/checkpoints). O
`setup` só precisa de internet para instalar dependências (requirements) se o `.venv`
ainda não existir; o corpus é gerado localmente.

## Protótipo de interface (Swing + Rust via Panama/FFM)

Interface/fluxo mínimo com inferência real do `ChibiLM` em Rust (o texto vem do modelo
pequeno treinado; estados/órgão ainda são heurísticos de protótipo):

```bash
.venv/bin/python train/scripts/export_model.py artifacts/chat_poc_v2/checkpoint.pt \
  --out artifacts/chat_model                 # gera model.safetensors + config.json + tokenizer.json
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

- Mais treino/avaliação de coerência e persona (eval próprio de sanidade).
- Especialistas de controle (movimento, sentimento, entropia) e roteador treinado.
- Memória RAG (embedding pequeno) + KV cache curto.
- Exportar/integrar com Inochi2D no lugar da cara desenhada.
