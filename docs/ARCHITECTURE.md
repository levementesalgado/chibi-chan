# chibi-chan — Documento de Arquitetura

Status: rascunho inicial (dez/2026). Treinamento será detalhado depois.

## 1. Visão

Sistema de conversa e entretenimento com personalidade própria, rodando localmente,
composto por modelos pequenos treinados **do zero em português**, cada um com uma
especialidade única, coordenados por um runtime em Rust que também controla um modelo
Inochi2D (2D) e, futuramente, 3D.

A conversa é **multi-orgãos**: um núcleo de persona/coerência e órgãos especializados
por função conversacional (social, roleplay, curiosidades, emocional), escolhidos pelo
roteador turno a turno.

O alvo não é um assistente factual. O alvo é **coerência, personalidade consistente e
sanidade** em conversa em tempo real.

### Não-objetivos (agora)

- Precisão em matemática, história ou conhecimento factual.
- Acompanhar benchmark de LLM generalista.
- Modelo único monolítico grande.
- Treinar em inglês ou reaproveitar pesos pré-treinados de terceiros.
- Controle 3D (fica para depois do Inochi2D).

## 2. Princípios

1. **Tudo do zero, em português.** Pesos, tokenizer e dados de treino.
2. **Especialidade única por modelo.** Os órgãos de conversa cuidam de persona/coerência
   e de funções conversacionais; os de controle cuidam cada um de uma função (movimento,
   sentimento, entropia/autonomia...).
3. **Controle define estado, código traduz.** Modelos de controle não geram texto livre:
   emitem estados estruturados que o runtime Rust traduz para o Inochi e para o
   condicionamento dos órgãos de conversa.
4. **Personalidade vem de dados, condicionamento e memória**, não de arquitetura.
5. **Memória em duas faixas:** KV cache curto para o imediato; embeddings + RAG para o
   longo prazo, evitando KV cache penalty.
6. **Treino em Python, inferência em Rust.** Nenhum Python em produção.
7. **SSE4 é o piso de otimização**, com caminhos SIMD opcionais mais rápidos.

## 3. Hardware alvo

### Piso oficial

| Item | Valor |
|---|---|
| CPU | Core de ~2010 (Nehalem / Westmere / Clarkdale) |
| SIMD obrigatório | SSE4.1 / SSE4.2 (inclui SSSE3) |
| SIMD opcional | AVX, AVX2, FMA, AVX-512, NEON (detecção em runtime) |
| Núcleos/threads | 2 núcleos físicos / 4 threads (pool configurável 1–4) |
| Frequência | ~2,4–3,0 GHz |
| Memória | DDR3 |
| RAM | 2 GB |

Fora de escopo: Eee PC 701, SSE2/SSE3 como piso.

### Desenvolvimento

Esta máquina de desenvolvimento (mais rápida) serve para treino, testes e inferência de
referência. O binário é o mesmo; o runtime seleciona os kernels em runtime.

### Orçamento de memória (alvo 2 GB)

| Componente | Estimativa |
|---|---|
| SO Linux mínimo + Inochi2D + margem | 350–500 MB |
| Runtime Rust (tokenizer, buffers, estado) | 50–100 MB |
| Órgão de conversa ativo (Q4) | 170–550 MB no núcleo (100–900M); 6–50 MB nos especializados (10–90M) |
| Especialistas de controle (10–90M, Q4) | 6–50 MB cada, sob demanda |
| Modelo de embedding (Q4/Q8) | 15–40 MB |
| KV cache (janela curta, q8, GQA) | 10–60 MB |
| Memória RAG (índice + textos) | 20–100 MB |
| **Total residente esperado** | **~0,8–1,4 GB** |

Modelos não ativos ficam em disco via `mmap`/carregamento sob demanda, com cache LRU dos
mais usados.

### Metas de latência (preliminares, calibrar no piso)

- Primeiro token de conversa: < 1–2 s para respostas curtas.
- Geração: meta inicial de 8–15 tok/s para um órgão de conversa de 300–500M Q4 com 4
  threads; órgãos de 10–90M devem ser bem mais rápidos. Medir e ajustar.
- Controles: atualização de estado a 5–10 Hz; interpolação para 30+ fps no Inochi.
- Roteamento/recuperação de memória: dezenas de milissegundos.

## 4. Camadas do sistema

```
Usuário (texto)
   │
   ▼
Runtime Rust ──► Roteador (minúsculo)
   │                  │
   │                  ├─► Órgão de conversa ativo (1 por turno)
   │                  │       – conversa.nucleo (100–900M; maior)
   │                  │       – conversa.social / roleplay / curiosidade / emocional (10–90M)
   │                  │       ▲
   │                  │       │ prefixo de persona + estados + memórias recuperadas
   │                  │       │
   │                  │   KV cache curto (janela deslizante)
   │                  │       ▲
   │                  │       │
   │                  └─► Memória: embedding + RAG (longo prazo)
   │
   ├─► Especialistas de controle (10–90M cada) ──► estados (movimento, sentimento, entropia...)
   │                                                   │
   │                                                   ├─► Inochi2D (tradução via código)
   │                                                   └─► condicionamento do órgão de conversa
   ▼
Resposta em texto + estados + atualizações de memória
```

Registro legível por máquina dos órgãos: [`../configs/organs.yaml`](../configs/organs.yaml).
Checklist do que ela tem que fazer: [`CHIBI_CHAN.md`](CHIBI_CHAN.md).

### 4.1 Órgãos de conversa

A conversa é dividida em órgãos independentes, todos treinados do zero em PT, com o mesmo
tokenizer e a mesma arquitetura base; o roteador ativa **1 por turno** no piso de 2 GB.

| Órgão | Tamanho | Função |
|---|---|---|
| `conversa.nucleo` | 100M–900M (família 100M/300M/500M/900M; na Muse até ~100M) | persona, coerência, conversa geral e fallback |
| `conversa.social` | 10M–90M | bate-papo casual, humor, companhia |
| `conversa.roleplay` | 10M–90M | anime, roleplay, ficção, entretenimento |
| `conversa.curiosidade` | 10M–90M | curiosidades, ideias soltas, tópicos leves |
| `conversa.emocional` | 10M–90M | acolhimento, reações afetivas |

- **Núcleo:** o maior órgão; responde quando nenhum especializado é mais adequado e é a
  referência de persona. Sweet spot no piso: 300–500M; em GPU pode chegar a 900M.
- **Especializados:** pequenos, rápidos, mesma persona; escolhidos por modo/função.
- **Treino:** do zero, em português, separadamente por órgão.
- **Foco:** coerência, persona estável, conversa, estado de ânimo, entretenimento.
  Não são fonte de verdade factual.
- **Sanidade:** não podem entrar em loop de repetição, quebrar persona, degradar em
  incoerência ou descontrole. Avaliado explicitamente em todos.
- **Arquitetura base (decoder-only transformer moderno):**
  - RMSNorm, SwiGLU, RoPE.
  - GQA com poucos KV heads.
  - Sliding window attention para o contexto local.
  - Embeddings amarrados (tied) e vocabulário pequeno (ver 4.5).
  - KV cache em q8.
  - Arquiteturas alternativas (linear attention, SSM/híbridos) ficam como experimento
    posterior, não como base inicial.
- **Personalidade:** tema/persona definidos mais tarde; entram via tokens especiais de
  persona/estado nos dados e no prompt, dados de diálogo/narrativa/roleplay em PT, e
  consistência medida em eval próprio.
- **Condicionamento:** todos recebem o mesmo prefixo com persona, estados atuais (humor,
  energia, entropia...) e memórias RAG recuperadas.

### 4.2 Especialistas de controle

- **Tamanho:** 10M–90M parâmetros cada, do zero, em português.
- **Especialidade única:** um modelo por função. Exemplos iniciais:
  - Movimento/gestos: emite intenção/estado (ex.: `gesto=acenar`, `olhar=usuario`,
    `intensidade=0.7`). Começa simples (estado discreto); camada elaborada de
    procedimento/keyframes/IK no Rust depois.
  - Sentimento/expressão: emite estado afetivo/expressão facial.
  - Entropia/autonomia: emite variação de ideias, iniciativa, tópicos aleatórios
    coerentes com a persona.
- **Contrato de saída:** estado estruturado (valores discretos/numéricos), nunca texto
  livre longo.
- **Tradução:** o runtime Rust mapeia cada estado para comandos do Inochi e para
  tokens/embeddings de condicionamento dos órgãos de conversa.
- **Execução:** sob demanda/assíncrona; podem rodar em paralelo ao órgão de conversa.

### 4.3 Roteador

- Componente minúsculo (classificador leve sobre embeddings do próprio runtime ou
  feature hashing), sem palavra-chave.
- Decide: **qual órgão de conversa** atender o turno, qual(is) especialista(s) de
  controle acionar e se há necessidade de recuperar memória.
- Top-1 por padrão (1 órgão de conversa por turno), para latência e memória.
- Cache para consultas repetidas.

### 4.4 Memória

- **Curto prazo:** últimas trocas no prompt + KV cache de janela deslizante.
- **Longo prazo:** store de embeddings + RAG com fatos da persona, memórias episódicas,
  preferências e resumos do histórico.
- **Embedding:** começar com modelo pequeno pronto (multilíngue/PT, 20–50M, quantizado,
  ~15–40 MB). Fine-tune contrastivo em PT só se a recuperação se mostrar insuficiente.
  Treinar do zero não é prioridade.
- **Fluxo:** antes de gerar, runtime consulta o RAG e injeta os trechos relevantes;
  depois do turno, resume/consolida e grava memórias novas.
- **Objetivo:** manter coerência ao longo do tempo sem crescer KV cache.
- O índice/armazenamento concreto (ex.: vetores em arquivo/SQLite) será decidido na
  implementação do runtime.

### 4.5 Tokenizer

- Treinado em Python, em português, compartilhado por todos os modelos.
- Vocabulário pequeno: faixa inicial 16k–32k tokens.
- Tokens especiais reservados para: persona, estados de controle, separadores de
  memória/contexto, início/fim de turno.
- Otimizado para economia de tokens em conversa informal em PT.
- Implementação de inferência em Rust (sem dependência de Python).

### 4.6 Estados e contrato de controle

- Estados são mensagens estruturadas, por exemplo:

  ```json
  {
    "fonte": "movimento",
    "t": 1234567890,
    "valores": { "gesto": "acenar", "intensidade": 0.7, "duracao_ms": 1200 }
  }
  ```

- O runtime interpola e despacha para o Inochi (via integração já existente do
  inochiTracker) e para o prefixo do órgão de conversa ativo.
- Esquemas específicos de cada especialista serão definidos junto com os mesmos.

### 4.7 Registro de órgãos e checklist

- [`../configs/organs.yaml`](../configs/organs.yaml): registro legível por máquina
  (órgãos de conversa, controles e serviços, com faixa de tamanho, status e contrato).
- [`CHIBI_CHAN.md`](CHIBI_CHAN.md): o que a chibi-chan é e o checklist do que ela tem
  que fazer.

## 5. Runtime de inferência (Rust)

- **Formato de pesos:** quantizado, versionado, com metadados de arquitetura e
  tokenizer; suporte a `mmap`; Q4 como padrão, Q8 onde compensar.
- **Kernels:** matvec/matmul quantizado próprio, baseline SSE4.1/SSE4.2, com caminhos
  opcionais AVX2/FMA/AVX-512/NEON selecionados em runtime.
- **Threads:** pool fixo configurável (1–4 no piso), paralelismo por linhas de saída,
  sem oversubscription.
- **Geração:** streaming de tokens, amostragem configurável, KV cache q8, sliding
  window, penalidades anti-loop/repetição.
- **Módulos:** tokenizer, scheduler de modelos (órgão de conversa ativo residente,
  demais órgãos e controles sob demanda/LRU), RAG, estado/controle, ponte Inochi,
  CLI/servidor local.
- **Integração Inochi:** aproveitar a experiência do inochiTracker; detalhes de
  protocolo e mapeamento ficam para a implementação.
- Sem Python em produção.

## 6. Treinamento (Python) — a detalhar depois

Esboço apenas:

- Tokenizer em PT (SentencePiece/BPE ou similar) com tokens especiais.
- Dados por especialidade, com pureza de domínio; pipeline de dados sintéticos com
  cuidado contra overfitting, token looping, truncamento e "delimitation slippage".
- Órgãos de conversa: pré-treino do zero, por órgão, em corpus PT de
  diálogo/narrativa; depois ajuste de persona/condicionamento.
- Controles: treino do zero em dados de estado rotulados/sintéticos para cada função.
- Eval: coerência/persona/sanidade (repetição, deriva, loop, toxicidade) + eval por
  especialista de controle + eval de roteamento/RAG.
- Orçamento de treino, hardware e cronograma: decidir na etapa de treinamento.

### 6.1 Treino na máquina de desenvolvimento (T490: 7,5 GB RAM, i7-8665U, sem GPU)

O limite real aqui é **compute de CPU**, não só RAM: os truques de memória abaixo
resolvem o espaço, mas não tornam 100M+ viável em tempo humano.

| Modelo | Na T490 | Observação |
|---|---|---|
| Controles 1–20M | confortável | treino local para protótipos e especialistas |
| Órgão de conversa ~10–30M (protótipo) | viável em sessões | smoke/poc; medir tok/s e usar checkpointing |
| Órgão de conversa 50M | apertado | micro-batch 1–2 + grad accumulation + checkpointing; dias |
| Órgão de conversa 100M+ | impraticável em tempo humano | RAM cabe com Adafactor/offload, mas CPU é o gargalo |
| Órgão de conversa 300–900M | não viável local | precisa GPU/cloud ou máquina com 32–64 GB+ |

Técnicas adotadas no pipeline Python:

- **Gradient accumulation** (`--grad-accum N`): micro-batch 1–2, `optimizer.step()` só no fim.
- **Gradient checkpointing** (`--grad-checkpointing`): recalcula ativações por bloco no
  backward; menos RAM, ~20–30% mais tempo.
- **Otimizador configurável** (`--optimizer adamw|sgd`): SGD+momentum guarda 1 estado
  em vez dos 2 do AdamW FP32. Adafactor/8-bit Adam ficam como opção para modelos maiores.
- **mmap dos tokens** (`tokens.bin` uint16) em vez de carregar o corpus na RAM.
- **Shards/checkpoints em disco** para retomada.

Não adotados agora:

- **BF16/FP16 em CPU**: o i7-8665U não tem BF16 nativo; ganho pequeno e risco de
  instabilidade. Fica para treino em GPU.
- **QAT/BitNet ternário**: candidato forte para a inferência SSE4/2 GB no futuro, mas
  primeiro é preciso ter um baseline FP32 que funcione.
- **Offload para NVMe / layer-wise / forward-forward**: complexidade alta e o disco
  livre (~14 GB) já é apertado; só faria sentido com mais espaço e um caso concreto.
- **LoRA/QLoRA sobre base pronto**: fora do escopo (modelos são treinados do zero,
  exceto o embedding de memória).

Recomendação: prototipar tudo localmente até ~10–30M; para os modelos de conversa
100–900M, usar GPU emprestada/cloud spot apenas para gerar o checkpoint base, e fazer
fine-tune/quantização/controles localmente.

### 6.2 Máquina de treino remota (Muse)

Perfil: Linux x86_64, 4 núcleos visíveis de AMD EPYC 9D25 (AVX2 + AVX-512), 7,8 GiB
RAM. Sem GPU. O AVX-512 dá ganho relevante sobre o piso SSE4, mas o limite de RAM
(7,8 GiB) e o tempo de CPU continuam mandando.

| Preset | Params totais | Na Muse (7,8 GiB) |
|---|---|---|
| `smoke` | 2,8M | trivial |
| `tiny` | 8,6M | confortável |
| `poc` | 18,9M | confortável; protótipo de conversa |
| `mid` | 44,6M | viável com micro-batch 2–4 + checkpointing |
| `large` | 97,9M | limite prático: micro-batch 1–2 + grad-accum + checkpointing |
| 300M+ | — | não cabe com AdamW/ativações; precisaria de GPU ou outra máquina |

Padrão para a Muse: `--batch-size 2 --grad-accum 8..16 --grad-checkpointing`; medir
tok/s no primeiro run e ajustar. O gargalo real é compute: mesmo com AVX-512, um modelo
de ~100M em pretreino completo de bilhões de tokens ainda leva semanas; a estratégia
continua sendo treinar o núcleo de conversa maior em GPU/cloud e usar a Muse para
protótipos, órgãos especializados, controles e experimentos de dados.

## 7. Estrutura do repositório (prevista)

```
chibi-chan/
├── docs/
│   ├── ARCHITECTURE.md   # arquitetura completa
│   └── CHIBI_CHAN.md     # identidade e checklist do que ela tem que fazer
├── configs/
│   └── organs.yaml       # registro dos órgãos (conversa, controles, serviços)
├── train/                # Python: tokenizer, dados, treino, exportação de pesos
├── infer/                # Rust: runtime, kernels SIMD, tokenizer, RAG, ponte Inochi
├── data/                 # corpora, listas, sintéticos (fora do git quando grande)
└── eval/                 # avaliações de persona, sanidade, controles, roteamento
```

## 8. Plano por degraus

1. **Documento de arquitetura** (este).
2. **Tokenizer PT** + definição do formato de pesos/exportação.
3. **Runtime Rust mínimo:** transformer decoder-only, SSE4, geração de texto de um
   modelo pequeno de teste.
4. **Órgãos de conversa 100M/300M** do zero (protótipo) e eval de coerência/persona.
5. **Controles básicos:** sentimento e movimento em estado discreto + tradução para
   Inochi.
6. **Memória RAG** com embedding pequeno.
7. **Entropia/autonomia** e condicionamento fechado.
8. **Movimento elaborado** (procedimento/keyframes/IK no Rust).
9. **Escala e otimização** para o piso SSE4/2 GB (até 900M se necessário; medir tok/s e
   RSS).

## 9. Decisões em aberto

- Tamanho final do núcleo de conversa (300M? 500M?) após medição no piso.
- Lista fechada de órgãos de conversa (a inicial está em `configs/organs.yaml`).
- Tema/persona e lista fechada de especialistas de controle.
- Detalhes do esquema de estados de cada controle (movimento, sentimento, entropia).
- Modelo de embedding concreto (qual pronto pequeno) e formato do store RAG.
- Metas finais de latência/tok/s no piso.
- Formato de pesos próprio vs. adaptação de formato existente.
- Especificidades de treinamento (dados, hiperparâmetros, hardware) — próxima etapa.
