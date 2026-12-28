# chibi-chan — o que ela é e o que tem que fazer

Resumo operacional. A arquitetura completa está em [`ARCHITECTURE.md`](ARCHITECTURE.md);
o registro dos órgãos em [`../configs/organs.yaml`](../configs/organs.yaml).

## Identidade

- Nome: **chibi-chan** (o modelo produzido neste repositório).
- Idioma: português brasileiro, treinada **do zero** em PT.
- Tipo: sistema de conversa e entretenimento com personalidade própria, multi-orgãos.
- Não é assistente factual: não precisa acertar matemática/história; precisa ter
  **coerência, personalidade consistente e sanidade**.
- Tema/persona detalhados mais tarde.

## O que ela tem que fazer (checklist funcional)

### Conversa
- [ ] Conversar em PT com coerência e persona estável (órgão `conversa.nucleo`).
- [ ] Bater papo casual, humor e companhia (`conversa.social`).
- [ ] Roleplay/anime/ficção/entretenimento (`conversa.roleplay`).
- [ ] Falar de curiosidades e ideias soltas (`conversa.curiosidade`).
- [ ] Reagir a sentimentos e acolher (`conversa.emocional`).
- [ ] Manter a mesma persona entre órgãos e turnos.
- [ ] Usar memória RAG para lembrar fatos da conversa/persona.
- [ ] Não enlouquecer: sem loop de repetição, sem quebra de persona, sem
      incoerência/descontrole.

### Controles (estados, não texto)
- [ ] `controle.movimento`: intenção de gestos, olhar, postura (para o Inochi2D).
- [ ] `controle.sentimento`: estado afetivo/expressão.
- [ ] `controle.entropia`: ideias aleatórias, iniciativa, autonomia coerente com a persona.
- [ ] Estados traduzidos por código Rust para o Inochi e para o condicionamento dos
      órgãos de conversa.

### Sistema
- [ ] Roteador escolhe o órgão de conversa ativo e quais controles acionar.
- [ ] Memória em duas faixas: KV cache curto (janela deslizante) + embeddings/RAG.
- [ ] Inferência em Rust; treino em Python; nada de Python em produção.
- [ ] Rodar no piso: Core ~2010 com SSE4.1/4.2, 2 GB RAM (caminhos AVX2/AVX-512 opcionais).
- [ ] Modelos pequenos e separados por especialidade; carregar sob demanda.
- [ ] Tokenizer PT próprio e compartilhado, vocabulário pequeno (~16k).

## Órgãos atuais

| Órgão | Tipo | Faixa | Função |
|---|---|---|---|
| `conversa.nucleo` | conversa | 100M–900M | persona, coerência, conversa geral, fallback |
| `conversa.social` | conversa | 10M–90M | casual, humor, companhia |
| `conversa.roleplay` | conversa | 10M–90M | anime, roleplay, ficção, entretenimento |
| `conversa.curiosidade` | conversa | 10M–90M | curiosidades, ideias soltas |
| `conversa.emocional` | conversa | 10M–90M | acolhimento, reações afetivas |
| `controle.movimento` | controle | 10M–90M | gestos/olhar/postura |
| `controle.sentimento` | controle | 10M–90M | afeto/expressão |
| `controle.entropia` | controle | 10M–90M | iniciativa/ideias aleatórias |
| `roteador` | serviço | minúsculo | escolhe órgão/controles/memória |
| `memoria.embedding` | serviço | 20M–50M | embeddings + RAG |

Regra de execução no piso 2 GB: **1 órgão de conversa ativo por turno** + controles sob
demanda; demais ficam em disco via `mmap`/cache LRU.

## Regras de dados

- Tudo do zero em PT; nada de pesos pré-treinados de terceiros (exceção: modelo de
  embedding de memória pode ser pronto pequeno).
- Nada de "fetch em qualquer site e jogar no treino": usar licença compatível/permissão
  explícita, registrar proveniência, filtrar PII/toxicidade/ruído.
- O corpus principal é diálogo sintético de conversa/anime/moe em PT-BR gerado no repo
  (`train/scripts/make_chat_corpus.py`), reforçado com diálogos CC0 em `train/data/cc0`.
  Carolina fica só como corpus opcional de texto geral, não é mais usado no treino.
- Avaliar coerência/persona/sanidade, não precisão factual.

## Ciclo de vida

1. Documentação e registro de órgãos (este arquivo + YAML).
2. Corpus de conversa + tokenizer + tokens prontos (`make_chat_corpus.py`).
3. Runtime Rust + formato de pesos.
4. Protótipos de conversa (presets `smoke`/`tiny`/`poc`/`mid`/`large`).
5. Controles básicos → memória RAG → entropia → movimento elaborado.
6. Treino maior em GPU/cloud quando houver.

## Comandos

Ver [`../README.md`](../README.md) e `train/scripts/muse.sh` (`setup`, `bench`, `train`).
