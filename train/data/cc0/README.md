# Diálogos CC0 de reforço

JSONL fornecidos pelo usuário, declarados **CC0** (domínio público):

- `conversa_01..04.jsonl` — diálogos cotidianos/PT-BR
- `humanas_01..08.jsonl` — diálogos e textos de humanas
- `otaku_01..06.jsonl` — diálogos e textos de anime/mangá/otaku

Cópias repetidas foram removidas na entrada do repositório (`humanas_08(1)`,
`humanas_08(2)` e `otaku_06(1)` eram idênticas às versões sem sufixo).

`train/scripts/make_chat_corpus.py` lê estes arquivos, deduplica por texto e gera
variações com reforço de estilo (Kyaa, kaomoji, risadinhas) no formato de chat da
chibi-chan. O texto original é preservado; só as bordas ganham tempero moe.
