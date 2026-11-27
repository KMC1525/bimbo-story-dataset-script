# story_dataset

CLI em Python (só biblioteca padrão, 3.9+) que transforma um **.zip com `.txt`** de prompts e outputs em um dataset **JSONL** para treinar modelos de escrita criativa de longo horizonte (fanfics / romances). Cada **prompt** é o pedido de um **capítulo** e cada **output** é o capítulo escrito.

## Uso

```bash
python3 story_dataset.py
```

Arraste o `.zip` para a janela do terminal, pressione Enter e responda às perguntas (todas têm padrão: Enter aceita). Também dá para passar o zip direto:

```bash
python3 story_dataset.py minha_fic.zip
python3 story_dataset.py minha_fic.zip -y -m chapter -f prompt-completion -o saida/
```

O zip é lido em memória (nada é extraído em disco). A saída vai para `<nome_do_zip>_dataset/` ao lado do zip; pastas existentes nunca são sobrescritas (vira `_2`, `_3`…). Use `--dry-run` para só ver o que foi detectado.

## Como organizar o zip

O pareamento é feito pelo **nome** (sem diferenciar maiúsculas/acentos) e o capítulo é identificado pelo **número**. Layouts aceitos, dentro de uma pasta por obra ou direto na raiz:

| Layout | Exemplo |
| --- | --- |
| sufixo | `minha_fic/001_prompt.txt` + `minha_fic/001_output.txt` |
| prefixo | `prompt_01.txt` + `output_01.txt` |
| pastas por papel | `fic/prompts/01.txt` + `fic/outputs/01.txt` |
| pasta por capítulo | `fic/cap01/prompt.txt` + `fic/cap01/output.txt` |
| várias obras numa pasta | `obraA_01_prompt.txt`, `obraB_01_prompt.txt`… |

Palavras de **prompt**: `prompt`, `input`, `entrada`, `pedido`, `instrucao`, `user`… Palavras de **output**: `output`, `resposta`, `saida`, `capitulo`, `chapter`, `assistant`… (veja `PROMPT_WORDS`/`OUTPUT_WORDS` no script). Um zip com várias pastas gera várias obras. Os capítulos são ordenados numericamente (`2` antes de `10`); `prologo`/`intro` vêm antes e `epilogo`/`final` depois. Arquivos sem par, vazios, ocultos (`.DS_Store`, `__MACOSX`) ou que não sejam `.txt` são ignorados — os problemas aparecem como avisos e ficam em `dataset_info.json`. Codificações UTF‑8 (com/sem BOM) e Windows‑1252 são aceitas.

## Modos (`-m`)

| Modo | O que gera | Quando usar |
| --- | --- | --- |
| `work` (padrão) | 1 exemplo multi-turno por obra: prompt1 → cap1 → prompt2 → cap2 → … | Longo horizonte: o modelo aprende a manter continuidade entre capítulos |
| `chapter` | 1 exemplo por capítulo, com os anteriores como histórico (`--context N` limita) | Quer o capítulo N condicionado ao que veio antes, treinando só nele (use `-f prompt-completion`) |
| `flat` | pares independentes prompt → capítulo | Baseline sem memória |

`--max-tokens 32k` quebra obras longas em janelas (em fronteira de capítulo) ou descarta o histórico mais antigo no modo `chapter`. A contagem é uma estimativa (`--chars-per-token`, padrão 3.5); ajuste com o tokenizador real do seu modelo se precisar de precisão.

## Formatos (`-f`)

- `messages` — `{"messages":[{"role":"system|user|assistant","content":…}], "meta":{…}}`
- `sharegpt` — `{"conversations":[{"from":"system|human|gpt","value":…}], "meta":{…}}`
- `prompt-completion` — `{"prompt":[…mensagens…], "completion":[{"role":"assistant",…}], "meta":{…}}` (conversacional do TRL; só `chapter`/`flat`, a perda fica apenas no capítulo final)

Outras opções: `-s "system prompt"` ou `-s @arquivo.txt`, `--val 0.1` (validação separada **por obra**, precisa de ≥ 2 obras), `--seed`, `--min-chars`, `--no-meta`, `-y` (sem perguntas).

## Saída

```
minha_fic_dataset/
├── train.jsonl
├── validation.jsonl      # só com --val
└── dataset_info.json     # config, estatísticas e avisos
```

```python
from datasets import load_dataset
ds = load_dataset("json", data_files="minha_fic_dataset/train.jsonl")
```

> Nos modos `work`/`chapter` com `messages`, vários trainers calculam a perda em **todos** os turnos do assistente. Se quiser perda só no último capítulo, use `-f prompt-completion` ou configure o mascaramento no seu trainer.

## Testes

```bash
python3 -m unittest discover -s tests
```
