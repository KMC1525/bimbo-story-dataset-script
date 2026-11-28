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
| **idioma + papel em pastas** | `Titulo/eng/prompt/10.txt` + `Titulo/eng/output/10.txt` |
| árvore profunda | `bimbo-story/ch10-20/original/modern/Titulo/{eng,esp,ptbr}/{prompt,output}/10.txt` |

Palavras de **prompt**: `prompt`, `input`, `entrada`, `pedido`, `instrucao`, `user`… Palavras de **output**: `output`, `resposta`, `saida`, `capitulo`, `chapter`, `assistant`… (veja `PROMPT_WORDS`/`OUTPUT_WORDS` no script). Um zip com várias pastas gera várias obras. Os capítulos são ordenados numericamente (`2` antes de `10`); `prologo`/`intro` vêm antes e `epilogo`/`final` depois. Arquivos sem par, vazios, ocultos (`.DS_Store`, `__MACOSX`) ou que não sejam `.txt` são ignorados — os problemas aparecem como avisos e ficam em `dataset_info.json`. Codificações UTF‑8 (com/sem BOM) e Windows‑1252 são aceitas.

## Arquivos `.docx`

O zip pode ter `.txt`, `.docx` ou os dois misturados. Os `.docx` são **convertidos para texto antes de gerar o dataset** (só biblioteca padrão, sem Word/LibreOffice): parágrafos viram linhas, tabelas viram linhas com células separadas por TAB, quebras de linha e tabs são mantidos, texto apagado em "controlar alterações" é descartado e caixas de texto/imagens/cabeçalhos/rodapés/notas são ignorados. Formatação (negrito, itálico, títulos) não é preservada, e mais de 1 linha em branco seguida é reduzida a 1.

- Os `.txt` gerados são salvos em `<saída>/txt_convertidos/` (mesma estrutura de pastas do zip) para você conferir; use `--no-save-txt` para não salvar.
- Se existirem `01_prompt.txt` e `01_prompt.docx`, vale o `.txt`.
- `.doc` (formato antigo do Word) não é convertido: aparece um aviso — salve como `.docx`. Arquivos temporários do Word (`~$…`) são ignorados, e `.docx` corrompidos viram aviso sem interromper o resto.

## Idiomas e pastas intermediárias

Pastas de **idioma**, de **papel** (`prompt/`, `output/`) e de **faixa de capítulos** (`ch10-20/`) podem estar em qualquer nível do caminho; tudo que sobra acima do título vira o campo `meta.path` (ex.: `["original","modern"]`), e a última pasta antes do idioma é o título da obra.

- **Idiomas reconhecidos** (nome inteiro da pasta, sem diferenciar caixa/acento/hífen): `en/eng/english`, `es/esp/spa/espanol`, `ptbr/pt-BR/br`, `pt/por/portugues`, `fr`, `de`, `it`, `ja`, `ko`, `zh`, `ru`. Também vale no nome do arquivo (`01_prompt_pt-br.txt`; siglas de 2 letras só como último trecho do nome). Cada obra+idioma vira uma história independente, com `meta.language` (`en`, `es`, `pt-BR`…).
- **Separar por idioma** (`--split-languages`, padrão quando há mais de um idioma): a saída vira `en/train.jsonl`, `es/train.jsonl`, `pt-br/train.jsonl`… Com `--no-split-languages` tudo vai num só arquivo (o idioma fica em `meta.language`). `--languages ptbr,en` filtra quais idiomas entram.
- **Validação** (`--val`) separa por título: todas as traduções de uma obra ficam do mesmo lado, para a tradução do treino não vazar para a validação.
- **Faixas de capítulos** (`ch1-10/`, `ch10-20/`…) da mesma obra são unidas numa história contínua, ordenadas pela faixa e depois pelo número (`--no-merge-ranges` mantém cada faixa separada). Se duas faixas repetirem o mesmo capítulo (ex.: o 10 em ambas), ele entra duas vezes — remova o duplicado do zip.
- Prompt e output de um capítulo precisam estar no mesmo idioma (a pasta de idioma vale para os dois).

## ID da obra

Cada obra (a pasta do título) tem um **`work_id`** estável: o nome da pasta em minúsculas, sem acentos e com hífens (`My Mexican GF Mom` → `my-mexican-gf-mom`; uma pasta já numérica como `10482` fica `10482`). Todos os idiomas da mesma obra compartilham o mesmo ID. Se duas obras diferentes gerarem o mesmo ID, é acrescentado um hash curto do caminho (`my-fic-3fa91c`). Cada linha do JSONL traz, no topo (mesmo com `--no-meta`):

- `work_id` — o ID da obra;
- `id` — ID do exemplo: `<work_id>.<idioma>.c<cap>` (ex.: `my-mexican-gf-mom.pt-BR.c001-006`; modo `chapter`/`flat`: `….c004`).

O título original fica em `meta.title`, e `dataset_info.json` lista todas as obras com seus IDs.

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

Outras opções: `--no-save-txt`, `--split-languages`, `--languages`, `--no-merge-ranges`, `-s "system prompt"` ou `-s @arquivo.txt`, `--val 0.1` (validação separada **por obra**, precisa de ≥ 2 obras), `--seed`, `--min-chars`, `--no-meta`, `-y` (sem perguntas).

## Saída

```
minha_fic_dataset/
├── train.jsonl           # (sem separar por idioma)
├── validation.jsonl      # só com --val
└── dataset_info.json     # config, estatísticas e avisos

bimbo-story_dataset/      # separado por idioma
├── en/    train.jsonl [validation.jsonl]
├── es/    train.jsonl [validation.jsonl]
├── pt-br/ train.jsonl [validation.jsonl]
└── dataset_info.json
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
