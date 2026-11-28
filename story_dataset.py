#!/usr/bin/env python3
"""
story_dataset.py — gera datasets (JSONL) de prompt + output para treinar modelos
de escrita criativa de longo horizonte (fanfics / romances).

Cada PROMPT é o pedido de um capítulo e cada OUTPUT é o capítulo escrito.
A entrada é um .zip com arquivos .txt: arraste o zip para o terminal e pressione
Enter (ou passe o caminho como argumento).

Só usa a biblioteca padrão do Python (3.9+). Veja o README.md para os layouts de
zip aceitos e para o significado de cada opção.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import random
import re
import shlex
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

__version__ = "1.0.0"

# --------------------------------------------------------------------------- #
# Terminal helpers
# --------------------------------------------------------------------------- #

USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(t: str) -> str:
    return paint(t, "1")


def dim(t: str) -> str:
    return paint(t, "2")


def green(t: str) -> str:
    return paint(t, "32")


def yellow(t: str) -> str:
    return paint(t, "33")


def red(t: str) -> str:
    return paint(t, "31")


def cyan(t: str) -> str:
    return paint(t, "36")


# --------------------------------------------------------------------------- #
# Leitura do zip: classificação dos arquivos em prompt/output por capítulo
# --------------------------------------------------------------------------- #

PROMPT_WORDS = {
    "prompt", "prompts", "input", "inputs", "in", "instrucao", "instrucoes",
    "pedido", "pedidos", "entrada", "entradas", "user", "usuario", "request",
    "pergunta",
}
OUTPUT_WORDS = {
    "output", "outputs", "out", "resposta", "respostas", "response", "responses",
    "completion", "completions", "saida", "saidas", "assistant", "capitulo",
    "capitulos", "cap", "chapter", "chapters", "ch", "texto", "text", "story",
    "historia", "resultado", "result",
}
FIRST_WORDS = {"prologo", "prologue", "intro", "introducao", "abertura"}
LAST_WORDS = {"epilogo", "epilogue", "final", "fim", "posfacio"}

# Pastas/sufixos de idioma reconhecidos (nome inteiro, sem acento/pontuação/caixa).
# Ex.: "eng", "ESP", "pt-BR", "ptbr", "Portugues" ...
LANG_ALIASES = {
    "en": {"en", "eng", "english", "ingles", "enus", "engb"},
    "es": {"es", "esp", "spa", "spanish", "espanol", "espanhol", "castellano", "eses", "esmx"},
    "pt-BR": {"ptbr", "brpt", "br", "brazil", "brasil", "portuguesbr", "portuguesbrasil", "ptbrasil"},
    "pt": {"pt", "por", "port", "portugues", "portuguese", "ptpt"},
    "fr": {"fr", "fra", "fre", "french", "frances"},
    "de": {"de", "deu", "ger", "german", "alemao"},
    "it": {"it", "ita", "italian", "italiano"},
    "ja": {"ja", "jp", "jpn", "japanese", "japones"},
    "ko": {"ko", "kor", "korean", "coreano"},
    "zh": {"zh", "chi", "zho", "chinese", "chines"},
    "ru": {"ru", "rus", "russian", "russo"},
}
_LANG_LOOKUP = {alias: code for code, aliases in LANG_ALIASES.items() for alias in aliases}

# Pasta de faixa de capítulos: "ch10-20", "cap 1-10", "chapters_21_30"
RANGE_RE = re.compile(r"^(?:ch|cap|capitulos?|chapters?)[\s_.-]*(\d+)\s*(?:-|_|a|to|ate)\s*(\d+)$")

MAX_FILE_BYTES = 64 * 1024 * 1024  # proteção contra zip bomb: por arquivo


def fold(name: str) -> str:
    """Minúsculas, sem acentos."""
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()


def tokenize(name: str) -> list[str]:
    """'Capítulo_01-Prompt' -> ['capitulo', '01', 'prompt']"""
    return re.findall(r"[a-z]+|\d+", fold(name))


def lang_of(name: str, strict: bool = False) -> str | None:
    """Código canônico se o NOME INTEIRO for um idioma ('pt-BR' -> 'pt-BR'). strict: ignora siglas de 2 letras."""
    key = re.sub(r"[^a-z0-9]", "", fold(name))
    if strict and len(key) < 3:
        return None
    return _LANG_LOOKUP.get(key)


def extract_language(words: tuple, tail: str = "") -> tuple:
    """
    Acha idioma entre as palavras do nome do arquivo ('01_prompt_pt_br'). -> (código|None, consumidas).
    Siglas de 2 letras (en, es, de…) só valem como ÚLTIMO trecho do nome, para não confundir com
    palavras de títulos.
    """
    for i, w in enumerate(words):
        if i + 1 < len(words) and (w + words[i + 1]) in ("ptbr", "enus", "engb", "eses", "esmx", "ptpt"):
            return lang_of(w + words[i + 1]), {w, words[i + 1]}
        code = lang_of(w, strict=not (w == tail and i == len(words) - 1))
        if code:
            return code, {w}
    return None, set()


def work_suffix(stem: str, skip: set = frozenset()) -> str:
    """Nome da obra embutido no arquivo ('Coração_01_prompt' -> 'Coração'), preservando caixa/acentos."""
    parts = []
    for tok in re.findall(r"[^\W\d_]+|\d+", stem):
        folded = tokenize(tok)
        if tok.isdigit() or (folded and (folded[0] in PROMPT_WORDS | OUTPUT_WORDS or folded[0] in skip)):
            continue
        parts.append(tok)
    return "_".join(parts)


def parse_tokens(toks: list[str]):
    """-> (role|None, nums, words) já sem as palavras de papel (prompt/output...)."""
    has_prompt = any(t in PROMPT_WORDS for t in toks)
    has_output = any(t in OUTPUT_WORDS for t in toks)
    role = "prompt" if has_prompt else "output" if has_output else None
    rest = [t for t in toks if t not in PROMPT_WORDS and t not in OUTPUT_WORDS]
    nums = tuple(int(t) for t in rest if t.isdigit())
    words = tuple(t for t in rest if not t.isdigit())
    return role, nums, words


def chapter_key(nums: tuple, words: tuple, rng: int = 0) -> tuple:
    """Chave ordenável (rank, faixa, números, texto): prólogo < numerados < outros < epílogo."""
    if nums:
        return (1, rng, nums, "")
    w = " ".join(words)
    if set(words) & FIRST_WORDS:
        return (0, rng, (), w)
    if set(words) & LAST_WORDS:
        return (3, rng, (), w)
    return (2, rng, (), w)


def key_label(key: tuple) -> str:
    return "_".join(map(str, key[2])) or key[3] or "?"


@dataclass
class Classified:
    role: str
    work_key: tuple  # pastas da obra (sem idioma/papel/faixa); o último item é o título
    key: tuple
    lang: str  # "" = desconhecido


def classify(rel: PurePosixPath, merge_ranges: bool = True) -> Classified | None:
    """
    Descobre papel (prompt/output), obra, idioma e capítulo de um .txt pelo caminho no zip.
    Pastas de idioma (eng, esp, ptbr…), de papel (prompt/, output/) e de faixa de capítulos
    (ch10-20/) podem estar em qualquer nível. Layouts reconhecidos, por exemplo:
      obra/001_prompt.txt  + obra/001_output.txt
      obra/prompt_001.txt  + obra/output_001.txt
      obra/prompts/001.txt + obra/outputs/001.txt
      obra/001/prompt.txt  + obra/001/output.txt        (uma pasta por capítulo)
      obraA_001_prompt.txt (várias obras na mesma pasta: o nome vira a obra)
      ch10-20/original/modern/Titulo/{eng,esp,ptbr}/{prompt,output}/10.txt
    """
    role, nums, words = parse_tokens(tokenize(rel.stem))
    stem_has_role = role is not None
    lang, dir_role, rng, keep = "", None, 0, []
    for d in rel.parts[:-1]:
        code = lang_of(d)
        if code:
            lang = code
            continue
        m = RANGE_RE.match(fold(d)) if merge_ranges else None
        if m:
            rng = rng or int(m.group(1))
            continue
        drole, dn, dw = parse_tokens(tokenize(d))
        if drole and not dn and not dw:  # pasta só de papel: "prompts", "output"
            dir_role = drole
            continue
        keep.append(d)

    if role is None:
        if dir_role is None:
            return None
        role = dir_role

    lang_words: set = set()
    if not lang:
        code, lang_words = extract_language(words, (tokenize(rel.stem) or [""])[-1])
        if code:
            lang = code
            words = tuple(w for w in words if w not in lang_words)

    suffix = ""
    if not nums and not words:  # "prompt.txt": o capítulo é o nome da pasta
        if not keep:
            return None
        _, nums, words = parse_tokens(tokenize(keep[-1]))
        if not nums and not words:
            return None
        keep = keep[:-1]
    elif nums and stem_has_role:  # "obraA_01_prompt.txt": o nome vira a obra
        suffix = work_suffix(rel.stem, lang_words)

    work_key = tuple(keep) + ((suffix,) if suffix else ())
    return Classified(role, work_key, chapter_key(nums, words, rng), lang)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.strip()


def decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("latin-1")
    return clean_text(text)


# --- .docx -> texto (só stdlib: um .docx é um zip com word/document.xml) -------------------- #

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# elementos dentro de parágrafo cujo conteúdo não é texto corrido (caixas de texto, imagens, notas…)
_SKIP_INLINE = {"drawing", "pict", "AlternateContent", "object", "footnoteReference", "endnoteReference",
                "instrText", "delText", "del", "moveFrom"}
_BLOCK_CONTAINERS = {"body", "sdt", "sdtContent", "tbl", "tr", "tc", "ins", "moveTo", "customXml", "smartTag"}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _inline_text(el) -> str:
    out = []
    for ch in el:
        name = _local(ch.tag)
        if name in _SKIP_INLINE:
            continue
        if name == "t":
            out.append(ch.text or "")
        elif name == "tab":
            out.append("\t")
        elif name in ("br", "cr"):
            out.append("\n")
        elif name == "noBreakHyphen":
            out.append("-")
        else:  # r, hyperlink, ins, smartTag, fldSimple, sdt/sdtContent…
            out.append(_inline_text(ch))
    return "".join(out)


def _blocks(el):
    for ch in el:
        name = _local(ch.tag)
        if name == "p":
            yield _inline_text(ch)
        elif name == "tr":  # linha de tabela: células separadas por TAB
            cells = []
            for tc in ch:
                if _local(tc.tag) == "tc":
                    cells.append(" ".join(b for b in _blocks(tc) if b.strip()))
            yield "\t".join(cells)
        elif name in _BLOCK_CONTAINERS:
            yield from _blocks(ch)


def docx_to_text(raw: bytes) -> str:
    """Extrai o texto do corpo de um .docx (parágrafos, tabelas, quebras e tabs). ValueError se inválido."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            info = zf.getinfo("word/document.xml")
            if info.file_size > MAX_FILE_BYTES:
                raise ValueError("document.xml grande demais")
            with zf.open(info) as fh:
                xml = fh.read(MAX_FILE_BYTES + 1)
    except KeyError:
        raise ValueError("não é um .docx válido (sem word/document.xml)")
    except zipfile.BadZipFile:
        raise ValueError("não é um .docx válido (zip corrompido ou arquivo .doc antigo)")
    if len(xml) > MAX_FILE_BYTES:
        raise ValueError("document.xml grande demais")
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:  # defesa contra XML bomb / entidades externas
        raise ValueError("XML com DTD/entidades não é aceito")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ValueError(f"XML inválido: {e}")
    body = root.find(f"{_W}body")
    text = "\n".join(_blocks(body if body is not None else root))
    text = re.sub(r"[ \t]+\n", "\n", text)       # espaços no fim das linhas
    text = re.sub(r"\n{3,}", "\n\n", text)        # no máx. 1 linha em branco seguida
    return clean_text(text)


@dataclass
class Chapter:
    key: tuple
    prompt: str
    output: str
    label: str  # nome legível (ex.: "001")


@dataclass
class Work:
    name: str  # título da obra
    source: str  # nome do zip
    chapters: list[Chapter] = field(default_factory=list)
    language: str = ""  # "" = não identificado
    path: tuple = ()  # pastas acima da obra (ex.: ('original', 'modern'))
    work_id: str = ""  # ID estável da obra (igual em todos os idiomas); veja assign_work_ids

    @property
    def label(self) -> str:
        return f"{self.name} [{self.language}]" if self.language else self.name

    @property
    def group(self) -> tuple:
        """Mesma obra em idiomas diferentes = mesmo grupo (usado para não vazar traduções na validação)."""
        return self.work_id or (self.path, self.name)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", fold(text)).strip("-")


def assign_work_ids(works: list[Work]) -> None:
    """
    Cada obra (pasta do título) é um ID: o nome da pasta em minúsculas, sem acentos e com hífens
    ('My Mexican GF Mom' -> 'my-mexican-gf-mom'; '10482' -> '10482'). Todos os idiomas da mesma obra
    compartilham o ID. Se duas obras diferentes gerarem o mesmo ID, acrescenta um hash curto do caminho.
    """
    def base(w: Work) -> str:
        return slugify(w.name) or "obra"

    owners: dict[str, set] = {}
    for w in works:
        owners.setdefault(base(w), set()).add((w.path, w.name))
    for w in works:
        b = base(w)
        if len(owners[b]) > 1:
            digest = hashlib.sha1("/".join(w.path + (w.name,)).encode("utf-8")).hexdigest()[:6]
            b = f"{b}-{digest}"
        w.work_id = b


@dataclass
class Report:
    warnings: list[str] = field(default_factory=list)
    ignored_files: int = 0
    txt_files: int = 0  # .txt + .docx candidatos
    converted: dict = field(default_factory=dict)  # (zip, caminho no zip) -> texto convertido de .docx

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def load_zip(path: Path, report: Report, min_chars: int = 0, merge_ranges: bool = True) -> list[Work]:
    """Lê o zip em memória (nada é extraído em disco) e devolve as obras (uma por obra+idioma)."""
    slots: dict[tuple, dict] = {}  # ((work_key, lang), chapter_key) -> {"prompt": ..., "output": ...}
    with zipfile.ZipFile(path) as zf:
        # .txt vem antes do .docx de mesmo nome (se existirem os dois, vale o .txt)
        infos = sorted((i for i in zf.infolist() if not i.is_dir()),
                       key=lambda i: (i.filename.rsplit(".", 1)[0], i.filename.lower().endswith(".docx"), i.filename))
        for info in infos:
            name = info.filename
            parts = PurePosixPath(name.replace("\\", "/")).parts
            if any(p.startswith(".") or p.startswith("~$") or p == "__MACOSX" for p in parts):
                continue
            rel = PurePosixPath(*parts)
            ext = rel.suffix.lower()
            if ext == ".doc":
                report.warn(f"{path.name}: '{name}' é .doc (formato antigo, não convertido) — salve como .docx")
                continue
            if ext not in (".txt", ".docx"):
                report.ignored_files += 1
                continue
            report.txt_files += 1
            cls = classify(rel, merge_ranges)
            if cls is None:
                report.warn(f"{path.name}: não consegui identificar prompt/output em '{name}' (ignorado)")
                continue
            if info.file_size > MAX_FILE_BYTES:
                report.warn(f"{path.name}: '{name}' é grande demais (> 64 MB), ignorado")
                continue
            with zf.open(info) as fh:
                raw = fh.read(MAX_FILE_BYTES + 1)
            if len(raw) > MAX_FILE_BYTES:
                report.warn(f"{path.name}: '{name}' é grande demais (> 64 MB), ignorado")
                continue
            slot = slots.setdefault(((cls.work_key, cls.lang), cls.key), {})
            if cls.role in slot:
                report.warn(f"{path.name}: {cls.role} duplicado para '{name}' (mantido o primeiro)")
                continue
            if ext == ".docx":
                try:
                    text = docx_to_text(raw)
                except ValueError as e:
                    report.warn(f"{path.name}: '{name}' não pôde ser convertido: {e} (ignorado)")
                    continue
                report.converted[(path.name, rel.as_posix())] = text
            else:
                text = decode_text(raw)
            slot[cls.role] = text

    by_work: dict[tuple, list[Chapter]] = {}
    for ((work_key, lang), ckey), slot in sorted(slots.items(), key=lambda kv: kv[0]):
        label = "/".join(work_key + (f"[{lang}]",) if lang else work_key) + "/" + key_label(ckey)
        has_p, has_o = "prompt" in slot, "output" in slot
        if not has_p or not has_o:
            falta = "output" if has_p else "prompt"
            report.warn(f"{path.name}: capítulo '{label}' sem {falta} (ignorado)")
            continue
        if not slot["prompt"]:
            report.warn(f"{path.name}: prompt vazio em '{label}' (ignorado)")
            continue
        if not slot["output"] or len(slot["output"]) < min_chars:
            report.warn(f"{path.name}: output vazio/curto demais em '{label}' (ignorado)")
            continue
        by_work.setdefault((work_key, lang), []).append(
            Chapter(ckey, slot["prompt"], slot["output"], key_label(ckey))
        )

    # pasta "embrulho" comum a todas as obras (ex.: bimbo-story/) não é informação útil
    keys = list(by_work)
    drop_first = bool(keys) and all(len(k[0]) >= 2 and k[0][0] == keys[0][0][0] for k in keys)

    works = []
    for (work_key, lang), chapters in by_work.items():
        chapters.sort(key=lambda c: c.key)
        title = work_key[-1] if work_key else path.stem
        parent = work_key[:-1]
        if drop_first:
            parent = parent[1:]
        works.append(Work(title, path.name, chapters, lang, tuple(parent)))
    return works


# --------------------------------------------------------------------------- #
# Construção dos exemplos
# --------------------------------------------------------------------------- #

MODES = {
    "work": "Uma obra = um exemplo multi-turno (prompt cap.1 → cap.1 → prompt cap.2 → …)",
    "chapter": "Um exemplo por capítulo, com os capítulos anteriores como contexto",
    "flat": "Pares independentes prompt → capítulo, sem memória das outras partes",
}
FORMATS = {
    "messages": "{\"messages\": [{role, content}]}  (OpenAI / TRL / Axolotl / HF chat)",
    "sharegpt": "{\"conversations\": [{from, value}]}  (ShareGPT / LLaMA-Factory)",
    "prompt-completion": "{\"prompt\": [...], \"completion\": [...]}  (TRL: perda só no capítulo final)",
}
SHAREGPT_ROLES = {"system": "system", "user": "human", "assistant": "gpt"}


@dataclass
class Config:
    mode: str = "work"
    fmt: str = "messages"
    system: str | None = None
    max_tokens: int | None = None
    context: int | None = None  # nº de capítulos anteriores (mode=chapter); None = todos
    chars_per_token: float = 3.5
    meta: bool = True


def est_tokens(text: str, cpt: float) -> int:
    return math.ceil(len(text) / cpt) if text else 0


def _messages(system, pairs):
    msgs = [{"role": "system", "content": system}] if system else []
    for ch in pairs:
        msgs.append({"role": "user", "content": ch.prompt})
        msgs.append({"role": "assistant", "content": ch.output})
    return msgs


def build_records(work: Work, cfg: Config, report: Report) -> list[dict]:
    """Retorna registros internos {'messages': [...], 'meta': {...}} de uma obra."""
    chs = work.chapters
    n = len(chs)
    cpt = cfg.chars_per_token
    sys_t = est_tokens(cfg.system or "", cpt)
    cost = [est_tokens(c.prompt, cpt) + est_tokens(c.output, cpt) for c in chs]
    limit = cfg.max_tokens

    def record(first: int, last: int, target: int) -> dict:
        """Exemplo com os capítulos first..last (inclusive); o alvo é o capítulo `target`."""
        pairs = chs[first : last + 1]
        msgs = _messages(cfg.system, pairs)
        tokens = sys_t + sum(cost[first : last + 1])
        meta = {
            "title": work.name,
            "language": work.language or None,
            "path": list(work.path),
            "source": work.source,
            "chapters": [first + 1, last + 1] if cfg.mode == "work" else [target + 1, target + 1],
            "total_chapters": n,
            "approx_tokens": tokens,
        }
        a, b = meta["chapters"]
        span = f"c{a:03d}" if a == b else f"c{a:03d}-{b:03d}"
        rid = f"{work.work_id}.{work.language or 'und'}.{span}"
        return {"id": rid, "work_id": work.work_id, "messages": msgs, "meta": meta}

    records: list[dict] = []
    if cfg.mode == "work":
        start = 0
        while start < n:
            end = start
            total = sys_t + cost[start]
            if limit and total > limit:
                report.warn(f"{work.name}: capítulo '{chs[start].label}' sozinho excede ~{limit} tokens")
            while end + 1 < n and (not limit or total + cost[end + 1] <= limit):
                end += 1
                total += cost[end]
            records.append(record(start, end, start))
            start = end + 1
    elif cfg.mode == "chapter":
        for i in range(n):
            s = 0 if cfg.context is None else max(0, i - cfg.context)
            while limit and s < i and sys_t + sum(cost[s : i + 1]) > limit:
                s += 1
            if limit and sys_t + sum(cost[s : i + 1]) > limit:
                report.warn(f"{work.name}: capítulo '{chs[i].label}' sozinho excede ~{limit} tokens")
            records.append(record(s, i, i))
    else:  # flat
        for i in range(n):
            records.append(record(i, i, i))
    return records


def render(rec: dict, cfg: Config) -> dict:
    msgs = rec["messages"]
    head = {"id": rec["id"], "work_id": rec["work_id"]}
    if cfg.fmt == "messages":
        out = {"messages": msgs}
    elif cfg.fmt == "sharegpt":
        out = {"conversations": [{"from": SHAREGPT_ROLES[m["role"]], "value": m["content"]} for m in msgs]}
    else:  # prompt-completion (conversacional, padrão do TRL)
        out = {"prompt": msgs[:-1], "completion": msgs[-1:]}
    out = {**head, **out}
    if cfg.meta:
        out["meta"] = rec["meta"]
    return out


def split_works(works: list[Work], frac: float, seed: int, report: Report):
    """Separa treino/validação POR OBRA (todas as traduções de uma obra ficam do mesmo lado)."""
    if frac <= 0:
        return works, []
    groups = sorted({w.group for w in works})
    if len(groups) < 2:
        report.warn("Validação ignorada: é preciso ter pelo menos 2 obras para separar por obra.")
        return works, []
    random.Random(seed).shuffle(groups)
    n_val = min(len(groups) - 1, max(1, round(len(groups) * frac)))
    val_groups = set(groups[:n_val])
    return [w for w in works if w.group not in val_groups], [w for w in works if w.group in val_groups]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def pick_output_dir(base: Path) -> Path:
    if not base.exists() or not any(base.iterdir()):
        return base
    i = 2
    while base.with_name(f"{base.name}_{i}").exists():
        i += 1
    return base.with_name(f"{base.name}_{i}")


def compute_stats(works: list[Work], records: list[dict], cpt: float) -> dict:
    chapters = [c for w in works for c in w.chapters]
    chars = sum(len(c.prompt) + len(c.output) for c in chapters)
    tok = [r["meta"]["approx_tokens"] for r in records]
    return {
        "works": len(works),
        "chapters": len(chapters),
        "records": len(records),
        "chars": chars,
        "approx_tokens_unique": math.ceil(chars / cpt),
        "approx_tokens_total_in_records": sum(tok),
        "approx_tokens_longest_record": max(tok) if tok else 0,
    }


# --------------------------------------------------------------------------- #
# Entrada do usuário: arrastar e soltar + perguntas
# --------------------------------------------------------------------------- #

def _to_path(token: str) -> Path:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        token = token[1:-1]
    if token.startswith("file://"):
        token = unquote(urlparse(token).path)
        if re.match(r"^/[A-Za-z]:", token):  # file:///C:/...
            token = token[1:]
    return Path(os.path.expanduser(token))


def parse_dropped_paths(raw: str) -> list[Path]:
    """
    Interpreta o que o terminal cola ao arrastar arquivo: aspas simples/duplas,
    espaços escapados com '\\', file:// e vários arquivos de uma vez.
    """
    raw = raw.strip().replace("\x00", "")
    if not raw:
        return []
    variants = [raw]
    if os.name != "nt":
        variants.append(re.sub(r"\\(.)", r"\1", raw))
    for v in variants:
        p = _to_path(v)
        if p.exists():
            return [p]
    try:
        if os.name == "nt":
            toks = [a or b for a, b in re.findall(r'"([^"]*)"|(\S+)', raw)]
        else:
            toks = shlex.split(raw)
    except ValueError:
        toks = [raw]
    return [_to_path(t) for t in toks]


def is_zip(p: Path) -> bool:
    try:
        return p.is_file() and zipfile.is_zipfile(p)
    except OSError:
        return False


def prompt_for_zips() -> list[Path]:
    print()
    print(bold("Arraste o(s) arquivo(s) .zip para esta janela") + " e pressione Enter")
    print(dim("(ou digite o caminho; Enter vazio para sair)"))
    while True:
        try:
            raw = input(cyan("› "))
        except (EOFError, KeyboardInterrupt):
            print()
            return []
        if not raw.strip():
            return []
        paths = parse_dropped_paths(raw)
        bad = [p for p in paths if not is_zip(p)]
        if paths and not bad:
            return paths
        for p in bad or [Path(raw)]:
            print(red(f"  ✗ não encontrei um .zip válido em: {p}"))


def ask(question: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{question}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(130)
    return ans or default


def choose(title: str, options: dict[str, str], default: str) -> str:
    print()
    print(bold(title))
    keys = list(options)
    for i, k in enumerate(keys, 1):
        mark = " (padrão)" if k == default else ""
        print(f"  {cyan(str(i))}) {bold(k)}{mark} — {options[k]}")
    while True:
        ans = ask("Escolha", str(keys.index(default) + 1))
        if ans.isdigit() and 1 <= int(ans) <= len(keys):
            return keys[int(ans) - 1]
        if ans in options:
            return ans
        print(red("  opção inválida"))


def read_system(value: str | None) -> str | None:
    if not value:
        return None
    if value.startswith("@") and Path(value[1:]).expanduser().is_file():
        return decode_text(Path(value[1:]).expanduser().read_bytes()) or None
    return value.strip() or None


def parse_int_or_none(text: str) -> int | None:
    text = text.strip().lower().replace("_", "").replace(".", "")
    if text in ("", "0", "todos", "todas", "sem", "nenhum"):
        return None
    mult = 1
    if text.endswith("k"):
        text, mult = text[:-1], 1000
    try:
        v = int(float(text.replace(",", ".")) * mult)
    except ValueError:
        raise ValueError(f"número inválido: {text!r}")
    return v if v > 0 else None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="story_dataset.py",
        description="Gera dataset JSONL (prompt + output por capítulo) a partir de um .zip de .txt.",
        epilog="Sem argumentos, abre o modo interativo: arraste o .zip para o terminal.",
    )
    p.add_argument("zips", nargs="*", help="um ou mais arquivos .zip (também vale arrastar e soltar)")
    p.add_argument("-o", "--output", help="pasta de saída (padrão: <zip>_dataset ao lado do zip)")
    p.add_argument("-m", "--mode", choices=list(MODES), help="; ".join(f"{k}: {v}" for k, v in MODES.items()))
    p.add_argument("-f", "--format", dest="fmt", choices=list(FORMATS), help="formato das linhas do JSONL")
    p.add_argument("-s", "--system", help="system prompt (texto, ou @arquivo.txt)")
    p.add_argument("--max-tokens", help="limite aproximado de tokens por exemplo (ex.: 32000 ou 32k)")
    p.add_argument("--context", help="mode=chapter: nº de capítulos anteriores como contexto (padrão: todos)")
    p.add_argument("--chars-per-token", type=float, default=3.5, help="estimativa de caracteres por token (padrão 3.5)")
    p.add_argument("--min-chars", type=int, default=0, help="descarta capítulos cujo output tenha menos caracteres")
    p.add_argument("--val", type=float, help="fração de OBRAS para validation.jsonl (ex.: 0.1)")
    p.add_argument("--seed", type=int, default=42, help="semente do sorteio de validação")
    p.add_argument("--split-languages", action=argparse.BooleanOptionalAction, default=None,
                   help="grava um train.jsonl por idioma (pastas en/, es/, pt-br/…); padrão: sim se houver mais de um idioma")
    p.add_argument("--languages", help="só inclui estes idiomas, separados por vírgula (ex.: ptbr,en)")
    p.add_argument("--no-merge-ranges", action="store_true",
                   help="não junta pastas de faixa de capítulos (ch1-10, ch10-20…) na mesma obra")
    p.add_argument("--no-save-txt", action="store_true",
                   help="não salva em disco os .txt convertidos a partir de .docx (padrão: salva em txt_convertidos/)")
    p.add_argument("--no-meta", action="store_true", help="não inclui o campo 'meta' nas linhas")
    p.add_argument("--dry-run", action="store_true", help="só mostra o que foi detectado, sem gerar arquivos")
    p.add_argument("-y", "--yes", action="store_true", help="não faz perguntas; usa padrões/flags")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def lang_dirname(code: str) -> str:
    return code.lower() if code else "und"


def print_detection(works: list[Work], report: Report) -> None:
    if works:
        print()
        print(bold("Detectado:"))
    labels = [w.label for w in works]
    width = min(max([len(x) for x in labels] + [8]), 50)
    print(dim(f"  {'ID da obra':<30} {'Título [idioma]':<{width}}"))
    for w, label in zip(works, labels):
        chars = sum(len(c.prompt) + len(c.output) for c in w.chapters)
        first, last = w.chapters[0].label, w.chapters[-1].label
        where = dim(f"  {'/'.join(w.path)}") if w.path else ""
        print(f"  • {w.work_id[:30]:<30} {label[:width]:<{width}}  {len(w.chapters):>4} cap.  ({first} → {last})  {fmt_int(chars)} caracteres{where}")
    langs = sorted({w.language or "?" for w in works})
    if works and langs != ["?"]:
        print(dim(f"  idiomas: {', '.join(langs)}"))
    if report.warnings:
        print()
        print(yellow(f"Avisos ({len(report.warnings)}):"))
        for msg in report.warnings[:15]:
            print(yellow(f"  ! {msg}"))
        if len(report.warnings) > 15:
            print(yellow(f"  … e mais {len(report.warnings) - 15}"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    interactive = sys.stdin.isatty() and not args.yes

    print(bold("story_dataset") + dim(f" v{__version__} — gerador de dataset de fanfics/romances (prompt + output por capítulo)"))

    zips = [p for a in args.zips for p in parse_dropped_paths(a)]
    if not zips:
        if not interactive:
            print(red("Nenhum .zip informado. Use: story_dataset.py arquivo.zip"), file=sys.stderr)
            return 2
        zips = prompt_for_zips()
        if not zips:
            return 1
    for z in zips:
        if not is_zip(z):
            print(red(f"✗ '{z}' não é um .zip válido"), file=sys.stderr)
            return 2

    # ---- leitura ---------------------------------------------------------
    report = Report()
    works: list[Work] = []
    for z in zips:
        try:
            found = load_zip(z, report, args.min_chars, not args.no_merge_ranges)
        except zipfile.BadZipFile as e:
            print(red(f"✗ zip corrompido ({z.name}): {e}"), file=sys.stderr)
            return 2
        works.extend(found)

    assign_work_ids(works)
    if report.converted:
        print(cyan(f"↻ {len(report.converted)} arquivo(s) .docx convertido(s) para texto antes de gerar o dataset"))
    if not works:
        print_detection([], report)
        if report.txt_files == 0:
            print(red("\nO zip não contém nenhum arquivo .txt/.docx (só pastas ou outros formatos)."), file=sys.stderr)
        else:
            print(red("\nNenhum par prompt/output encontrado."), file=sys.stderr)
            print("Nomeie os arquivos assim (dentro de uma pasta por obra, ou na raiz do zip):\n"
                  "  001_prompt.txt + 001_output.txt   |   prompt_01.txt + output_01.txt   |\n"
                  "  prompts/01.txt + outputs/01.txt   |   cap01/prompt.txt + cap01/output.txt\n"
                  "  Obra/eng/prompt/01.txt + Obra/eng/output/01.txt  (idioma em pasta)", file=sys.stderr)
        return 1

    if args.languages:
        wanted = set()
        for item in args.languages.split(","):
            code = lang_of(item.strip())
            if not code:
                print(red(f"✗ idioma desconhecido em --languages: {item!r}"), file=sys.stderr)
                return 2
            wanted.add(code)
        works = [w for w in works if w.language in wanted]
        if not works:
            print(red("✗ nenhuma obra nos idiomas pedidos"), file=sys.stderr)
            return 1

    print_detection(works, report)
    if args.dry_run:
        return 0

    # ---- configuração (flags > perguntas > padrões) ----------------------
    cfg = Config(chars_per_token=args.chars_per_token, meta=not args.no_meta)
    try:
        cfg.max_tokens = parse_int_or_none(args.max_tokens) if args.max_tokens is not None else None
        cfg.context = parse_int_or_none(args.context) if args.context is not None else None
    except ValueError as e:
        print(red(f"✗ {e}"), file=sys.stderr)
        return 2

    cfg.mode = args.mode or (choose("Como montar os exemplos?", MODES, "work") if interactive else "work")
    allowed = FORMATS if cfg.mode != "work" else {k: v for k, v in FORMATS.items() if k != "prompt-completion"}
    if args.fmt:
        cfg.fmt = args.fmt
        if cfg.fmt not in allowed:
            print(red("✗ --format prompt-completion não combina com --mode work "
                      "(use chapter ou flat, ou escolha messages/sharegpt)"), file=sys.stderr)
            return 2
    else:
        cfg.fmt = choose("Formato de saída?", allowed, "messages") if interactive else "messages"

    if args.system is not None:
        cfg.system = read_system(args.system)
    elif interactive:
        print()
        cfg.system = read_system(ask("System prompt (Enter = nenhum; @arquivo.txt para ler de arquivo)"))

    if args.max_tokens is None and interactive and cfg.mode != "flat":
        try:
            cfg.max_tokens = parse_int_or_none(ask("Limite aprox. de tokens por exemplo (ex.: 32k; Enter = sem limite)"))
        except ValueError as e:
            print(yellow(f"  {e} — sem limite"))
    if cfg.mode == "chapter" and args.context is None and interactive:
        try:
            cfg.context = parse_int_or_none(ask("Quantos capítulos anteriores como contexto? (Enter = todos)"))
        except ValueError as e:
            print(yellow(f"  {e} — todos"))

    val = args.val
    if val is None:
        val = 0.0
        if interactive and len(works) >= 2:
            try:
                val = float(ask("Fração de obras para validação (0 = nenhuma)", "0").replace(",", "."))
            except ValueError:
                print(yellow("  valor inválido — sem validação"))
    if not 0 <= val < 1:
        print(red("✗ --val deve estar entre 0 e 1"), file=sys.stderr)
        return 2

    n_langs = len({w.language for w in works})
    split_langs = args.split_languages
    if split_langs is None:
        split_langs = n_langs > 1
        if interactive and n_langs > 1:
            ans = ask("Separar a saída por idioma (uma pasta por idioma)? (S/n)", "S").lower()
            split_langs = ans not in ("n", "nao", "não", "no")

    # ---- geração ---------------------------------------------------------
    train_works, val_works = split_works(works, val, args.seed, report)

    def collect(ws: list[Work]) -> list[dict]:
        out: list[dict] = []
        for w in ws:
            out.extend(build_records(w, cfg, report))
        return out

    if args.output:
        out_dir = Path(args.output).expanduser()
    else:
        base = zips[0].parent / (f"{zips[0].stem}_dataset" if len(zips) == 1 else "dataset_merged")
        out_dir = pick_output_dir(base)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        out_dir = pick_output_dir(Path.cwd() / out_dir.name)
        out_dir.mkdir(parents=True, exist_ok=True)

    converted_dir = None
    if report.converted and not args.no_save_txt:
        converted_dir = out_dir / "txt_convertidos"
        multi = len({k[0] for k in report.converted}) > 1
        for (zname, rel), text in report.converted.items():
            parts_ = [x for x in PurePosixPath(rel).with_suffix(".txt").parts if x not in ("", ".", "..", "/")]
            if multi:
                parts_.insert(0, Path(zname).stem)
            dest = converted_dir.joinpath(*parts_)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text + "\n", encoding="utf-8")

    # partes: [(subpasta, treino, validação)]; "" = tudo junto na pasta de saída
    if split_langs:
        codes = sorted({w.language for w in works})
        parts = [(lang_dirname(c), [w for w in train_works if w.language == c],
                  [w for w in val_works if w.language == c]) for c in codes]
    else:
        parts = [("", train_works, val_works)]

    info = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "sources": [z.name for z in zips],
        "config": {
            "mode": cfg.mode, "format": cfg.fmt, "system": cfg.system,
            "max_tokens": cfg.max_tokens, "context": cfg.context,
            "chars_per_token": cfg.chars_per_token, "val": val, "seed": args.seed,
            "split_languages": split_langs,
        },
        "works": [
            {"work_id": w.work_id, "title": w.name, "language": w.language or None,
             "path": list(w.path), "chapters": len(w.chapters), "source": w.source}
            for w in works
        ],
        "docx_converted": sorted(f"{z}:{r}" for z, r in report.converted),
        "parts": {},
        "warnings": report.warnings,
    }
    print()
    print(green(bold("✓ Dataset gerado!")))
    print(f"  pasta: {out_dir}")
    for sub, tw, vw in parts:
        target = out_dir / sub if sub else out_dir
        target.mkdir(parents=True, exist_ok=True)
        t_recs, v_recs = collect(tw), collect(vw)
        write_jsonl(target / "train.jsonl", [render(r, cfg) for r in t_recs])
        if v_recs:
            write_jsonl(target / "validation.jsonl", [render(r, cfg) for r in v_recs])
        st = compute_stats(tw, t_recs, cfg.chars_per_token)
        info["parts"][sub or "all"] = {
            "train": st,
            "validation": compute_stats(vw, v_recs, cfg.chars_per_token) if v_recs else None,
        }
        label = f"{sub}/train.jsonl" if sub else "train.jsonl"
        print(f"  {label:<22} {fmt_int(st['records'])} exemplos  ({st['works']} obras, {fmt_int(st['chapters'])} cap., "
              f"~{fmt_int(st['approx_tokens_unique'])} tokens, maior ≈ {fmt_int(st['approx_tokens_longest_record'])})")
        if v_recs:
            sv = info["parts"][sub or "all"]["validation"]
            vlabel = f"{sub}/validation.jsonl" if sub else "validation.jsonl"
            print(f"  {vlabel:<22} {fmt_int(sv['records'])} exemplos  ({sv['works']} obras, {fmt_int(sv['chapters'])} cap.)")
    (out_dir / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if converted_dir:
        print(f"  .docx → .txt:  {len(report.converted)} arquivo(s) salvos em {converted_dir}")
    print(f"  modo/formato: {cfg.mode} / {cfg.fmt}")
    if report.warnings:
        print(yellow(f"  avisos: {len(report.warnings)} (veja dataset_info.json)"))
    first = (out_dir / parts[0][0] / "train.jsonl") if parts[0][0] else (out_dir / "train.jsonl")
    print(dim("\n  from datasets import load_dataset\n"
              f"  ds = load_dataset('json', data_files='{first}')"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrompido.")
        raise SystemExit(130)
