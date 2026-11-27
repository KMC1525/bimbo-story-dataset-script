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
import json
import math
import os
import random
import re
import shlex
import sys
import unicodedata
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

MAX_FILE_BYTES = 64 * 1024 * 1024  # proteção contra zip bomb: por arquivo


def tokenize(name: str) -> list[str]:
    """'Capítulo_01-Prompt' -> ['capitulo', '01', 'prompt']"""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z]+|\d+", s.lower())


def work_suffix(stem: str) -> str:
    """Nome da obra embutido no arquivo ('Coração_01_prompt' -> 'Coração'), preservando caixa/acentos."""
    parts = []
    for tok in re.findall(r"[^\W\d_]+|\d+", stem):
        folded = tokenize(tok)
        if tok.isdigit() or (folded and folded[0] in PROMPT_WORDS | OUTPUT_WORDS):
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


def chapter_key(nums: tuple, words: tuple) -> tuple:
    """Chave ordenável de um capítulo: prólogo < numerados < outros < epílogo."""
    w = " ".join(words)
    if nums:
        return (1, nums, w)
    if set(words) & FIRST_WORDS:
        return (0, (), w)
    if set(words) & LAST_WORDS:
        return (3, (), w)
    return (2, (), w)


def classify(rel: PurePosixPath):
    """
    Descobre (papel, obra, capítulo) de um .txt a partir do caminho dentro do zip.
    Retorna None se não for possível. Layouts reconhecidos:
      obra/001_prompt.txt  + obra/001_output.txt
      obra/prompt_001.txt  + obra/output_001.txt
      obra/prompts/001.txt + obra/outputs/001.txt
      obra/001/prompt.txt  + obra/001/output.txt        (uma pasta por capítulo)
      obraA_001_prompt.txt (várias obras na mesma pasta: o nome vira a obra)
    """
    dirs = list(rel.parts[:-1])
    role, nums, words = parse_tokens(tokenize(rel.stem))
    suffix = ""

    if role:
        work = dirs
        if not nums and not words:  # "prompt.txt": o capítulo é o nome da pasta
            if not dirs:
                return None
            _, nums, words = parse_tokens(tokenize(dirs[-1]))
            if not nums and not words:
                return None
            work = dirs[:-1]
        elif nums:
            suffix = work_suffix(rel.stem)
    else:  # sem papel no nome do arquivo: tenta pela pasta (prompts/ outputs/)
        if not dirs:
            return None
        drole, dn, dw = parse_tokens(tokenize(dirs[-1]))
        if not drole or dn or dw:
            return None
        role, work = drole, dirs[:-1]
        _, nums, words = parse_tokens(tokenize(rel.stem))
        if not nums and not words:
            return None
        if nums:
            suffix = work_suffix(rel.stem)

    work_key = tuple(work) + ((suffix,) if suffix else ())
    return role, work_key, chapter_key(nums, words)


def decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("latin-1")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.strip()


@dataclass
class Chapter:
    key: tuple
    prompt: str
    output: str
    label: str  # nome legível (ex.: "001")


@dataclass
class Work:
    name: str
    source: str  # nome do zip
    chapters: list[Chapter] = field(default_factory=list)


@dataclass
class Report:
    warnings: list[str] = field(default_factory=list)
    ignored_files: int = 0

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def load_zip(path: Path, report: Report, min_chars: int = 0) -> list[Work]:
    """Lê o zip em memória (nada é extraído em disco) e devolve as obras."""
    # (work_key, chapter_key) -> {"prompt": text, "output": text, "names": {...}}
    slots: dict[tuple, dict] = {}
    with zipfile.ZipFile(path) as zf:
        infos = sorted((i for i in zf.infolist() if not i.is_dir()), key=lambda i: i.filename)
        for info in infos:
            name = info.filename
            parts = PurePosixPath(name.replace("\\", "/")).parts
            if any(p.startswith(".") or p == "__MACOSX" for p in parts):
                continue
            rel = PurePosixPath(*parts)
            if rel.suffix.lower() != ".txt":
                report.ignored_files += 1
                continue
            cls = classify(rel)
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
            role, work_key, ckey = cls
            slot = slots.setdefault((work_key, ckey), {})
            if role in slot:
                report.warn(f"{path.name}: {role} duplicado para '{name}' (mantido o primeiro)")
                continue
            slot[role] = decode_text(raw)
            slot[role + "_name"] = rel.stem

    by_work: dict[tuple, list[Chapter]] = {}
    for (work_key, ckey), slot in sorted(slots.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        label = "/".join(work_key + ("_".join(map(str, ckey[1])) or ckey[2] or "?",))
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
        chapter_label = "_".join(map(str, ckey[1])) or ckey[2]
        by_work.setdefault(work_key, []).append(
            Chapter(ckey, slot["prompt"], slot["output"], chapter_label)
        )

    works = []
    for work_key, chapters in by_work.items():
        chapters.sort(key=lambda c: c.key)
        works.append(Work("/".join(work_key) or path.stem, path.name, chapters))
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
            "work": work.name,
            "source": work.source,
            "chapters": [first + 1, last + 1] if cfg.mode == "work" else [target + 1, target + 1],
            "total_chapters": n,
            "approx_tokens": tokens,
        }
        return {"messages": msgs, "meta": meta}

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
    if cfg.fmt == "messages":
        out = {"messages": msgs}
    elif cfg.fmt == "sharegpt":
        out = {"conversations": [{"from": SHAREGPT_ROLES[m["role"]], "value": m["content"]} for m in msgs]}
    else:  # prompt-completion (conversacional, padrão do TRL)
        out = {"prompt": msgs[:-1], "completion": msgs[-1:]}
    if cfg.meta:
        out["meta"] = rec["meta"]
    return out


def split_works(works: list[Work], frac: float, seed: int, report: Report):
    """Separa treino/validação POR OBRA (evita vazamento entre capítulos da mesma história)."""
    if frac <= 0:
        return works, []
    if len(works) < 2:
        report.warn("Validação ignorada: é preciso ter pelo menos 2 obras para separar por obra.")
        return works, []
    shuffled = works[:]
    random.Random(seed).shuffle(shuffled)
    n_val = min(len(works) - 1, max(1, round(len(works) * frac)))
    return shuffled[n_val:], shuffled[:n_val]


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
    p.add_argument("--no-meta", action="store_true", help="não inclui o campo 'meta' nas linhas")
    p.add_argument("--dry-run", action="store_true", help="só mostra o que foi detectado, sem gerar arquivos")
    p.add_argument("-y", "--yes", action="store_true", help="não faz perguntas; usa padrões/flags")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def print_detection(works: list[Work], report: Report) -> None:
    print()
    print(bold("Detectado:"))
    width = max((len(w.name) for w in works), default=10)
    width = min(max(width, 8), 50)
    for w in works:
        chars = sum(len(c.prompt) + len(c.output) for c in w.chapters)
        first, last = w.chapters[0].label, w.chapters[-1].label
        print(f"  • {w.name[:width]:<{width}}  {len(w.chapters):>4} cap.  ({first} → {last})  {fmt_int(chars)} caracteres")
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
            found = load_zip(z, report, args.min_chars)
        except zipfile.BadZipFile as e:
            print(red(f"✗ zip corrompido ({z.name}): {e}"), file=sys.stderr)
            return 2
        works.extend(found)

    if not works:
        print_detection([], report)
        print(red("\nNenhum par prompt/output encontrado."), file=sys.stderr)
        print("Nomeie os arquivos assim (dentro de uma pasta por obra, ou na raiz do zip):\n"
              "  001_prompt.txt + 001_output.txt   |   prompt_01.txt + output_01.txt   |\n"
              "  prompts/01.txt + outputs/01.txt   |   cap01/prompt.txt + cap01/output.txt", file=sys.stderr)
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

    # ---- geração ---------------------------------------------------------
    train_works, val_works = split_works(works, val, args.seed, report)

    def collect(ws: list[Work]) -> list[dict]:
        out: list[dict] = []
        for w in ws:
            out.extend(build_records(w, cfg, report))
        return out

    train_recs, val_recs = collect(train_works), collect(val_works)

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

    write_jsonl(out_dir / "train.jsonl", [render(r, cfg) for r in train_recs])
    if val_recs:
        write_jsonl(out_dir / "validation.jsonl", [render(r, cfg) for r in val_recs])

    info = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "sources": [z.name for z in zips],
        "config": {
            "mode": cfg.mode, "format": cfg.fmt, "system": cfg.system,
            "max_tokens": cfg.max_tokens, "context": cfg.context,
            "chars_per_token": cfg.chars_per_token, "val": val, "seed": args.seed,
        },
        "train": compute_stats(train_works, train_recs, cfg.chars_per_token),
        "validation": compute_stats(val_works, val_recs, cfg.chars_per_token) if val_recs else None,
        "warnings": report.warnings,
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- resumo ----------------------------------------------------------
    t = info["train"]
    print()
    print(green(bold("✓ Dataset gerado!")))
    print(f"  pasta:        {out_dir}")
    print(f"  train.jsonl:  {fmt_int(t['records'])} exemplos  ({t['works']} obras, {fmt_int(t['chapters'])} capítulos)")
    if val_recs:
        v = info["validation"]
        print(f"  validation:   {fmt_int(v['records'])} exemplos  ({v['works']} obras, {fmt_int(v['chapters'])} capítulos)")
    print(f"  tokens (~):   {fmt_int(t['approx_tokens_unique'])} únicos · maior exemplo ≈ {fmt_int(t['approx_tokens_longest_record'])}")
    print(f"  modo/formato: {cfg.mode} / {cfg.fmt}")
    if report.warnings:
        print(yellow(f"  avisos:       {len(report.warnings)} (veja dataset_info.json)"))
    print(dim("\n  from datasets import load_dataset\n"
              f"  ds = load_dataset('json', data_files='{out_dir / 'train.jsonl'}')"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrompido.")
        raise SystemExit(130)
