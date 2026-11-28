import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import story_dataset as sd  # noqa: E402


def make_zip(tmp: Path, files: dict, name="obra.zip") -> Path:
    path = tmp / name
    with zipfile.ZipFile(path, "w") as zf:
        for fname, content in files.items():
            zf.writestr(fname, content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


def load(path, min_chars=0):
    report = sd.Report()
    return sd.load_zip(path, report, min_chars), report


class ClassifyLayouts(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def chapters(self, files):
        works, report = load(make_zip(self.tmp, files))
        return works, report

    def test_suffix_layout_in_folder(self):
        works, rep = self.chapters({
            "minha_fic/001_prompt.txt": "p1", "minha_fic/001_output.txt": "o1",
            "minha_fic/002_prompt.txt": "p2", "minha_fic/002_output.txt": "o2",
        })
        self.assertEqual([w.name for w in works], ["minha_fic"])
        self.assertEqual([(c.prompt, c.output) for c in works[0].chapters], [("p1", "o1"), ("p2", "o2")])
        self.assertEqual(rep.warnings, [])

    def test_prefix_layout_root_uses_zip_name_and_natural_order(self):
        works, _ = self.chapters({
            "prompt_10.txt": "p10", "output_10.txt": "o10",
            "prompt_2.txt": "p2", "output_2.txt": "o2",
        })
        self.assertEqual(works[0].name, "obra")
        self.assertEqual([c.output for c in works[0].chapters], ["o2", "o10"])

    def test_role_folders(self):
        works, _ = self.chapters({
            "fic/prompts/01.txt": "p1", "fic/outputs/01.txt": "o1",
            "fic/prompts/02.txt": "p2", "fic/outputs/02.txt": "o2",
        })
        self.assertEqual(works[0].name, "fic")
        self.assertEqual(len(works[0].chapters), 2)

    def test_chapter_folders(self):
        works, _ = self.chapters({
            "fic/cap01/prompt.txt": "p1", "fic/cap01/output.txt": "o1",
            "fic/cap02/prompt.txt": "p2", "fic/cap02/output.txt": "o2",
        })
        self.assertEqual(works[0].name, "fic")
        self.assertEqual([c.output for c in works[0].chapters], ["o1", "o2"])

    def test_several_works_in_same_folder(self):
        works, _ = self.chapters({
            "obraA_01_prompt.txt": "a", "obraA_01_output.txt": "A",
            "obraB_01_prompt.txt": "b", "obraB_01_output.txt": "B",
        })
        self.assertEqual(sorted(w.name for w in works), ["obraA", "obraB"])

    def test_capitulo_as_output_name(self):
        works, _ = self.chapters({"prompt_01.txt": "p", "capitulo_01.txt": "o"})
        self.assertEqual(works[0].chapters[0].output, "o")

    def test_prologue_and_epilogue_ordering(self):
        works, _ = self.chapters({
            "x/epilogo_prompt.txt": "pe", "x/epilogo_output.txt": "oe",
            "x/01_prompt.txt": "p1", "x/01_output.txt": "o1",
            "x/prologo_prompt.txt": "pp", "x/prologo_output.txt": "op",
        })
        self.assertEqual([c.output for c in works[0].chapters], ["op", "o1", "oe"])

    def test_junk_and_unpaired_are_reported(self):
        works, rep = self.chapters({
            "x/01_prompt.txt": "p1", "x/01_output.txt": "o1",
            "x/02_prompt.txt": "p2",                      # sem output
            "x/notas.txt": "?",                           # sem papel
            "__MACOSX/x/._01_prompt.txt": "lixo",
            "x/.DS_Store": "lixo", "x/capa.png": "img",
        })
        self.assertEqual(len(works[0].chapters), 1)
        self.assertEqual(len(rep.warnings), 2)
        self.assertEqual(rep.ignored_files, 1)  # só o .png conta como ignorado

    def test_encoding_and_newlines(self):
        works, _ = self.chapters({
            "a_prompt.txt": "﻿olá\r\nmundo  \n",
            "a_output.txt": "ação".encode("cp1252"),
        })
        ch = works[0].chapters[0]
        self.assertEqual(ch.prompt, "olá\nmundo")
        self.assertEqual(ch.output, "ação")

    def test_min_chars(self):
        works, rep = load(make_zip(self.tmp, {"1_prompt.txt": "p", "1_output.txt": "curto"}), min_chars=100)
        self.assertEqual(works, [])
        self.assertTrue(rep.warnings)


class LanguageLayouts(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def bimbo(self, extra=None):
        files = {}
        for rng, nums in (("ch1-10", (1, 2)), ("ch10-20", (10, 11))):
            for lang in ("eng", "esp", "ptbr"):
                for n in nums:
                    for role in ("prompt", "output"):
                        files[f"bimbo-story/{rng}/original/modern/My Fic/{lang}/{role}/{n}.txt"] = f"{lang}-{role}-{n}"
        files.update(extra or {})
        return make_zip(self.tmp, files, "bimbo-story.zip")

    def test_language_folders_and_ranges(self):
        works, rep = load(self.bimbo())
        self.assertEqual(rep.warnings, [])
        by_lang = {w.language: w for w in works}
        self.assertEqual(set(by_lang), {"en", "es", "pt-BR"})
        w = by_lang["pt-BR"]
        self.assertEqual(w.name, "My Fic")
        self.assertEqual(w.path, ("original", "modern"))
        self.assertEqual([c.output for c in w.chapters], [f"ptbr-output-{n}" for n in (1, 2, 10, 11)])

    def test_ranges_can_be_kept_apart(self):
        report = sd.Report()
        works = sd.load_zip(self.bimbo(), report, merge_ranges=False)
        self.assertEqual(len(works), 6)  # 2 faixas x 3 idiomas

    def test_language_in_file_name_and_role_inside_language(self):
        works, _ = load(make_zip(self.tmp, {
            "obra/01_prompt_pt-br.txt": "p", "obra/01_output_pt-br.txt": "o",
            "obra/01_prompt_EN.txt": "p", "obra/01_output_EN.txt": "o",
            "Titulo/eng/prompt/1.txt": "p", "Titulo/eng/output/1.txt": "o",
        }))
        self.assertEqual(sorted((w.name, w.language) for w in works),
                         [("Titulo", "en"), ("obra", "en"), ("obra", "pt-BR")])

    def test_only_folders_zip(self):
        report = sd.Report()
        z = make_zip(self.tmp, {"a/": "", "a/eng/": ""})
        self.assertEqual(sd.load_zip(z, report), [])
        self.assertEqual(report.txt_files, 0)

    def test_split_by_language_output_and_val_keeps_translations_together(self):
        extra = {}
        for role in ("prompt", "output"):
            extra[f"bimbo-story/ch1-10/original/modern/Other/eng/{role}/1.txt"] = role
        z = self.bimbo(extra)
        out = self.tmp / "out"
        self.assertEqual(sd.main([str(z), "-y", "-o", str(out), "--val", "0.5", "--seed", "1"]), 0)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["dataset_info.json", "en", "es", "pt-br"])
        has_val = {d: (out / d / "validation.jsonl").exists() for d in ("en", "es", "pt-br")}
        # "My Fic" (3 idiomas) ou "Other" (só en) vai para validação, nunca separados por idioma
        self.assertIn(has_val, ({"en": True, "es": True, "pt-br": True}, {"en": True, "es": False, "pt-br": False}))
        rec = json.loads((out / "pt-br" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0]) \
            if not has_val["pt-br"] else None
        if rec:
            self.assertEqual(rec["meta"]["language"], "pt-BR")

    def test_work_id_is_shared_across_languages_and_unique_per_work(self):
        z = self.bimbo({
            "bimbo-story/ch1-10/original/modern/10482/eng/prompt/1.txt": "p",
            "bimbo-story/ch1-10/original/modern/10482/eng/output/1.txt": "o",
            "bimbo-story/ch1-10/other/My Fic/eng/prompt/1.txt": "p",   # mesmo título, outro caminho
            "bimbo-story/ch1-10/other/My Fic/eng/output/1.txt": "o",
        })
        works, _ = load(z)
        sd.assign_work_ids(works)
        ids = {(w.path, w.name, w.language): w.work_id for w in works}
        a = {v for k, v in ids.items() if k[:2] == (("original", "modern"), "My Fic")}
        b = {v for k, v in ids.items() if k[:2] == (("other",), "My Fic")}
        self.assertEqual(len(a), 1)                      # en/es/pt-BR compartilham o ID
        self.assertEqual(len(b), 1)
        self.assertNotEqual(a, b)                        # colisão resolvida com hash
        self.assertTrue(next(iter(a)).startswith("my-fic-"))
        self.assertIn("10482", ids.values())             # pasta já é um ID: preservada

    def test_rows_carry_ids(self):
        out = self.tmp / "ids"
        sd.main([str(self.bimbo()), "-y", "-o", str(out), "-m", "chapter", "--no-meta"])
        rows = [json.loads(l) for l in (out / "pt-br" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["id"] for r in rows],
                         [f"my-fic.pt-BR.c{n:03d}" for n in (1, 2, 3, 4)])
        self.assertTrue(all(r["work_id"] == "my-fic" for r in rows))
        self.assertNotIn("meta", rows[0])
        info = json.loads((out / "dataset_info.json").read_text(encoding="utf-8"))
        self.assertEqual({w["work_id"] for w in info["works"]}, {"my-fic"})

    def test_no_split_and_language_filter(self):
        z = self.bimbo()
        out = self.tmp / "o2"
        sd.main([str(z), "-y", "-o", str(out), "--no-split-languages", "--languages", "ptbr,eng"])
        rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sorted(r["meta"]["language"] for r in rows), ["en", "pt-BR"])
        self.assertEqual(sd.main([str(z), "-y", "-o", str(out), "--languages", "klingon"]), 2)


W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def make_docx(body_xml: str, extra: str = "") -> bytes:
    xml = (f'<?xml version="1.0" encoding="UTF-8"?><w:document {W_NS} '
           f'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
           f'{extra}<w:body>{body_xml}</w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def para(*runs: str) -> str:
    return "<w:p>" + "".join(f"<w:r><w:t>{r}</w:t></w:r>" for r in runs) + "</w:p>"


class DocxConversion(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_paragraphs_runs_tabs_breaks(self):
        raw = make_docx(
            para("Olá, ", "mundo") + "<w:p/><w:p/><w:p/>" + para("Segundo") +
            "<w:p><w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br/><w:t>c</w:t></w:r></w:p>")
        self.assertEqual(sd.docx_to_text(raw), "Olá, mundo\n\nSegundo\na\tb\nc")

    def test_tables_deleted_text_and_textboxes(self):
        body = (
            "<w:tbl><w:tr><w:tc>" + para("A") + "</w:tc><w:tc>" + para("B") + "</w:tc></w:tr></w:tbl>"
            "<w:p><w:r><w:t>vivo</w:t></w:r><w:del><w:r><w:delText>morto</w:delText></w:r></w:del>"
            "<mc:AlternateContent><mc:Choice><w:r><w:t>duplicado</w:t></w:r></mc:Choice></mc:AlternateContent></w:p>"
        )
        self.assertEqual(sd.docx_to_text(make_docx(body)), "A\tB\nvivo")

    def test_invalid_and_dangerous_docx(self):
        with self.assertRaises(ValueError):
            sd.docx_to_text(b"isto nao e um zip")
        with self.assertRaises(ValueError):
            sd.docx_to_text(b"PK\x03\x04" + b"\0" * 30)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><w:document/>')
        with self.assertRaises(ValueError):
            sd.docx_to_text(buf.getvalue())

    def test_zip_with_docx_is_converted_before_building(self):
        files = {}
        for n in (1, 2):
            files[f"Obra/eng/prompt/{n}.docx"] = make_docx(para(f"pedido {n}"))
            files[f"Obra/eng/output/{n}.docx"] = make_docx(para(f"capitulo {n}", "!"))
        files["Obra/eng/prompt/3.txt"] = "pedido 3"              # mistura de .txt e .docx
        files["Obra/eng/output/3.txt"] = "capitulo 3"
        z = make_zip(self.tmp, files)
        out = self.tmp / "out"
        self.assertEqual(sd.main([str(z), "-y", "-o", str(out), "-m", "flat"]), 0)
        rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["messages"][1]["content"] for r in rows], ["capitulo 1!", "capitulo 2!", "capitulo 3"])
        saved = sorted(p.relative_to(out / "txt_convertidos").as_posix() for p in (out / "txt_convertidos").rglob("*.txt"))
        self.assertEqual(saved, ["Obra/eng/output/1.txt", "Obra/eng/output/2.txt",
                                 "Obra/eng/prompt/1.txt", "Obra/eng/prompt/2.txt"])
        self.assertEqual((out / "txt_convertidos/Obra/eng/output/1.txt").read_text(encoding="utf-8"), "capitulo 1!\n")

    def test_no_save_txt_txt_wins_over_docx_and_junk(self):
        files = {
            "a_prompt.txt": "p-txt", "a_prompt.docx": make_docx(para("p-docx")),
            "a_output.docx": make_docx(para("o-docx")),
            "~$a_output.docx": b"lock", "antigo_prompt.doc": b"\xd0\xcf",
            "b_prompt.docx": b"quebrado", "b_output.txt": "x",
        }
        works, rep = load(make_zip(self.tmp, files))
        self.assertEqual([(c.prompt, c.output) for c in works[0].chapters], [("p-txt", "o-docx")])
        self.assertEqual(sum("não pôde ser convertido" in w for w in rep.warnings), 1)
        self.assertEqual(sum(".doc (formato antigo" in w for w in rep.warnings), 1)
        out = self.tmp / "o"
        sd.main([str(make_zip(self.tmp, files, "x.zip")), "-y", "-o", str(out), "--no-save-txt"])
        self.assertFalse((out / "txt_convertidos").exists())


class Building(unittest.TestCase):
    def work(self, n=4, size=70):
        chs = [sd.Chapter((1, (i,), ""), f"prompt {i}", "x" * size, str(i)) for i in range(1, n + 1)]
        return sd.Work("w", "w.zip", chs)

    def test_work_mode_single_multiturn_record(self):
        recs = sd.build_records(self.work(), sd.Config(system="sys"), sd.Report())
        self.assertEqual(len(recs), 1)
        roles = [m["role"] for m in recs[0]["messages"]]
        self.assertEqual(roles, ["system"] + ["user", "assistant"] * 4)
        self.assertEqual(recs[0]["meta"]["chapters"], [1, 4])

    def test_work_mode_windows_by_token_limit(self):
        cfg = sd.Config(max_tokens=60, chars_per_token=1)  # cada capítulo ≈ 78 "tokens" → 1 por janela
        rep = sd.Report()
        recs = sd.build_records(self.work(size=20), sd.Config(max_tokens=60, chars_per_token=1), rep)
        self.assertEqual([r["meta"]["chapters"] for r in recs], [[1, 2], [3, 4]])
        recs = sd.build_records(self.work(size=100), cfg, rep)
        self.assertEqual(len(recs), 4)
        self.assertTrue(rep.warnings)

    def test_chapter_mode_context(self):
        recs = sd.build_records(self.work(), sd.Config(mode="chapter"), sd.Report())
        self.assertEqual([len(r["messages"]) for r in recs], [2, 4, 6, 8])
        recs = sd.build_records(self.work(), sd.Config(mode="chapter", context=1), sd.Report())
        self.assertEqual([len(r["messages"]) for r in recs], [2, 4, 4, 4])
        self.assertEqual(recs[3]["meta"]["chapters"], [4, 4])

    def test_flat_mode(self):
        recs = sd.build_records(self.work(), sd.Config(mode="flat"), sd.Report())
        self.assertEqual([len(r["messages"]) for r in recs], [2, 2, 2, 2])

    def test_render_formats(self):
        rec = sd.build_records(self.work(2), sd.Config(mode="chapter", system="s"), sd.Report())[1]
        m = sd.render(rec, sd.Config(fmt="messages"))
        self.assertEqual(m["messages"][0]["role"], "system")
        sg = sd.render(rec, sd.Config(fmt="sharegpt", meta=False))
        self.assertEqual([c["from"] for c in sg["conversations"]], ["system", "human", "gpt", "human", "gpt"])
        self.assertNotIn("meta", sg)
        pc = sd.render(rec, sd.Config(fmt="prompt-completion"))
        self.assertEqual(pc["prompt"][-1]["role"], "user")
        self.assertEqual(pc["completion"][0]["role"], "assistant")

    def test_split_by_work(self):
        ws = [sd.Work(f"w{i}", "z", []) for i in range(10)]
        train, val = sd.split_works(ws, 0.2, 1, sd.Report())
        self.assertEqual((len(train), len(val)), (8, 2))
        rep = sd.Report()
        train, val = sd.split_works(ws[:1], 0.2, 1, rep)
        self.assertEqual(val, [])
        self.assertTrue(rep.warnings)


class DropParsing(unittest.TestCase):
    def test_variants(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "minha obra (1).zip"
            f.write_bytes(b"x")
            cases = [
                str(f),
                f"'{f}' ",
                f'"{f}"',
                str(f).replace(" ", "\\ ").replace("(", "\\(").replace(")", "\\)") + " ",
                "file://" + str(f).replace(" ", "%20"),
            ]
            for raw in cases:
                self.assertEqual(sd.parse_dropped_paths(raw), [f], raw)
            g = Path(t) / "b.zip"
            g.write_bytes(b"x")
            self.assertEqual(sd.parse_dropped_paths(f"'{f}' '{g}'"), [f, g])


class EndToEnd(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            files = {}
            for w in ("a", "b", "c"):
                for i in (1, 2):
                    files[f"{w}/{i:02d}_prompt.txt"] = f"pedido {w}{i}"
                    files[f"{w}/{i:02d}_output.txt"] = f"capítulo {w}{i} " * 20
            z = make_zip(tmp, files, "fics.zip")
            out = tmp / "saida"
            rc = sd.main([str(z), "-y", "-o", str(out), "--val", "0.34", "-s", "Você é um autor."])
            self.assertEqual(rc, 0)
            train = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            val = [json.loads(l) for l in (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual((len(train), len(val)), (2, 1))
            self.assertEqual(train[0]["messages"][0]["content"], "Você é um autor.")
            self.assertEqual(len(train[0]["messages"]), 5)
            self.assertTrue((out / "dataset_info.json").exists())
            # sem sobrescrever pastas existentes quando -o não é dado
            sd.main([str(z), "-y"])
            sd.main([str(z), "-y"])
            self.assertTrue((tmp / "fics_dataset").is_dir())
            self.assertTrue((tmp / "fics_dataset_2").is_dir())

    def test_bad_combo_and_dry_run(self):
        with tempfile.TemporaryDirectory() as t:
            z = make_zip(Path(t), {"1_prompt.txt": "p", "1_output.txt": "o"})
            self.assertEqual(sd.main([str(z), "-y", "-f", "prompt-completion"]), 2)
            self.assertEqual(sd.main([str(z), "-y", "--dry-run"]), 0)
            self.assertFalse((Path(t) / "obra_dataset").exists())


if __name__ == "__main__":
    unittest.main()
