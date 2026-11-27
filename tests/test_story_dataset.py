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
