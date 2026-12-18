"""Small synthetic fixtures. Never contact a service or open any study bank."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ci_rasp.policy import ROOT
from ci_rasp.rq3 import cli
from ci_rasp.rq3.client import collect, read_receipts, receipt
from ci_rasp.rq3.metrics import summarize
from ci_rasp.rq3.prompts import check_items, read_items, tree_items, write_items
from ci_rasp.rq3.public import hibench, branching, schema, dag_xml
from ci_rasp.storage import read

PROMPT = read(ROOT / "configs" / "rq3_prompt.json")
SETTING = dict(
    model="x",
    mode="off",
    revision="fixture",
    tokenizer_revision="fixture",
    template_verified=True,
    template_sha256="a" * 64,
    max_tokens=4096,
    temperature=0,
)


def fixture():
    v = SimpleNamespace(
        levels=(1, 2, 3, 2, 3),
        names=("v00", "v01", "v02", "v03", "v04"),
        y=(1, 1, 0, 0),
        s=(2,) * 4,
        t=(0, 1, 3, 4),
    )
    return list(tree_items([v], PROMPT))


def raw(text):
    return dict(
        model="x",
        choices=[
            dict(message=dict(content=text, reasoning_content="secret"), finish_reason="stop")
        ],
        usage=dict(
            prompt_tokens=11,
            completion_tokens=4,
            completion_tokens_details=dict(reasoning_tokens=2),
        ),
    )


class RQ3Tests(unittest.TestCase):
    def test_gate(self):
        parser = argparse.ArgumentParser()
        cli.register(parser.add_subparsers())
        args = parser.parse_args("rq3 prepare --approval fake --bank fake --output fake".split())
        with (
            patch.object(cli, "require_approval", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            args.func(args)

    def test_question_isolation(self):
        rows = fixture()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({r["metadata"]["kb"] for r in rows}), 8)
        with self.assertRaises(ValueError):
            check_items(rows[:-1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            write_items(path, rows, 7)
            self.assertEqual({r["id"] for r in rows}, {r["id"] for r in read_items(path)})
            with self.assertRaises(FileExistsError):
                write_items(path, rows, 7)
        rows[0]["answer"] = "No"
        with self.assertRaises(ValueError):
            check_items(rows)

    def test_paired(self):
        def v(names, y):
            return SimpleNamespace(
                levels=(1, 2, 3, 2, 3),
                names=names,
                y=y,
                s=(2, 4, 2),
                t=(1, 1, 3) if y[0] else (3, 3, 1),
                group="g",
            )

        views = [
            v(("v00", "v01", "v02", "v03", "v04"), (1, 0, 0)),
            v(("v00", "v03", "v02", "v01", "v04"), (0, 1, 1)),
        ]
        rows = list(tree_items(views, PROMPT, True))
        check_items(rows)
        self.assertEqual([r["answer"] for r in rows[:4]], ["Yes", "No", "No", "No"])
        self.assertEqual(rows[0]["metadata"]["src"], rows[3]["metadata"]["src"])

    def test_parsing(self):
        for text, expected in [
            (" Yes\n", "Yes"),
            ("Yes. No", None),
            ("yes", None),
            ("[2,1]", [1, 2]),
            ("[1,1]", None),
        ]:
            result = receipt(raw(text), SETTING)
            self.assertEqual(result["parsed"], expected)
            self.assertNotIn("secret", repr(result))
        r = raw("Yes")
        r["choices"][0]["finish_reason"] = "length"
        del r["usage"]["completion_tokens_details"]
        self.assertIsNone(receipt(r, SETTING)["thinking"])
        self.assertIsNone(receipt(r, SETTING)["parsed"])

    def test_local_resume_and_scoring(self):
        items = fixture()
        seen = []

        def fake(row, setting, port):
            seen.append(row["id"])
            if len(seen) == 2:
                raise TimeoutError()
            return raw(row["answer"])

        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "fixture.db"
            with self.assertRaises(RuntimeError):
                collect(items, SETTING, db, 8000, 1, fake)
            with self.assertRaises(ValueError):
                read_receipts(db, items)
            self.assertEqual(collect(items, SETTING, db, 8000, 1, fake)["already_cached"], 1)
            self.assertEqual(collect(items, SETTING, db, 8000, 1, fake)["already_cached"], 32)
            self.assertEqual(len(seen), 33)
            with self.assertRaises(ValueError):
                collect(items, dict(SETTING, mode="on"), db, 8000, 1, fake)
            meta, responses = read_receipts(db, items)
            self.assertEqual(meta["attempts"], 33)
            result = summarize(items, responses, draws=10)["tree"]
            self.assertEqual(result["summary"]["N"]["all_correct"], 1)
            self.assertEqual(result["A_to_H"]["total_token_ratio"], 1)
            self.assertEqual(result["summary"]["A"]["total_tokens"], 15)
            self.assertEqual(result["comparisons"]["thinking"]["common"]["ties"], 20)
            self.assertEqual(result["comparisons"]["J"]["common"]["pairs"], 20)

    def test_xml_sources(self):
        with self.assertRaises(ValueError):
            dag_xml([("a", "b"), ("b", "a")], "H")
        body, tree = dag_xml([("a", "b"), ("a", "c")], "H")
        self.assertIn("a -> c", body)
        self.assertEqual(tree, {("a", "b")})
        causal = "A causes B. B causes C. D causes B. D causes E."
        rows = list(
            branching(
                [
                    "Final graph dict: "
                    + repr({causal + " Does A cause C?": "Yes", causal + " Does A cause E?": "No"})
                ]
            )
        )
        check_items(rows)
        self.assertEqual(len(rows), 12)
        data = 'id,subTypeOf\na,p\nb,q\np,"u,x"\nq,"v,x"\nu,r\nv,r\nx,r\nr,\n'
        rows = list(schema(data, 3))
        self.assertEqual(len(rows), 16)
        check_items(rows)
        self.assertTrue(any(r["metadata"]["needs_reference"] for r in rows))

    def test_hibench(self):
        row = dict(
            edge_presentation="0 -> 1",
            hierarchy_presentation="   0\n    |-- 1",
            all_ancestor_Q="Ancestors of node 1?",
            all_ancestor_A="[0]",
        )
        rows = list(hibench([row], "fixture"))
        check_items(rows)
        self.assertEqual(rows[0]["answer"], [0])
        with self.assertRaises(ValueError):
            list(hibench([dict(row, all_ancestor_A="[1]")], "wrong"))
