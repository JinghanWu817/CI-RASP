"""Full-size CPU replay of a synthetic 32k calibration. No models or lab inputs."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from ci_rasp.formats import FORMATS
from ci_rasp.rq3.prompts import canonical
from rq3 import controller, engine, models, workflow


def _prompt(r):
    return [r["s"], r["t"], r["seed"] % 13]


def test_replay_retokenizes_trees_and_priors(monkeypatch):
    from rq3 import recheck
    from rq3.tests.test_tokens import FakeTokenizer, _row

    tokenizers = {}
    for key in models.CHECKPOINTS:
        tok = FakeTokenizer(gemma=key.startswith("gemma"))
        tok.get_chat_template = lambda k=key: k
        tokenizers[key] = tok
    monkeypatch.setattr(workflow, "local_tokenizer", tokenizers.__getitem__)
    meta = dict(
        models={k: {"path": k} for k in tokenizers},
        templates={k: engine.sha(k) for k in tokenizers},
    )
    rows = {}
    for name, setting in models.SETTINGS.items():
        rows[name] = [_row(setting=name, fmt="N")]
        if "prior" in setting.external_views():
            rows[name].append(
                dict(setting=name, panel="ncbi", view="prior", fmt="prior", src="n_Ab", dst="n_A")
            )
        for row in rows[name]:
            msg, _ = models.messages(row)
            ids = tokenizers[setting.key].apply_chat_template(
                msg, tokenize=True, add_generation_prompt=True, **setting.template
            )
            row.update(L=len(ids), ids_sha256=engine.sha(ids))
    recheck._check_tokens(meta, rows)
    rows["granite8-off"][-1]["dst"] = "n_B"
    with pytest.raises(ValueError):
        recheck._check_tokens(meta, rows)


def _rows(setting):
    for panel, blocks in [("natural", 10), ("paired", 5), ("ncbi", 4)]:
        variants = setting.external_views() if panel == "ncbi" else ("base",)
        for block in range(blocks):
            for variant in variants:
                for q in range(4):
                    for fmt in ("prior",) if variant == "prior" else FORMATS:
                        row = dict(
                            split="calibration",
                            setting=setting.name,
                            block=f"{panel}-{block}",
                            panel=panel,
                            kind=panel,
                            variant=variant,
                            query=str(q),
                            s=8,
                            t=q + 1,
                            answer="Yes" if q % 2 else "No",
                            fmt=fmt,
                            shape=f"shape-{block}",
                        )
                        if panel == "ncbi":
                            row.update(view=variant, parent_taxid=100 + block)
                        row["id"], row["seed"] = workflow.identity(row, setting.name)
                        ids = _prompt(row)
                        yield dict(row, L=len(ids), ids_sha256=engine.sha(ids))


class _Pipe:
    """Let the production parser and journal generate every signed receipt."""

    stop_ids = {0}
    generate_seconds = 0.123
    session = "synthetic"
    peak_gb = 1.0
    pieces = ("", "Yes", "x", "</think>", models.G_START, models.G_END)
    cuts = {
        ("gemma26-on", "paired", "base", "JF"),
        ("granite8-on", "natural", "base", "A"),
        ("granite8-on", "ncbi", "anonymous", "A"),
        ("granite8-on", "ncbi", "scientific", "N"),
    }

    def __init__(self):
        self.tokenizer = SimpleNamespace(decode=self.decode)

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)

    def _reply(self, r):
        name = r["setting"]
        case = name, r["panel"], r["variant"], r["fmt"]
        first = r["block"].endswith("-0") and r["query"] == "0"
        finish, ids = "stop", [1, 0]
        if first and case in self.cuts:
            finish, ids = "length", [2] * models.OUTPUT_CAP
            if name == "gemma26-on":
                ids[0] = 4
        elif first and name == "granite8-off" and r["fmt"] == "prior":
            ids = [3, 1, 0]
        elif models.SETTINGS[name].on:
            ids = ([4, 2, 5] if name == "gemma26-on" else [2, 3]) + ids
        return SimpleNamespace(
            prompt_token_ids=_prompt(r),
            outputs=[SimpleNamespace(finish_reason=finish, token_ids=ids)],
        )

    def __call__(self, rows):
        return [self._reply(r) for r in rows]


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    path = tmp_path_factory.mktemp("full-calibration")
    meta = dict(ncbi_trees=100, sizes={})
    requests, expected = [], {}
    for index, (name, s) in enumerate(models.SETTINGS.items()):
        rows = list(_rows(s))
        np.random.default_rng([models.SEED, 301, 1, index]).shuffle(rows)
        requests.extend(rows)
        filename = f"calibration-{name}.jsonl"
        workflow.write_rows(path / filename, rows)
        meta["sizes"][filename] = dict(n=len(rows), max_length=3)
        files = []
        for i, part in enumerate(engine.distribute(rows, s.shards)):
            shard = path / f"calibration-all-{name}-32768-{i}.jsonl"
            engine.execute(part, shard, _Pipe(), width=16 if s.tp == 1 else 8)
            files.append(shard)
        expected[name] = controller.technical(engine.collect(rows, files))
    workflow.validate_matrix(requests, True, meta["ncbi_trees"])
    assert len(requests) == 6592 and len(list(path.glob("calibration-all-*.jsonl"))) == 26
    return path, meta, expected


def _replay(path, meta, monkeypatch):
    from rq3 import recheck

    # This fixture has integer mock prompts. The real engine already checked their hashes.
    monkeypatch.setattr(recheck, "_check_tokens", lambda meta, rows_by_name: None)
    return recheck.replay(path, meta)


def test_full_replay_keeps_every_receipt_and_metric(calibration, monkeypatch):
    path, meta, expected = calibration
    before = workflow.sealed(path, [f.name for f in path.iterdir()], "synthetic")
    old, new, exceptions = _replay(path, meta, monkeypatch)
    assert set(old) == set(new) == set(models.CHECKPOINTS)
    assert exceptions == {"granite8-off": 1}
    assert [k for k in old if old[k]["decision"] != "PASS"] == ["granite8"]
    assert all(v["decision"] == "PASS" for v in new.values())
    for name, metrics in expected.items():
        key = models.SETTINGS[name].key
        assert old[key]["rounds"]["32768"][name] == metrics
        assert new[key]["rounds"]["32768"][name] == metrics
    assert expected["granite8-off"]["prior"]["parse_rate"] == 15 / 16
    assert expected["granite8-off"]["tree"]["n"] == 864
    assert sum(m["truncated_open"] for m in expected.values()) == 4
    assert before == workflow.sealed(path, [f.name for f in path.iterdir()], "synthetic")


@pytest.mark.parametrize(
    "defect",
    [
        "swap_shards",
        "shadow_panel",
        "wrong_cost",
        "skip_attempt",
        "bool_attempt",
        "reordered",
        "missing",
    ],
)
def test_full_replay_rejects_misbound_receipts(calibration, tmp_path, monkeypatch, defect):
    path, meta, _ = calibration
    folder = tmp_path / "corrupt-copy"
    shutil.copytree(path, folder)
    a, b = sorted(folder.glob("calibration-all-gemma26-off-*.jsonl"))
    if defect == "swap_shards":
        left, right = a.read_bytes(), b.read_bytes()
        a.write_bytes(right)
        b.write_bytes(left)
    else:
        lines = a.read_text().splitlines()
        row = json.loads(lines[0])
        del row["sha256"]
        if defect == "shadow_panel":
            row["result"]["panel"] = "ncbi"
        if defect == "wrong_cost":
            row["result"]["U"] += 1
        if defect == "skip_attempt":
            row["attempt"] = 2
        if defect == "bool_attempt":
            row["attempt"] = True
        lines[0] = canonical(dict(row, sha256=engine.sha(row)))
        if defect == "reordered":
            lines.reverse()
        if defect == "missing":
            lines.pop()
        a.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        _replay(folder, meta, monkeypatch)
