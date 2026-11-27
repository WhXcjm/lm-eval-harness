import hashlib
import json
from runpy import run_path

import pytest

from scripts import dopd_eval


def test_legacy_and_canonical_fixed_sample_use_the_same_scoring():
    legacy = run_path(str(dopd_eval.REPO_ROOT / "scripts" / "dopd50_eval.py"))
    rows, manifest = dopd_eval.read_sample(dopd_eval.DEFAULT_SAMPLE, None)
    assert len(rows) == 200
    assert [row["doc_id"] for row in rows] == manifest["doc_ids"]
    assert legacy["read_sample"](dopd_eval.DEFAULT_SAMPLE, 2)[0] == rows[:2]
    assert legacy["score_response"].__defaults__ == dopd_eval.score_response.__defaults__


def test_full_loader_accepts_more_than_fixed_sample_and_rejects_changed_source(tmp_path, monkeypatch):
    source = tmp_path / "test.jsonl"
    data = "".join(
        json.dumps({"question": f"Question {i}", "answer": f"solution\n#### {i}"}) + "\n"
        for i in range(201)
    ).encode("utf-8")
    source.write_bytes(data)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "source_size": 201,
    }), encoding="utf-8")
    monkeypatch.setattr(dopd_eval, "MANIFEST", manifest)

    rows, _ = dopd_eval.read_full_test(source, 201)
    assert rows[-1] == {"doc_id": 200, "question": "Question 200", "gold": "200"}
    with pytest.raises(ValueError, match="--limit"):
        dopd_eval.read_full_test(source, 202)
    source.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        dopd_eval.read_full_test(source, None)


def test_scoring_budgets_slice_before_scoring():
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "".join(chr(token) for token in ids)

    class Scorer:
        def score(self, text, gold, target):
            return {"correct": text.endswith(gold)}

    ids = [ord(char) for char in "123"]
    scores = dopd_eval.score_response(Tokenizer(), Scorer(), "2", [], ids, first_eos_at=2, budgets=(1, 2, 4))
    assert [score["text"] for score in scores.values()] == ["1", "12", "12"]
    assert [score["normal_end"] for score in scores.values()] == [False, False, True]
    assert [score["correct"] for score in scores.values()] == [False, True, True]
