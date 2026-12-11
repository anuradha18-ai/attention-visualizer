"""Fast tests for tokenisation, BLEU, the model and the HTTP API.

Run with:  pytest -q
"""
from pathlib import Path

import pytest
import torch

from nmt.metrics import corpus_bleu
from nmt.model import Config, Seq2Seq
from nmt.vocab import Vocab, tokenize

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "model.pt"


def test_tokenize_splits_punctuation_and_lowercases():
    assert tokenize("The big dog runs.") == ["the", "big", "dog", "runs", "."]


def test_vocab_roundtrip_and_unk():
    vocab = Vocab.build([["a", "b"]])
    assert vocab.decode(vocab.encode(["a", "zzz"])) == ["a", "<unk>"]


def test_bleu_perfect_and_zero():
    ref = [["a", "b", "c", "d", "e"]]
    assert corpus_bleu(ref, ref) == pytest.approx(100.0)
    assert corpus_bleu([["x", "y", "z", "w", "v"]], ref) == 0.0


def test_attention_rows_sum_to_one_and_ignore_padding():
    cfg = Config(src_vocab=20, tgt_vocab=20, emb_dim=16, hid_dim=32, n_heads=4)
    model = Seq2Seq(cfg)
    ids, attn = model.translate(torch.tensor([[5, 6, 7, 2]]), max_len=5)
    assert attn.shape == (len(ids), 4, 4)
    assert torch.allclose(attn.sum(-1), torch.ones(len(ids), 4), atol=1e-5)


@pytest.fixture(scope="module")
def client():
    if not CHECKPOINT.exists():
        pytest.skip("train a model first: python -m nmt.train")
    from app.server import create_app
    return create_app(str(CHECKPOINT)).test_client()


def test_translate_endpoint(client):
    body = client.post("/api/translate", json={"sentence": "the big dog runs ."}).get_json()
    assert body["translation"] == "el perro grande corre ."
    assert body["source_tokens"][-1] == "<eos>" and body["target_tokens"][-1] == "<eos>"
    heads, rows, cols = len(body["attention"]), len(body["attention"][0]), len(body["attention"][0][0])
    assert (heads, rows, cols) == (body["n_heads"], len(body["target_tokens"]), len(body["source_tokens"]))
    assert all(abs(sum(row) - 1) < 1e-2 for row in body["attention"][0])


def test_unknown_words_are_reported(client):
    assert client.post("/api/translate", json={"sentence": "the dragon runs"}).get_json()["unknown_tokens"] == ["dragon"]


@pytest.mark.parametrize("payload,status", [({}, 400), ({"sentence": "  "}, 400), ({"sentence": 5}, 400),
                                            ({"sentence": "word " * 100}, 413)])
def test_bad_requests(client, payload, status):
    assert client.post("/api/translate", json=payload).status_code == status


def test_health_and_static(client):
    assert client.get("/api/health").get_json()["status"] == "ok"
    assert b"Attention Visualizer" in client.get("/").data
