"""Lightweight Flask API that serves the model and the static front-end.

Endpoints
    GET  /api/health      model status and held-out test metrics
    GET  /api/examples    example sentences that stay inside the training grammar
    GET  /api/vocab       known source-side words (unknown words become <unk>)
    POST /api/translate   {"sentence": "..."} -> translation + attention tensor
"""
import os
from pathlib import Path

import torch
from flask import Flask, jsonify, request

from nmt.translator import Translator
from nmt.vocab import SPECIALS, tokenize

ROOT = Path(__file__).resolve().parent.parent
MAX_CHARS, MAX_TOKENS = 200, 30

EXAMPLES = [
    "the big dog runs today .",
    "the small girls are happy .",
    "she does not read the red book .",
    "we buy the new houses every day .",
    "the old teacher opens the white door at school .",
    "they need the beautiful flowers now .",
    "the tall man is not good .",
    "i watch the black cars in the city .",
]


def create_app(checkpoint: str | None = None) -> Flask:
    torch.set_num_threads(1)
    app = Flask(__name__, static_folder="static", static_url_path="")
    translator = Translator(checkpoint or os.environ.get("MODEL_PATH", ROOT / "checkpoints" / "model.pt"))
    vocab_words = [w for w in translator.src_vocab.itos if w not in SPECIALS]

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", n_heads=translator.cfg.n_heads, metrics=translator.metrics,
                       src_vocab=len(translator.src_vocab), tgt_vocab=len(translator.tgt_vocab))

    @app.get("/api/examples")
    def examples():
        return jsonify(examples=EXAMPLES)

    @app.get("/api/vocab")
    def vocab():
        return jsonify(words=vocab_words)

    @app.post("/api/translate")
    def translate():
        payload = request.get_json(silent=True) or {}
        sentence = payload.get("sentence")
        if not isinstance(sentence, str) or not sentence.strip():
            return jsonify(error="Please provide a non-empty 'sentence' string."), 400
        if len(sentence) > MAX_CHARS or len(tokenize(sentence)) > MAX_TOKENS:
            return jsonify(error=f"Sentence too long (max {MAX_CHARS} characters / {MAX_TOKENS} tokens)."), 413
        return jsonify(translator.translate(sentence))

    return app


app = create_app() if os.environ.get("CREATE_APP_ON_IMPORT", "1") == "1" else None

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
