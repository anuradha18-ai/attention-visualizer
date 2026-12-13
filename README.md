[README.md](https://github.com/user-attachments/files/36272869/README.md)
# Attention Visualizer for Machine Translation

An interactive tool that shows **where a neural machine-translation model looks** while it
writes each output word. It contains:

1. **A seq2seq model** (PyTorch): bidirectional-GRU encoder → GRU decoder with
   **4-head attention** (Luong-style input feeding), English → Spanish.
2. **A training pipeline** on a **30,000-pair parallel corpus** (28k train / 1k val / 1k test), with BLEU evaluation.
3. **A Flask JSON API** that returns the translation plus the full per-head attention tensor.
4. **A web UI** (vanilla JS, no build step): attention heatmap, alignment-lines view, head selector,
   head-comparison thumbnails, hover inspection, unknown-word warnings, dark mode.

```
attention-visualizer/
├── data/make_corpus.py     # grammar-based EN→ES corpus generator  (+ corpus.tsv, 30k pairs)
├── nmt/
│   ├── vocab.py            # tokenizer + Vocab
│   ├── data.py             # corpus loading, split, padded batching
│   ├── model.py            # Encoder, Decoder (multi-head attention), Seq2Seq
│   ├── train.py            # training loop (Adam + OneCycle, grad clipping, best-val checkpoint)
│   ├── evaluate.py         # BLEU / exact match on the held-out test split
│   ├── translator.py       # inference wrapper used by the API
│   └── metrics.py          # dependency-free corpus BLEU
├── app/
│   ├── server.py           # Flask API + static hosting
│   └── static/             # index.html, style.css, app.js
├── checkpoints/model.pt    # trained model (7 MB) – the app works out of the box
├── tests/test_api.py       # pytest suite (model, BLEU, API, validation)
├── Dockerfile, render.yaml, Procfile   # deployment
└── docs/training_log.txt
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements-dev.txt
python -m app.server                                    # → http://localhost:8000
pytest -q                                               # 11 tests
```

## Re-train (optional, ~3 min per epoch on one CPU core)

```bash
python data/make_corpus.py --n 30000                    # regenerate corpus (deterministic seed)
python -m nmt.train --epochs 3 --batch-size 128 --lr 3e-3
python -m nmt.evaluate
```

To use a **real corpus** (e.g. Tatoeba from manythings.org/anki) put tab-separated
`source<TAB>target` lines in `data/corpus.tsv` and re-run `nmt.train`; the UI, API and model need no changes
(you may want a larger `--hid-dim` and more epochs for natural text, and the UI's example chips in `app/server.py`).

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/translate` | body `{"sentence": "the big dog runs ."}` |
| GET  | `/api/health` | status + test metrics |
| GET  | `/api/examples` | example inputs |
| GET  | `/api/vocab` | words known to the model |

```jsonc
// POST /api/translate response
{
  "source_tokens": ["the","big","dog","runs",".","<eos>"],
  "target_tokens": ["el","perro","grande","corre",".","<eos>"],
  "translation":   "el perro grande corre .",
  "n_heads": 4,
  "attention": [ /* [head][target_token][source_token], each row sums to 1 */ ],
  "unknown_tokens": []
}
```
Errors: `400` for empty/non-string input, `413` for input over 200 characters / 30 tokens.

## Deploy to a public URL

The model is tiny (7 MB, CPU inference in milliseconds), so any free tier works. **I could not publish a
URL from the environment this project was built in, so you need to do one of these (≈5 minutes):**

* **Render** – push the folder to GitHub → *New → Blueprint* → select the repo (`render.yaml` is included).
* **Hugging Face Spaces** – create a *Docker* Space, upload the files, add `app_port: 7860` to the README front-matter
  and set the env var `PORT=7860`.
* **Railway / Fly.io / any VPS** – `docker build -t attn . && docker run -p 8000:8000 attn`, or use the `Procfile`.

## How to read the visualiser

* **Rows = Spanish tokens being generated; columns = English tokens.** A bright cell means the decoder
  relied on that English word while producing that Spanish word.
* Try `the big dog runs .` → the rows go *perro* ← **dog**, then *grande* ← **big**: the attention path jumps
  backwards in the source, i.e. the learned **adjective–noun reordering** (`el perro grande`).
* Try `she does not read the red book .` → "no" attends mostly to **not** (≈0.7) with some weight on the verb
  *read*, the verb *lee* is then aligned to **read**, and the pronoun *she* is essentially ignored by the average
  attention (Spanish drops it) – a nice example of a source word with no target counterpart.
* The head selector shows that heads specialise differently (some sharp/diagonal, some looking at the verb
  or the end-of-sentence token); *Average* gives the most readable overall alignment.
* The model has **one decoder layer**, so the only attention dimension to explore is the head.

## Honest notes / limitations

* **Corpus is synthetic.** The build environment had no access to public datasets, so the 30,000 pairs come
  from a rule-based generator (`data/make_corpus.py`) with agreement, reordering, negation and dropped pronouns.
  Because the grammar is small and regular, the model reaches ~100 % exact match on the held-out split – that number
  shows the pipeline works, **not** that this is a production-quality translator. Words and structures outside the
  grammar are not understood (the UI flags unknown words). Swap in a real corpus for general use.
* Attention weights are a useful *window* into the model, not a complete explanation of its decisions.
* Decoding is greedy (no beam search).
