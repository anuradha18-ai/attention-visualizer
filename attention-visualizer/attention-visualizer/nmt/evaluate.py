"""Score a checkpoint on the held-out test split and store the metrics in it.

    python -m nmt.evaluate --checkpoint checkpoints/model.pt
"""
import argparse

import torch

from .data import load_corpus, split_corpus
from .train import evaluate_bleu
from .translator import Translator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/model.pt")
    p.add_argument("--corpus", default="data/corpus.tsv")
    p.add_argument("--seed", type=int, default=0, help="must match the seed used for training")
    p.add_argument("--limit", type=int, default=1000)
    args = p.parse_args()

    translator = Translator(args.checkpoint)
    train, val, test = split_corpus(load_corpus(args.corpus), seed=args.seed)
    bleu, exact = evaluate_bleu(translator.model, translator.batcher, test, limit=args.limit)
    print(f"test BLEU {bleu:.2f} | exact match {exact:.1%} ({min(args.limit, len(test))} sentences)")

    ckpt = torch.load(args.checkpoint, weights_only=True)
    ckpt["metrics"] = {**ckpt.get("metrics", {}), "test_bleu": round(bleu, 2),
                       "test_exact_match": round(exact, 4), "train_pairs": len(train)}
    torch.save(ckpt, args.checkpoint)


if __name__ == "__main__":
    main()
