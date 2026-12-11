"""Train the attention NMT model.

    python -m nmt.train --corpus data/corpus.tsv --epochs 12
"""
import argparse
import time
from pathlib import Path

import torch
from torch import nn

from .data import Batcher, load_corpus, split_corpus
from .metrics import corpus_bleu
from .model import Config, Seq2Seq
from .vocab import Vocab


def evaluate_loss(model, batcher, pairs, criterion, batch_size=256):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for src, lengths, tgt in batcher.batches(pairs, batch_size, shuffle=False):
            logits = model(src, lengths, tgt)
            total += criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)).item()
            count += 1
    return total / count


def evaluate_bleu(model, batcher, pairs, limit=500):
    """Greedy-decode ``limit`` sentences; returns (BLEU, exact-match accuracy)."""
    hyps, refs, exact = [], [], 0
    tgt_vocab = batcher.tgt_vocab
    for src_tokens, ref in pairs[:limit]:
        src = batcher.encode_source(src_tokens).unsqueeze(0)
        ids, _ = model.translate(src)
        hyp = [t for t in tgt_vocab.decode(ids.tolist()) if t != "<eos>"]
        hyps.append(hyp)
        refs.append(ref)
        exact += hyp == ref
    return corpus_bleu(hyps, refs), exact / len(hyps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default="data/corpus.tsv")
    p.add_argument("--out", default="checkpoints/model.pt")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--hid-dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    pairs = load_corpus(args.corpus)
    train, val, test = split_corpus(pairs, seed=args.seed)
    print(f"corpus: {len(pairs):,} pairs  (train {len(train):,} / val {len(val):,} / test {len(test):,})")

    src_vocab = Vocab.build(s for s, _ in train)
    tgt_vocab = Vocab.build(t for _, t in train)
    cfg = Config(len(src_vocab), len(tgt_vocab), args.emb_dim, args.hid_dim, args.heads,
                 pad_idx=tgt_vocab.pad, sos_idx=tgt_vocab.sos, eos_idx=tgt_vocab.eos)
    model = Seq2Seq(cfg)
    print(f"vocab: src {len(src_vocab)}, tgt {len(tgt_vocab)}  |  "
          f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    batcher = Batcher(src_vocab, tgt_vocab)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running, n = time.time(), 0.0, 0
        for src, lengths, tgt in batcher.batches(train, args.batch_size, shuffle=True):
            logits = model(src, lengths, tgt)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running, n = running + loss.item(), n + 1
        val_loss = evaluate_loss(model, batcher, val, criterion)
        print(f"epoch {epoch:2d} | train {running / n:.4f} | val {val_loss:.4f} | {time.time() - start:.0f}s")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                        "src_itos": src_vocab.itos, "tgt_itos": tgt_vocab.itos}, args.out)

    # Reload the best checkpoint, score it on the held-out test set, and store the metrics.
    ckpt = torch.load(args.out, weights_only=True)
    model.load_state_dict(ckpt["model"])
    bleu, exact = evaluate_bleu(model, batcher, test)
    ckpt["metrics"] = {"test_bleu": round(bleu, 2), "test_exact_match": round(exact, 4),
                       "val_loss": round(best_val, 4), "train_pairs": len(train)}
    torch.save(ckpt, args.out)
    print(f"test BLEU {bleu:.2f} | exact match {exact:.1%} | saved {Path(args.out)}")


if __name__ == "__main__":
    main()
