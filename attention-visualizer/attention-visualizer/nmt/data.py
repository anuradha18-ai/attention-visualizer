"""Corpus loading, splitting and batching."""
import random
from pathlib import Path
from typing import List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence

from .vocab import Vocab, tokenize

Pair = Tuple[List[str], List[str]]


def load_corpus(path: str | Path) -> List[Pair]:
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            src, tgt = line.rstrip("\n").split("\t")
            pairs.append((tokenize(src), tokenize(tgt)))
    return pairs


def split_corpus(pairs: List[Pair], val: int = 1000, test: int = 1000, seed: int = 0):
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    return pairs[val + test:], pairs[:val], pairs[val:val + test]


class Batcher:
    """Turns tokenised pairs into padded index tensors (batch-first)."""

    def __init__(self, src_vocab: Vocab, tgt_vocab: Vocab):
        self.src_vocab, self.tgt_vocab = src_vocab, tgt_vocab

    def _tensor(self, tokens, vocab: Vocab, sos: bool) -> torch.Tensor:
        ids = ([vocab.sos] if sos else []) + vocab.encode(tokens) + [vocab.eos]
        return torch.tensor(ids, dtype=torch.long)

    def encode_source(self, tokens: List[str]) -> torch.Tensor:
        return self._tensor(tokens, self.src_vocab, sos=False)

    def batches(self, pairs: List[Pair], batch_size: int, shuffle: bool):
        order = list(range(len(pairs)))
        if shuffle:
            random.shuffle(order)
        for i in range(0, len(order), batch_size):
            chunk = [pairs[j] for j in order[i:i + batch_size]]
            src = [self.encode_source(s) for s, _ in chunk]
            tgt = [self._tensor(t, self.tgt_vocab, sos=True) for _, t in chunk]
            yield (pad_sequence(src, batch_first=True, padding_value=self.src_vocab.pad),
                   torch.tensor([len(s) for s in src]),
                   pad_sequence(tgt, batch_first=True, padding_value=self.tgt_vocab.pad))
