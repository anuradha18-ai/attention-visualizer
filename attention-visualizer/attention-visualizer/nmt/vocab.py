"""Tokenisation and vocabulary handling."""
import re
from collections import Counter
from typing import Iterable, List

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Lower-case and split into word and punctuation tokens."""
    return _TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, itos: List[str]):
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}
        self.pad, self.sos, self.eos, self.unk = (self.stoi[t] for t in SPECIALS)

    @classmethod
    def build(cls, sentences: Iterable[List[str]], min_freq: int = 1) -> "Vocab":
        counts = Counter(tok for sent in sentences for tok in sent)
        words = sorted(w for w, c in counts.items() if c >= min_freq)
        return cls(SPECIALS + words)

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.stoi.get(tok, self.unk) for tok in tokens]

    def decode(self, ids: Iterable[int]) -> List[str]:
        return [self.itos[i] for i in ids]

    def __len__(self) -> int:
        return len(self.itos)
