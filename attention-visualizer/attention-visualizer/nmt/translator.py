"""Inference wrapper: load a checkpoint and translate with attention."""
from pathlib import Path
from typing import Dict, List

import torch

from .data import Batcher
from .model import Config, Seq2Seq
from .vocab import Vocab, tokenize


class Translator:
    def __init__(self, checkpoint: str | Path):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.src_vocab, self.tgt_vocab = Vocab(ckpt["src_itos"]), Vocab(ckpt["tgt_itos"])
        self.cfg = Config(**ckpt["config"])
        self.model = Seq2Seq(self.cfg)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.batcher = Batcher(self.src_vocab, self.tgt_vocab)
        self.metrics: Dict[str, float] = ckpt.get("metrics", {})

    def translate_tokens(self, tokens: List[str], max_len: int = 40):
        src = self.batcher.encode_source(tokens).unsqueeze(0)
        ids, attn = self.model.translate(src, max_len=max_len)
        return self.tgt_vocab.decode(ids.tolist()), attn          # attn: (T, heads, S)

    def translate(self, sentence: str, max_len: int = 40) -> Dict:
        """Translate and return everything the visualiser needs."""
        tokens = tokenize(sentence)
        out_tokens, attn = self.translate_tokens(tokens, max_len)
        unknown = [t for t in tokens if t not in self.src_vocab.stoi]
        return {
            "source_tokens": tokens + ["<eos>"],
            "target_tokens": out_tokens,
            "translation": " ".join(t for t in out_tokens if t != "<eos>"),
            "n_heads": attn.size(1),
            "attention": attn.permute(1, 0, 2).round(decimals=4).tolist(),   # (heads, T, S)
            "unknown_tokens": unknown,
        }
