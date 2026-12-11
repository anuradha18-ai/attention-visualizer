"""Bidirectional-GRU encoder + GRU decoder with multi-head attention.

Attention follows the Luong "input feeding" recipe, generalised to several heads:
at every step the decoder GRU output is the query, the encoder states are keys
and values, and ``n_heads`` independent scaled dot-product attentions are
computed in parallel (``torch.nn.MultiheadAttention``).  Per-head weights are
returned so they can be visualised.
"""
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
from torch import nn


@dataclass
class Config:
    src_vocab: int
    tgt_vocab: int
    emb_dim: int = 128
    hid_dim: int = 256
    n_heads: int = 4
    dropout: float = 0.2
    pad_idx: int = 0
    sos_idx: int = 1
    eos_idx: int = 2

    def to_dict(self):
        return asdict(self)


class Encoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embedding = nn.Embedding(cfg.src_vocab, cfg.emb_dim, padding_idx=cfg.pad_idx)
        self.rnn = nn.GRU(cfg.emb_dim, cfg.hid_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * cfg.hid_dim, cfg.hid_dim)
        self.out_proj = nn.Linear(2 * cfg.hid_dim, cfg.hid_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, src: torch.Tensor, lengths: torch.Tensor):
        emb = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        memory = self.out_proj(out)                                  # (B, S, H)
        h0 = torch.tanh(self.bridge(torch.cat([h[0], h[1]], dim=-1)))  # (B, H)
        return memory, h0


class Decoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embedding = nn.Embedding(cfg.tgt_vocab, cfg.emb_dim, padding_idx=cfg.pad_idx)
        self.cell = nn.GRUCell(cfg.emb_dim + cfg.hid_dim, cfg.hid_dim)
        self.attention = nn.MultiheadAttention(cfg.hid_dim, cfg.n_heads, batch_first=True)
        self.combine = nn.Linear(2 * cfg.hid_dim, cfg.hid_dim)
        self.out = nn.Linear(cfg.hid_dim, cfg.tgt_vocab)
        self.dropout = nn.Dropout(cfg.dropout)

    def step(self, token, hidden, prev_ctx, memory, pad_mask):
        """One decoding step. Returns logits, new hidden, context, per-head attention."""
        emb = self.dropout(self.embedding(token))
        hidden = self.cell(torch.cat([emb, prev_ctx], dim=-1), hidden)
        ctx, weights = self.attention(
            hidden.unsqueeze(1), memory, memory,
            key_padding_mask=pad_mask, average_attn_weights=False)    # weights: (B, heads, 1, S)
        ctx = ctx.squeeze(1)
        attn_hidden = torch.tanh(self.combine(torch.cat([hidden, ctx], dim=-1)))
        logits = self.out(self.dropout(attn_hidden))
        return logits, hidden, attn_hidden, weights.squeeze(2)


class Seq2Seq(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder, self.decoder = Encoder(cfg), Decoder(cfg)

    def forward(self, src, lengths, tgt):
        """Teacher-forced pass. ``tgt`` starts with <sos>; returns logits for tgt[:, 1:]."""
        memory, hidden = self.encoder(src, lengths)
        pad_mask = src.eq(self.cfg.pad_idx)
        ctx = torch.zeros_like(hidden)
        logits = []
        for t in range(tgt.size(1) - 1):
            step_logits, hidden, ctx, _ = self.decoder.step(tgt[:, t], hidden, ctx, memory, pad_mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def translate(self, src: torch.Tensor, max_len: int = 40) -> Tuple[torch.Tensor, torch.Tensor]:
        """Greedy decoding for a single source sentence of shape (1, S).

        Returns token ids (T,) and attention of shape (T, heads, S).
        """
        self.eval()
        lengths = torch.tensor([src.size(1)])
        memory, hidden = self.encoder(src, lengths)
        pad_mask = src.eq(self.cfg.pad_idx)
        ctx = torch.zeros_like(hidden)
        token = torch.tensor([self.cfg.sos_idx])
        ids, attn = [], []
        for _ in range(max_len):
            logits, hidden, ctx, weights = self.decoder.step(token, hidden, ctx, memory, pad_mask)
            token = logits.argmax(-1)
            ids.append(token.item())
            attn.append(weights[0])
            if token.item() == self.cfg.eos_idx:
                break
        return torch.tensor(ids), torch.stack(attn)
