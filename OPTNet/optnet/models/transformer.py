from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
from torch import Tensor, nn

from .position_encoding import PositionEmbeddingSine


class MultiScaleTransformerEncoder(nn.Module):
    def __init__(self, d_model: int, nheads: int, dim_feedforward: int, dropout: float, num_layers: int) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.position = PositionEmbeddingSine(d_model // 2)
        self.level_embed = nn.Parameter(torch.randn(4, d_model))

    def forward(self, feats: Sequence[Tensor]) -> Tuple[Tensor, Tensor, List[Tuple[int, int]]]:
        src_list = []
        pos_list = []
        shapes = []
        for lvl, feat in enumerate(feats):
            _, c, h, w = feat.shape
            shapes.append((h, w))
            pos = self.position(feat) + self.level_embed[lvl].view(1, c, 1, 1)
            src_list.append(feat.flatten(2).transpose(1, 2))
            pos_list.append(pos.flatten(2).transpose(1, 2))
        src = torch.cat(src_list, dim=1)
        pos = torch.cat(pos_list, dim=1)
        return self.encoder(src + pos), pos, shapes


class OCCADecoderLayer(nn.Module):
    """Orientation-Consistent Cross-Attention decoder layer."""

    def __init__(self, d_model: int, nheads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        if d_model % nheads != 0:
            raise ValueError("d_model must be divisible by nheads.")
        self.d_model = d_model
        self.nheads = nheads
        self.head_dim = d_model // nheads
        self.self_attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.orientation_gate = nn.Sequential(
            nn.Linear(2, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt: Tensor, memory: Tensor, memory_pos: Tensor, orientation_state: Tensor) -> Tensor:
        self_out, _ = self.self_attn(tgt, tgt, tgt, need_weights=False)
        tgt = self.norm1(tgt + self.dropout(self_out))
        cross = self.occa_cross_attention(tgt, memory, memory_pos, orientation_state)
        tgt = self.norm2(tgt + self.dropout(cross))
        return self.norm3(tgt + self.dropout(self.ffn(tgt)))

    def occa_cross_attention(self, tgt: Tensor, memory: Tensor, memory_pos: Tensor, orientation_state: Tensor) -> Tensor:
        b, q_len, _ = tgt.shape
        n_len = memory.shape[1]
        q = self.q_proj(tgt).view(b, q_len, self.nheads, self.head_dim).transpose(1, 2)
        k = self.k_proj(memory + memory_pos).view(b, n_len, self.nheads, self.head_dim).transpose(1, 2)
        v = self.v_proj(memory).view(b, n_len, self.nheads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        value_response = attn @ v

        gate = self.orientation_gate(orientation_state)
        gate = gate.view(b, q_len, self.nheads, self.head_dim).transpose(1, 2)
        value_response = value_response * gate
        value_response = value_response.transpose(1, 2).reshape(b, q_len, self.d_model)
        return self.out_proj(value_response)
