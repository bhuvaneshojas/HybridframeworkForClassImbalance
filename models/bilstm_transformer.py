"""Phase 3 — BiLSTM-Transformer dual encoder with cross-attention.

    tokens  T = Tokenize(x)                      (B, K, d)
    H       = Proj(BiLSTM(T))                    (B, K, d)   local / sequential view
    Z       = TransformerEncoder(T)              (B, K, d)   global / pairwise view
    C, A    = CrossAttention(Q=Z, K=H, V=H)      Z queries H
    F       = LayerNorm(Z + Dropout(C))
    z_final = MeanPool(F)                        (B, d)
"""

import torch
import torch.nn as nn


class FeatureTokenizer(nn.Module):
    """Per-feature affine embedding: token_j = x_j * W_j + b_j (FT-Transformer style)."""

    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.normal_(self.weight, std=d_model ** -0.5)
        nn.init.normal_(self.bias, std=d_model ** -0.5)

    def forward(self, x):  # x: (B, K)
        return x.unsqueeze(-1) * self.weight + self.bias


class BiLSTMTransformerEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, d_model: int = 64,
                 n_heads: int = 4, d_ff: int = 128, num_layers: int = 2,
                 bilstm_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.tokenizer = FeatureTokenizer(input_dim, d_model)
        self.bilstm = nn.LSTM(
            d_model, hidden_dim, num_layers=bilstm_layers, batch_first=True,
            bidirectional=True, dropout=dropout if bilstm_layers > 1 else 0.0,
        )
        self.h_proj = nn.Linear(2 * hidden_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.z_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                                batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, x, return_attn: bool = False):
        if x.dim() == 3:
            x = x.squeeze(-1)
        tok = self.tokenizer(x)
        H, _ = self.bilstm(tok)
        H = self.h_proj(H)
        Z = self.z_norm(self.transformer(tok))
        C, A = self.cross_attn(Z, H, H, need_weights=return_attn,
                               average_attn_weights=True)
        F = self.out_norm(Z + self.drop(C))
        z_final = F.mean(dim=1)
        return (z_final, A) if return_attn else z_final
