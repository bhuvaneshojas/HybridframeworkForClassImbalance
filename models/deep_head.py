"""Full deep classifier: BiLSTM-Transformer encoder + MLP head."""

import torch
import torch.nn as nn

from models.bilstm_transformer import BiLSTMTransformerEncoder


class BiLSTMTransformerClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, d_model: int = 64,
                 n_heads: int = 4, d_ff: int = 128, num_layers: int = 2,
                 bilstm_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.encoder = BiLSTMTransformerEncoder(
            input_dim, hidden_dim, d_model, n_heads, d_ff, num_layers,
            bilstm_layers, dropout,
        )
        # The raw metric vector is concatenated to z_final (a residual "wide"
        # path), which keeps the model at least as expressive as a linear
        # model on small datasets.
        self.head = nn.Sequential(
            nn.Linear(d_model + input_dim, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x, return_attn: bool = False):
        flat = x.squeeze(-1) if x.dim() == 3 else x
        if return_attn:
            z, A = self.encoder(x, return_attn=True)
            return self.head(torch.cat([z, flat], dim=1)).squeeze(-1), A
        z = self.encoder(x)
        return self.head(torch.cat([z, flat], dim=1)).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
