"""
Pure model definition. No training imports. Loaded by train.py, inference, and export scripts.
"""

import torch
import torch.nn as nn


class SignLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 225,
        hidden_dim: int = 128,
        n_layers: int = 2,
        n_classes: int = 20,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]          # last hidden state
        out = self.dropout(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out
