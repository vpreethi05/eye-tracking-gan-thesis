# gan_package/models/lstm_generator.py

import torch
import torch.nn as nn


class LSTMGenerator(nn.Module):
    """
    LSTM generator for sequence generation.

    Input:
        z: (B, T, latent_dim)

    Output:
        x_fake: (B, T, C)

    output_range:
        - "minmax" -> sigmoid output in [0, 1]
        - "tanh"   -> tanh output in [-1, 1]
        - "none"   -> raw linear output (recommended for standardized data)
    """
    def __init__(
        self,
        input_channels=256,
        output_channels=1,
        hidden_size=16,
        output_range="none",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.output_range = output_range

        self.lstm = nn.LSTM(
            input_channels,
            hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.proj = nn.Linear(hidden_size, output_channels)

        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        # x: (B, T, latent_dim)
        if x.ndim != 3:
            raise ValueError(f"LSTMGenerator expected input shape (B,T,Z), got {tuple(x.shape)}")

        batch_size = x.size(0)
        device = x.device

        h_0 = torch.zeros(1, batch_size, self.hidden_size, device=device)
        c_0 = torch.zeros(1, batch_size, self.hidden_size, device=device)

        out, _ = self.lstm(x, (h_0, c_0))
        out = self.proj(out)  # (B, T, C)

        if self.output_range == "minmax":
            out = torch.sigmoid(out)
        elif self.output_range == "tanh":
            out = torch.tanh(out)
        elif self.output_range == "none":
            pass
        else:
            raise ValueError(f"Unknown output_range: {self.output_range}")

        return out