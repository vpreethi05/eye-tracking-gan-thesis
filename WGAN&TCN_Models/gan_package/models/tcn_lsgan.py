# gan_package/models/tcn_lsgan.py

import torch
import torch.nn as nn


class _Chomp1d(nn.Module):
    """Remove trailing padding so causal conv keeps exact length."""
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[..., :-self.chomp_size]


class _CausalConv1d(nn.Module):
    """
    Causal 1D conv: left padding only.
    Implemented via symmetric padding + chomp of the right side.
    IMPORTANT: apply weight_norm to the inner nn.Conv1d, not this wrapper.
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, use_weight_norm: bool = True):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.conv = nn.utils.weight_norm(conv) if use_weight_norm else conv
        self.chomp = _Chomp1d(pad)

    def forward(self, x):
        return self.chomp(self.conv(x))


class TCNResidualBlock(nn.Module):
    """
    Two-layer causal dilated residual block.
    """
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.c1 = _CausalConv1d(channels, channels, kernel_size, dilation=dilation, use_weight_norm=True)
        self.c2 = _CausalConv1d(channels, channels, kernel_size, dilation=dilation, use_weight_norm=True)

        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.drop = nn.Dropout(dropout)

        self._init()

    def _init(self):
        # Initialize the underlying conv weights
        for layer in [self.c1.conv, self.c2.conv]:
            # if weight_norm is applied, layer is still a Conv1d with parametrization
            nn.init.kaiming_normal_(layer.weight, a=0.2, nonlinearity="leaky_relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        y = self.drop(self.act(self.c1(x)))
        y = self.drop(self.act(self.c2(y)))
        return x + y


class TCNGenerator(nn.Module):
    """
    Input:  z (B, T, latent_dim)
    Output: x_fake (B, C, T)
    """
    def __init__(
        self,
        latent_dim: int = 256,
        out_channels: int = 1,
        hidden_channels: int = 64,
        num_blocks: int = 8,
        kernel_size: int = 5,
        dropout: float = 0.1,
        out_activation: str = "none", #"sigmoid",  # "sigmoid" | "tanh" | "none"
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.out_channels = out_channels
        self.out_activation = out_activation

        # 1x1 conv is safe for weight_norm
        conv_in = nn.Conv1d(latent_dim, hidden_channels, kernel_size=1)
        self.in_proj = nn.utils.weight_norm(conv_in)

        blocks = []
        for i in range(num_blocks):
            blocks.append(
                TCNResidualBlock(
                    channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
            )
        self.tcn = nn.Sequential(*blocks)

        conv_out = nn.Conv1d(hidden_channels, out_channels, kernel_size=1)
        self.out_proj = nn.utils.weight_norm(conv_out)

        nn.init.xavier_uniform_(self.in_proj.weight)
        if self.in_proj.bias is not None:
            nn.init.zeros_(self.in_proj.bias)
        nn.init.kaiming_normal_(self.out_proj.weight, a=0.2, nonlinearity="leaky_relu")
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 3:
            raise ValueError(f"TCNGenerator expected z with shape (B,T,Z), got {tuple(z.shape)}")
        if z.shape[-1] != self.latent_dim:
            raise ValueError(f"TCNGenerator expected latent_dim={self.latent_dim}, got z.shape[-1]={z.shape[-1]}")

        # (B,T,Z) -> (B,Z,T)
        z = z.permute(0, 2, 1).contiguous()
        h = self.in_proj(z)
        h = self.tcn(h)
        x = self.out_proj(h)  # (B,C,T)

        if self.out_activation == "sigmoid":
            return torch.sigmoid(x)
        if self.out_activation == "tanh":
            return torch.tanh(x)
        if self.out_activation == "none":
            return x

        raise ValueError(f"Unknown out_activation: {self.out_activation}")


class TCNDiscriminator(nn.Module):
    """
    Input:  x (B, C, T)
    Output: score (B, 1) raw (NO sigmoid)
    """
    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 64,
        num_blocks: int = 8,
        kernel_size: int = 5,
        dropout: float = 0.1,
        use_spectral_norm: bool = True,
    ):
        super().__init__()

        conv_in = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.conv_in = nn.utils.spectral_norm(conv_in) if use_spectral_norm else conv_in

        blocks = []
        for i in range(num_blocks):
            blocks.append(
                TCNResidualBlock(
                    channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
            )
        self.tcn = nn.Sequential(*blocks)

        fc = nn.Linear(hidden_channels, 1)
        self.fc = nn.utils.spectral_norm(fc) if use_spectral_norm else fc

        self.act = nn.LeakyReLU(0.2, inplace=True)

        nn.init.kaiming_normal_(self.conv_in.weight, a=0.2, nonlinearity="leaky_relu")
        if self.conv_in.bias is not None:
            nn.init.zeros_(self.conv_in.bias)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"TCNDiscriminator expected x with shape (B,C,T), got {tuple(x.shape)}")

        h = self.act(self.conv_in(x))
        h = self.tcn(h)
        h = h.mean(dim=-1)  # (B, hidden)
        return self.fc(h)   # (B,1)