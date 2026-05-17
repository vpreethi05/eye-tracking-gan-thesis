import torch
import numpy as np
from scipy.special import rel_entr

__all__ = [
    "power_spectrum_prob",
    "periodogram",
    "js_divergence",
    "autocorr",
    "soft_histogram_loss",
]


def power_spectrum_prob(
    x: torch.Tensor,
    eps: float = 1e-12,
    return_batch_mean: bool = True
) -> torch.Tensor:
    """
    Compute normalized power spectrum as a probability distribution over frequency bins.

    Accepts:
      - (B, C, T)  : preferred
      - (B, T, C)  : will be permuted to (B, C, T) if C==1
      - (B, T)     : becomes (B, 1, T)
      - (T,)       : becomes (1, 1, T)

    Returns:
      If return_batch_mean=True:
        - (F,) tensor: batch-mean probability spectrum
      Else:
        - (B, F) tensor: per-sample probability spectra
    """
    # ---- Normalize to (B, C, T)
    if x.dim() == 1:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 2:
        x = x.unsqueeze(1)
    elif x.dim() == 3:
        # Handle (B, T, 1) -> (B, 1, T)
        if x.size(1) != 1 and x.size(2) == 1:
            x = x.permute(0, 2, 1)
    else:
        raise ValueError(f"power_spectrum_prob: expected 1-3 dims, got {tuple(x.shape)}")

    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # FFT along time axis
    fft_vals = torch.fft.fft(x, n=x.size(-1), dim=-1)
    power = (fft_vals.abs() ** 2)  # (B, C, F)

    # Average across channels -> (B, F)
    power = power.mean(dim=1)

    # Convert power -> probability distribution over frequency bins
    power = torch.clamp(power, min=0.0) + eps
    power = power / power.sum(dim=-1, keepdim=True)

    if return_batch_mean:
        return power.mean(dim=0)  # (F,)
    else:
        return power  # (B, F)


def periodogram(
    x: torch.Tensor,
    eps: float = 1e-12,
    reduce_channels: str = "mean",   # "mean" or "none"
    return_batch_mean: bool = True
) -> torch.Tensor:
    """
    Backward-compatible wrapper for older code.

    This returns a normalized power spectrum PROBABILITY distribution.

    - reduce_channels="mean": channel-average spectra
    - reduce_channels="none": keep per-channel spectra

    Output:
      - return_batch_mean=True:
          reduce_channels="mean" -> (F,)
          reduce_channels="none" -> (C, F)
      - return_batch_mean=False:
          reduce_channels="mean" -> (B, F)
          reduce_channels="none" -> (B, C, F)
    """
    # ---- Normalize to (B, C, T)
    if x.dim() == 1:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 2:
        x = x.unsqueeze(1)
    elif x.dim() == 3:
        if x.size(1) != 1 and x.size(2) == 1:
            x = x.permute(0, 2, 1)
    else:
        raise ValueError(f"periodogram: expected 1-3 dims, got {tuple(x.shape)}")

    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    fft_vals = torch.fft.fft(x, n=x.size(-1), dim=-1)
    power = (fft_vals.abs() ** 2)  # (B, C, F)
    power = torch.clamp(power, min=0.0) + eps

    # Normalize per channel to probability dist over frequency bins
    power = power / power.sum(dim=-1, keepdim=True)  # (B, C, F)

    if reduce_channels not in ("mean", "none"):
        raise ValueError(f"reduce_channels must be 'mean' or 'none', got {reduce_channels}")

    if reduce_channels == "mean":
        power = power.mean(dim=1)  # (B, F)
        return power.mean(dim=0) if return_batch_mean else power

    # reduce_channels == "none"
    return power.mean(dim=0) if return_batch_mean else power  # (C,F) or (B,C,F)


def js_divergence(P, Q, eps: float = 1e-12) -> float:
    """
    Jensen–Shannon divergence between two NONNEGATIVE arrays.

    Cleans NaN/inf, clips negatives, smooths with eps, normalizes to probability vectors.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)

    P = np.clip(P, 0.0, None)
    Q = np.clip(Q, 0.0, None)

    if P.sum() == 0.0 and Q.sum() == 0.0:
        return 0.0

    P = P + eps
    Q = Q + eps
    P = P / P.sum()
    Q = Q / Q.sum()

    M = 0.5 * (P + Q)
    return 0.5 * (np.sum(rel_entr(P, M)) + np.sum(rel_entr(Q, M)))


def autocorr(x: np.ndarray, max_lag: int = 200) -> np.ndarray:
    """
    Autocorrelation of a 1D series up to max_lag (inclusive).
    Returns shape (max_lag+1,).
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - x.mean()
    denom = np.dot(x, x) + 1e-12

    ac = np.empty(max_lag + 1, dtype=np.float64)
    for lag in range(max_lag + 1):
        ac[lag] = np.dot(x[:-lag] if lag > 0 else x, x[lag:]) / denom
    return ac


def soft_histogram_loss(
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    num_bins: int = 60,
    sigma: float = 0.08,
    eps: float = 1e-8,
    detach_range: bool = True,
) -> torch.Tensor:
    """
    Differentiable histogram JS loss for standardized or unbounded-valued data.

    Inputs:
      x_real, x_fake: (B, 1, T) or (B, C, T) or (B, T)

    Unlike the old version, this does NOT assume values are in [0,1].
    Histogram bin centers are built dynamically from the current real/fake range.
    """
    # Flatten per batch
    if x_real.dim() == 3:
        x_real = x_real.reshape(x_real.size(0), -1)
    elif x_real.dim() != 2:
        raise ValueError(f"x_real shape {tuple(x_real.shape)} not supported")

    if x_fake.dim() == 3:
        x_fake = x_fake.reshape(x_fake.size(0), -1)
    elif x_fake.dim() != 2:
        raise ValueError(f"x_fake shape {tuple(x_fake.shape)} not supported")

    xmin = torch.min(torch.min(x_real), torch.min(x_fake))
    xmax = torch.max(torch.max(x_real), torch.max(x_fake))

    if detach_range:
        xmin = xmin.detach()
        xmax = xmax.detach()

    # avoid degenerate range
    if torch.isclose(xmin, xmax):
        return torch.tensor(0.0, device=x_real.device, dtype=x_real.dtype)

    # small padding so edge values are still represented
    pad = 0.05 * (xmax - xmin + eps)
    xmin = xmin - pad
    xmax = xmax + pad

    centers = torch.linspace(
        xmin.item(),
        xmax.item(),
        steps=num_bins,
        device=x_real.device,
        dtype=x_real.dtype
    ).view(1, 1, -1)

    xr = x_real.unsqueeze(-1)   # (B, N, 1)
    xf = x_fake.unsqueeze(-1)   # (B, N, 1)

    hr = torch.exp(-0.5 * ((xr - centers) / sigma) ** 2).sum(dim=1)
    hf = torch.exp(-0.5 * ((xf - centers) / sigma) ** 2).sum(dim=1)

    hr = (hr + eps) / (hr.sum(dim=1, keepdim=True) + eps)
    hf = (hf + eps) / (hf.sum(dim=1, keepdim=True) + eps)

    m = 0.5 * (hr + hf)
    js = 0.5 * (
        (hr * torch.log((hr + eps) / (m + eps))).sum(dim=1) +
        (hf * torch.log((hf + eps) / (m + eps))).sum(dim=1)
    )
    return js.mean()