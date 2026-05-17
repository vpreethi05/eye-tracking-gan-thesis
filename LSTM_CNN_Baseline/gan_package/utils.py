import torch
import numpy as np
from scipy.special import rel_entr


def periodogram(tt):
    """
    Centered FFT periodogram.
    Input shape: (batch, features, seq_length)
    Output shape: (features, seq_length)
    """
    if tt.dim() == 2:
        tt = tt.unsqueeze(1)

    # remove mean per sequence for cleaner spectrum
    tt = tt - tt.mean(dim=-1, keepdim=True)

    fft_vals = torch.fft.fft(tt, n=tt.size(-1), dim=-1)
    power = torch.abs(fft_vals) ** 2

    # mean over batch
    power = torch.mean(power, dim=0)

    # center zero frequency
    power = torch.fft.fftshift(power, dim=-1)

    # normalize for JS comparison
    power = power + 1e-8
    power = power / power.sum(dim=-1, keepdim=True)

    return power


def js_divergence(P, Q):
    eps = 1e-8

    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)

    P = P + eps
    Q = Q + eps

    P = P / np.sum(P)
    Q = Q / np.sum(Q)

    M = 0.5 * (P + Q)

    return 0.5 * (np.sum(rel_entr(P, M)) + np.sum(rel_entr(Q, M)))


def autocorr(x, max_lag=200):
    x = np.asarray(x)
    x = x - np.mean(x)
    denom = np.var(x) + 1e-12

    ac = []
    for lag in range(max_lag):
        if lag == 0:
            ac.append(1.0)
        else:
            ac.append(np.mean(x[:-lag] * x[lag:]) / denom)

    return np.asarray(ac)