# testing.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import os

from models import LSTMGenerator
from utils import js_divergence, periodogram, autocorr


def evaluate_gan(generator, all_real_data, device, save_path, latent_dim=256):
    os.makedirs(save_path, exist_ok=True)

    print("Shape of all_real_data:", all_real_data.shape)

    if len(all_real_data.shape) == 3:
        seq_length = all_real_data.shape[2]
    elif len(all_real_data.shape) == 2:
        seq_length = all_real_data.shape[1]
    else:
        raise ValueError(f"Unexpected shape for all_real_data: {all_real_data.shape}")

    num_samples = len(all_real_data)

    if isinstance(generator, LSTMGenerator):
        z = torch.randn((num_samples, seq_length, latent_dim), device=device)
    else:
        z = torch.randn((num_samples, latent_dim, 1), device=device)

    with torch.no_grad():
        generated_data = generator(z)

    generated_data = generated_data.cpu().detach()

    if isinstance(generator, LSTMGenerator):
        generated_data = generated_data.permute(0, 2, 1)

    all_real_data = all_real_data.cpu().detach()

    flattened_real_data = all_real_data.numpy().flatten()
    flattened_generated_data = generated_data.numpy().flatten()

    positive_real_data = flattened_real_data[flattened_real_data > 0]
    positive_generated_data = flattened_generated_data[flattened_generated_data > 0]

    log_positive_real_data = np.log(positive_real_data + 1e-8)
    log_positive_generated_data = np.log(positive_generated_data + 1e-8)

    min_value = min(log_positive_real_data.min(), log_positive_generated_data.min())
    max_value = max(log_positive_real_data.max(), log_positive_generated_data.max())

    num_bins = 60
    bins = np.linspace(min_value, max_value, num_bins + 1)

    # Histogram JS
    p, _ = np.histogram(log_positive_real_data, bins=bins, density=True)
    q, _ = np.histogram(log_positive_generated_data, bins=bins, density=True)
    hist_js = js_divergence(p, q)

    # Spectral JS
    spec_r = periodogram(all_real_data).cpu().numpy().flatten()
    spec_g = periodogram(generated_data).cpu().numpy().flatten()
    spec_js = js_divergence(spec_r, spec_g)

    # ACF MAE
    ac_r = autocorr(positive_real_data, max_lag=200)
    ac_g = autocorr(positive_generated_data, max_lag=200)
    acf_mae = np.mean(np.abs(ac_r - ac_g))

    print("\nFINAL METRICS")
    print("Histogram JS:", hist_js)
    print("Spectral JS:", spec_js)
    print("ACF MAE:", acf_mae)

    # Histogram plot
    plt.figure(figsize=(8, 4.5))
    plt.hist(log_positive_real_data, bins=bins, alpha=0.75, label="Real", color="tab:blue")
    plt.hist(log_positive_generated_data, bins=bins, alpha=0.65, label="Generated", color="tab:orange")
    plt.xlabel("Log Velocity")
    plt.ylabel("Count")
    plt.title(f"Log-Velocity Histogram | HistJS={hist_js:.4f}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "hist.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(save_path, "hist.pdf"), bbox_inches="tight")
    plt.close()

    # Spectral plot
    plt.figure(figsize=(8, 4.5))
    plt.plot(spec_r, label="Real", color="tab:blue")
    plt.plot(spec_g, label="Generated", color="tab:orange")
    plt.axvline(len(spec_r) // 2, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel("Centered frequency bin")
    plt.ylabel("Normalized power")
    plt.title(f"Centered Spectrum | SpecJS={spec_js:.4f}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "spectral.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(save_path, "spectral.pdf"), bbox_inches="tight")
    plt.close()

    # ACF plot
    plt.figure(figsize=(8, 4.5))
    plt.plot(ac_r, label="Real", color="tab:blue")
    plt.plot(ac_g, label="Generated", color="tab:orange")
    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.title(f"Velocity ACF | ACF_MAE={acf_mae:.4f}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "acf.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(save_path, "acf.pdf"), bbox_inches="tight")
    plt.close()

    with open(os.path.join(save_path, "eval_metrics.txt"), "w") as f:
        f.write(f"Histogram_JS_logvel={hist_js:.6f}\n")
        f.write(f"Spectral_JS_vel={spec_js:.6f}\n")
        f.write(f"ACF_MAE_vel={acf_mae:.6f}\n")