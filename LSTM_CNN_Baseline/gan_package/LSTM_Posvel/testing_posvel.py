# testing_posvel.py
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from utils import js_divergence, periodogram, autocorr


def evaluate_posvel_gan(generator, all_real_data, device, save_path, latent_dim=256):
    os.makedirs(save_path, exist_ok=True)

    print("Shape of all_real_data:", all_real_data.shape)

    # Expected real shape: [N, 3, T]
    all_real_data = all_real_data.cpu().detach()
    N, C, T = all_real_data.shape
    assert C == 3, f"Expected posvel data with 3 channels, got shape {all_real_data.shape}"

    # Generate in batches to avoid CUDA out-of-memory
    eval_batch = 128
    generated_list = []

    generator.eval()
    with torch.no_grad():
        for i in range(0, N, eval_batch):
            cur = min(eval_batch, N - i)
            z = torch.randn((cur, T, latent_dim), device=device)
            gen = generator(z).cpu().detach()
            generated_list.append(gen)

    generated_data = torch.cat(generated_list, dim=0)

    # Convert generated [N, T, 3] -> [N, 3, T]
    if generated_data.shape[1] == T and generated_data.shape[2] == 3:
        generated_data = generated_data.permute(0, 2, 1)

    print("Generated shape:", generated_data.shape)

    labels = ["dx", "dy", "vel"]
    hist_js = []

    # =========================
    # HISTOGRAMS: dx, dy, vel
    # =========================
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    for c, ax in enumerate(axes):
        real_c = all_real_data[:, c, :].numpy().reshape(-1)
        gen_c = generated_data[:, c, :].numpy().reshape(-1)

        if labels[c] == "vel":
            eps = 1e-8
            real_c = real_c[real_c > eps]
            gen_c = gen_c[gen_c > eps]
            real_plot = np.log(real_c + eps)
            gen_plot = np.log(gen_c + eps)
            xlabel = "Log Velocity"
        else:
            real_plot = real_c
            gen_plot = gen_c
            xlabel = labels[c]

        xmin = min(real_plot.min(), gen_plot.min())
        xmax = max(real_plot.max(), gen_plot.max())
        bins = np.linspace(xmin, xmax, 61)

        p, _ = np.histogram(real_plot, bins=bins, density=True)
        q, _ = np.histogram(gen_plot, bins=bins, density=True)
        js = js_divergence(p, q)
        hist_js.append(js)

        ax.hist(real_plot, bins=bins, alpha=0.75, label="Real", color="tab:blue")
        ax.hist(gen_plot, bins=bins, alpha=0.65, label="Generated", color="tab:orange")
        ax.set_title(f"{labels[c]} | HistJS={js:.4f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "hist.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(save_path, "hist.pdf"), bbox_inches="tight")
    plt.close()
    # =========================
    # VELOCITY CHANNEL (needed for spectral + ACF)
    # =========================
    real_vel_seq = all_real_data[:, 2, :].numpy()      # [N, T]
    gen_vel_seq = generated_data[:, 2, :].numpy()      # [N, T]

    real_vel = real_vel_seq.reshape(-1)
    gen_vel = gen_vel_seq.reshape(-1)

    # =========================
    # CENTERED SPECTRAL (FIXED)
    # =========================

    def centered_spectrum(x, fs=250):
        x = np.asarray(x)

        if x.ndim == 1:
            x = x[None, :]

        # remove mean
        x = x - x.mean(axis=1, keepdims=True)

        fft_vals = np.fft.fft(x, axis=1)
        power = np.abs(fft_vals) ** 2

        # average over batch
        power = power.mean(axis=0)

        # normalize
        power = power + 1e-12
        power = power / power.sum()

        # frequencies
        freqs = np.fft.fftfreq(x.shape[1], d=1/fs)

        # SHIFT → this is the KEY step
        freqs_shift = np.fft.fftshift(freqs)
        power_shift = np.fft.fftshift(power)

        return freqs_shift, power_shift
    
    freq_r, spec_r = centered_spectrum(real_vel_seq, fs=250)
    freq_g, spec_g = centered_spectrum(gen_vel_seq, fs=250)

    spec_js = js_divergence(spec_r, spec_g)

    plt.figure(figsize=(8, 4.5))
    plt.plot(freq_r, spec_r, label="Real", color="tab:blue", linewidth=1.4)
    plt.plot(freq_g, spec_g, label="Generated", color="tab:orange", linewidth=1.4)

    # ZERO LINE IN CENTER
    plt.axvline(0, color="black", linestyle="--", linewidth=0.8)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized power")
    plt.title(f"Velocity Spectrum | SpecJS={spec_js:.4f}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(os.path.join(save_path, "spectral.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(save_path, "spectral.pdf"), bbox_inches="tight")
    plt.close()

    

    # =========================
    # ACF: velocity channel only
    # =========================


    

    ac_r = autocorr(real_vel, max_lag=200)
    ac_g = autocorr(gen_vel, max_lag=200)
    acf_mae = np.mean(np.abs(ac_r - ac_g))

    plt.figure(figsize=(8, 4.5))
    plt.plot(ac_r, label="Real", color="tab:blue", linewidth=1.4)
    plt.plot(ac_g, label="Generated", color="tab:orange", linewidth=1.4)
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


    # =========================
    # SAVE METRICS
    # =========================
    with open(os.path.join(save_path, "eval_metrics.txt"), "w") as f:
        f.write(f"Histogram_JS_dx={hist_js[0]:.6f}\n")
        f.write(f"Histogram_JS_dy={hist_js[1]:.6f}\n")
        f.write(f"Histogram_JS_logvel={hist_js[2]:.6f}\n")
        f.write(f"Spectral_JS_vel={spec_js:.6f}\n")
        f.write(f"ACF_MAE_vel={acf_mae:.6f}\n")

    print("\nFINAL METRICS")
    print(f"Hist JS dx: {hist_js[0]:.6f}")
    print(f"Hist JS dy: {hist_js[1]:.6f}")
    print(f"Hist JS vel: {hist_js[2]:.6f}")
    print(f"Spec JS vel: {spec_js:.6f}")
    print(f"ACF MAE vel: {acf_mae:.6f}")