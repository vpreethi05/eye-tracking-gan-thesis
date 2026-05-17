import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from gan_package.utils.utils import periodogram, js_divergence, autocorr


def _to_nct(x: torch.Tensor) -> torch.Tensor:
    """
    Convert tensor to shape (N, C, T)
    """
    if x.ndim == 3:
        if x.shape[2] <= 8 and x.shape[1] > x.shape[2]:
            return x.permute(0, 2, 1)
        return x
    if x.ndim == 2:
        return x.unsqueeze(1)
    raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")


def evaluate_gan(
    generator,
    all_real_data,
    device,
    save_path,
    latent_dim=256,
    max_eval_samples=1000,
    eval_batch=128,
    num_bins=60,
    acf_max_lag=200,
    features="vel",
):
    os.makedirs(save_path, exist_ok=True)

    # Use folder name as prefix for output files
    run_name = os.path.basename(os.path.normpath(save_path))

    # -------------------------
    # real data
    # -------------------------
    if isinstance(all_real_data, np.ndarray):
        real = torch.from_numpy(all_real_data)
    else:
        real = all_real_data

    real = _to_nct(real).detach().cpu()
    N, C, T = real.shape

    print("Shape:", (N, C, T))

    n = min(N, max_eval_samples)
    real_eval = real[:n]

    # -------------------------
    # generate fake data
    # -------------------------
    generator.eval()
    generated_list = []

    with torch.no_grad():
        for i in range(0, n, eval_batch):
            cur = min(eval_batch, n - i)
            z = torch.randn((cur, T, latent_dim), device=device)
            gen = generator(z)
            gen = _to_nct(gen.detach().cpu())
            generated_list.append(gen)

    generated = torch.cat(generated_list, dim=0)

    print(f"Real min/max: {real_eval.min().item():.4f} .. {real_eval.max().item():.4f}")
    print(f"Gen  min/max: {generated.min().item():.4f} .. {generated.max().item():.4f}")

    # velocity channel index
    vel_idx = 0 if C == 1 else (2 if C == 3 else 0)

    # labels
    if C == 1:
        labels = ["vel"]
    elif C == 2:
        labels = ["dx", "dy"]
    elif C == 3:
        labels = ["dx", "dy", "vel"]
    else:
        labels = [f"ch{c}" for c in range(C)]

    # -------------------------
    # Histogram JS
    # -------------------------
    hist_js_per_ch = []

    for c in range(C):
        r = real_eval[:, c, :].numpy().reshape(-1)
        g = generated[:, c, :].numpy().reshape(-1)

        xmin = min(r.min(), g.min())
        xmax = max(r.max(), g.max())
        bins = np.linspace(xmin, xmax, num_bins + 1)

        p, _ = np.histogram(r, bins=bins, density=True)
        q, _ = np.histogram(g, bins=bins, density=True)

        p = p + 1e-12
        q = q + 1e-12

        p /= p.sum()
        q /= q.sum()

        hist_js_per_ch.append(float(js_divergence(p, q)))

    # -------------------------
    # Spectral JS
    # -------------------------
    p_real = periodogram(real_eval, reduce_channels="none", return_batch_mean=True)
    p_fake = periodogram(generated, reduce_channels="none", return_batch_mean=True)

    pR = p_real.detach().cpu().numpy()
    pF = p_fake.detach().cpu().numpy()

    spec_js_per_ch = []
    for c in range(C):
        spec_js_per_ch.append(float(js_divergence(pR[c], pF[c])))

    # -------------------------
    # ACF on velocity channel
    # -------------------------
    r_v = real_eval[:, vel_idx, :].numpy().reshape(-1)
    g_v = generated[:, vel_idx, :].numpy().reshape(-1)

    ac_r = autocorr(r_v, max_lag=acf_max_lag)
    ac_g = autocorr(g_v, max_lag=acf_max_lag)

    acf_mae = float(np.mean(np.abs(ac_r - ac_g)))

    print("Histogram JS:", hist_js_per_ch)
    print("Spectral JS:", spec_js_per_ch)
    print("ACF MAE:", acf_mae)

    # -------------------------
    # 1) HISTOGRAM PLOT
    # -------------------------
    fig_hist = plt.figure(figsize=(10, 3 * C))

    for c in range(C):
        ax = plt.subplot(C, 1, c + 1)

        rr = real_eval[:, c, :].numpy().reshape(-1)
        gg = generated[:, c, :].numpy().reshape(-1)

        xmin = min(rr.min(), gg.min())
        xmax = max(rr.max(), gg.max())
        bins = np.linspace(xmin, xmax, num_bins + 1)

        ax.hist(rr, bins=bins, alpha=1.0, label="Real")
        ax.hist(gg, bins=bins, alpha=0.7, label="Generated")

        ax.set_title(f"{labels[c]} | HistJS={hist_js_per_ch[c]:.4f}")
        ax.set_xlim(xmin, xmax)
        ax.legend()

    plt.tight_layout()

    hist_png = os.path.join(save_path, f"{run_name}_hist.png")
    hist_pdf = os.path.join(save_path, f"{run_name}_hist.pdf")

    plt.savefig(hist_png, dpi=200, bbox_inches="tight")
    plt.savefig(hist_pdf, bbox_inches="tight")
    plt.close(fig_hist)

    print(f"Saved histogram plot to: {hist_png}")
    print(f"Saved histogram plot to: {hist_pdf}")

    # -------------------------
    # 2) SPECTRAL PLOT
    # -------------------------
    fig_spec = plt.figure(figsize=(10, 3 * C))

    for c in range(C):
        ax = plt.subplot(C, 1, c + 1)

        ax.plot(pR[c], label="Real")
        ax.plot(pF[c], label="Generated")

        ax.set_title(f"{labels[c]} | SpecJS={spec_js_per_ch[c]:.4f}")
        ax.set_xlabel("Frequency bin")
        ax.set_ylabel("Power")
        ax.legend()

    plt.tight_layout()

    spec_png = os.path.join(save_path, f"{run_name}_spectral.png")
    spec_pdf = os.path.join(save_path, f"{run_name}_spectral.pdf")

    plt.savefig(spec_png, dpi=200, bbox_inches="tight")
    plt.savefig(spec_pdf, bbox_inches="tight")
    plt.close(fig_spec)

    print(f"Saved spectral plot to: {spec_png}")
    print(f"Saved spectral plot to: {spec_pdf}")

    # -------------------------
    # 3) ACF PLOT (velocity channel only)
    # -------------------------
    fig_acf = plt.figure(figsize=(8, 4.5))

    plt.plot(ac_r, label="Real")
    plt.plot(ac_g, label="Generated")
    plt.title(f"Velocity ACF | ACF_MAE={acf_mae:.4f}")
    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    acf_png = os.path.join(save_path, f"{run_name}_acf.png")
    acf_pdf = os.path.join(save_path, f"{run_name}_acf.pdf")

    plt.savefig(acf_png, dpi=200, bbox_inches="tight")
    plt.savefig(acf_pdf, bbox_inches="tight")
    plt.close(fig_acf)

    print(f"Saved ACF plot to: {acf_png}")
    print(f"Saved ACF plot to: {acf_pdf}")

    # -------------------------
    # 4) TEXT METRICS
    # -------------------------
    out_txt = os.path.join(save_path, "eval_metrics.txt")
    with open(out_txt, "w") as f:
        f.write(f"Histogram_JS_per_channel={hist_js_per_ch}\n")
        f.write(f"Spectral_JS_per_channel={spec_js_per_ch}\n")
        f.write(f"ACF_MAE_vel={acf_mae}\n")
        f.write(f"Real_min={real_eval.min().item():.6f}\n")
        f.write(f"Real_max={real_eval.max().item():.6f}\n")
        f.write(f"Gen_min={generated.min().item():.6f}\n")
        f.write(f"Gen_max={generated.max().item():.6f}\n")

    print(f"Saved eval metrics to: {out_txt}")
    print("Saved plots.")