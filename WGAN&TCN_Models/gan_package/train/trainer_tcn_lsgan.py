import os
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from progressbar import ProgressBar

from gan_package.models.tcn_lsgan import TCNGenerator, TCNDiscriminator
from gan_package.utils.utils import periodogram, js_divergence, soft_histogram_loss


def _to_bct(x: torch.Tensor, T_expected: int = None) -> torch.Tensor:
    """
    Force tensor to (B, C, T).
    Accepts (B, C, T) or (B, T, C).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got {tuple(x.shape)}")

    if T_expected is not None and x.shape[1] == T_expected:
        return x.permute(0, 2, 1).contiguous()

    # Heuristic: if last dim looks like channels (small), treat as BTC
    if x.shape[2] <= 8 and x.shape[1] > x.shape[2]:
        return x.permute(0, 2, 1).contiguous()

    return x


def _lsgan_d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    # 0.5 * [ (D(x)-1)^2 + (D(G(z))-0)^2 ]
    return 0.5 * (torch.mean((d_real - 1.0) ** 2) + torch.mean((d_fake - 0.0) ** 2))


def _lsgan_g_loss(d_fake: torch.Tensor) -> torch.Tensor:
    # 0.5 * (D(G(z))-1)^2
    return 0.5 * torch.mean((d_fake - 1.0) ** 2)


def train_tcn_lsgan(
    train_set,
    device,
    save_path,
    nb_epoch=120,
    batch_size=128,
    latent_dim=256,

    # aux losses
    lambda_spec=0.1,

    # histogram loss on velocity channel only
    lambda_hist=1.0,
    hist_bins=60,
    hist_sigma=0.08,

    # GAN training
    n_critic=1,
    lr_g=1e-4,
    lr_d=1e-4,
    betas=(0.5, 0.9),

    # channel weighting for spectral loss
    channel_weights=None,

    # which channel is velocity (vel:0, posvel:2)
    vel_channel_idx=None,

    # best checkpoint selection: epoch_score = epoch_js + alpha * epoch_hist
    alpha_hist_for_best=1.0,
):
    """
    TCN + LSGAN trainer in the same output/logging style as trainer_wgangp.py:
      - ProgressBar epochs
      - saves generator.pt / discriminator.pt and *_best.pt
      - logs: spec_mse_scores.npy, js_scores.npy, js_by_epoch.npy, hist_loss_scores.npy
      - metrics.json includes best epoch + hyperparams
    """

    os.makedirs(save_path, exist_ok=True)

    print("TCN-LSGAN trainer started")
    print("Generator out_activation = none")
    print("lambda_hist =", lambda_hist)
    print("lambda_spec =", lambda_spec)
    print("save_path =", save_path)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    # infer C, T from one batch
    x0 = next(iter(train_loader))
    if isinstance(x0, (tuple, list)):
        x0 = x0[0]
    x0 = x0.to(device)

    # expected: (B,C,T)
    if x0.ndim != 3:
        raise ValueError(f"Expected batch shape (B,C,T), got {tuple(x0.shape)}")

    C = int(x0.shape[1])
    T0 = int(x0.shape[2])

    # defaults
    if vel_channel_idx is None:
        vel_channel_idx = 0 if C == 1 else (2 if C == 3 else 0)

    if channel_weights is None:
        channel_weights = [1.0] * C

    w = torch.tensor(channel_weights, dtype=torch.float32, device=device).view(C, 1)
    w = w / (w.sum() + 1e-12)

    # models
    generator = TCNGenerator(
        latent_dim=latent_dim,
        out_channels=C,
        out_activation="none",
    ).to(device)

    discriminator = TCNDiscriminator(in_channels=C).to(device)

    opt_g = optim.Adam(generator.parameters(), lr=lr_g, betas=betas)
    opt_d = optim.Adam(discriminator.parameters(), lr=lr_d, betas=betas)

    # logs
    spec_mse_scores = []
    js_scores = []
    js_by_epoch = []
    hist_loss_scores = []

    best_score = float("inf")
    best_epoch = None
    best_js = float("inf")
    best_hist = float("inf")

    best_g_state = None
    best_d_state = None

    t_start = time.perf_counter()

    for epoch in ProgressBar()(range(nb_epoch)):

        generator.train()
        discriminator.train()

        epoch_js_list = []
        epoch_hist_list = []

        for batch in train_loader:

            x_real = batch[0] if isinstance(batch, (tuple, list)) else batch
            x_real = x_real.to(device)  # (B,C,T)

            noise_std = 0.01
            x_real = x_real + noise_std * torch.randn_like(x_real)

            B, Cb, T = x_real.shape

            # ---------------------
            # Train Discriminator
            # ---------------------
            for _ in range(n_critic):

                z = torch.randn((B, T, latent_dim), device=device)  # (B,T,Z)
                with torch.no_grad():
                    x_fake = generator(z)
                    x_fake = _to_bct(x_fake, T_expected=T)
                    x_fake = x_fake + noise_std * torch.randn_like(x_fake)

                d_real = discriminator(x_real).view(B, -1).mean(dim=1)
                d_fake = discriminator(x_fake).view(B, -1).mean(dim=1)

                loss_d = _lsgan_d_loss(d_real, d_fake)

                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()

            # ---------------------
            # Train Generator
            # ---------------------
            z = torch.randn((B, T, latent_dim), device=device)
            x_fake = generator(z)
            x_fake = _to_bct(x_fake, T_expected=T)

            d_fake_for_g = discriminator(x_fake).view(B, -1).mean(dim=1)
            loss_g = _lsgan_g_loss(d_fake_for_g)

            # ---------------------
            # Spectral loss
            # ---------------------
            p_real = periodogram(x_real, reduce_channels="none", return_batch_mean=True)
            p_fake = periodogram(x_fake, reduce_channels="none", return_batch_mean=True)

            per_ch_mse = ((p_fake - p_real) ** 2).mean(dim=1, keepdim=True)  # (C,1)
            spec_loss = (w * per_ch_mse).sum()

            # ---------------------
            # Histogram loss (velocity channel only)
            # ---------------------
            if lambda_hist > 0:
                real_v = x_real[:, vel_channel_idx:vel_channel_idx + 1, :]
                fake_v = x_fake[:, vel_channel_idx:vel_channel_idx + 1, :]

                hist_loss = soft_histogram_loss(
                    real_v,
                    fake_v,
                    num_bins=hist_bins,
                    sigma=hist_sigma
                )
            else:
                hist_loss = torch.tensor(0.0, device=device)

            # total generator loss
            loss_g_total = loss_g + lambda_spec * spec_loss + lambda_hist * hist_loss

            opt_g.zero_grad(set_to_none=True)
            loss_g_total.backward()
            opt_g.step()

            # ---------------------
            # Logging
            # ---------------------
            spec_mse_scores.append(float(spec_loss.detach().cpu().item()))
            hist_loss_scores.append(float(hist_loss.detach().cpu().item()))
            epoch_hist_list.append(float(hist_loss.detach().cpu().item()))

            pR = p_real.detach().cpu().numpy()
            pF = p_fake.detach().cpu().numpy()

            js_per_ch = []
            for c in range(C):
                js_c = js_divergence(pR[c].flatten(), pF[c].flatten())
                js_per_ch.append(float(js_c))

            js_mean = float(np.mean(js_per_ch))
            js_scores.append(js_mean)
            epoch_js_list.append(js_mean)

        epoch_js = float(np.mean(epoch_js_list)) if len(epoch_js_list) else float("inf")
        epoch_hist = float(np.mean(epoch_hist_list)) if len(epoch_hist_list) else float("inf")
        js_by_epoch.append(epoch_js)

        epoch_score = epoch_js + alpha_hist_for_best * epoch_hist

        print(
            f"\n[TCN-LSGAN] Epoch {epoch + 1}/{nb_epoch} | "
            f"D={float(loss_d.detach().cpu()):.4f} | "
            f"G_adv={float(loss_g.detach().cpu()):.4f} | "
            f"SpecLoss={float(spec_loss.detach().cpu()):.4f} | "
            f"HistLoss={float(hist_loss.detach().cpu()):.4f} | "
            f"SpecJS(epoch)={epoch_js:.4f} | Hist(epoch)={epoch_hist:.4f}"
        )

        if epoch_score < best_score:
            best_score = epoch_score
            best_js = epoch_js
            best_hist = epoch_hist
            best_epoch = epoch + 1

            best_g_state = {k: v.detach().cpu() for k, v in generator.state_dict().items()}
            best_d_state = {k: v.detach().cpu() for k, v in discriminator.state_dict().items()}

    # save final models
    torch.save(generator.state_dict(), os.path.join(save_path, "generator.pt"))
    torch.save(discriminator.state_dict(), os.path.join(save_path, "discriminator.pt"))

    # save best models
    if best_g_state is not None:
        generator.load_state_dict(best_g_state)
        discriminator.load_state_dict(best_d_state)
        torch.save(generator.state_dict(), os.path.join(save_path, "generator_best.pt"))
        torch.save(discriminator.state_dict(), os.path.join(save_path, "discriminator_best.pt"))

    # save logs
    np.save(os.path.join(save_path, "spec_mse_scores.npy"), np.array(spec_mse_scores, dtype=np.float64))
    np.save(os.path.join(save_path, "js_scores.npy"), np.array(js_scores, dtype=np.float64))
    np.save(os.path.join(save_path, "js_by_epoch.npy"), np.array(js_by_epoch, dtype=np.float64))
    np.save(os.path.join(save_path, "hist_loss_scores.npy"), np.array(hist_loss_scores, dtype=np.float64))

    # save metrics.json
    elapsed = float(time.perf_counter() - t_start)

    metrics = {
        "best_epoch": best_epoch,
        "best_spec_js": best_js,
        "best_hist_loss": best_hist,
        "best_score": best_score,

        "lambda_spec": lambda_spec,
        "lambda_hist": lambda_hist,
        "hist_bins": hist_bins,
        "hist_sigma": hist_sigma,

        "n_critic": n_critic,
        "lr_g": lr_g,
        "lr_d": lr_d,
        "betas": list(betas),
        "latent_dim": latent_dim,

        "vel_channel_idx": vel_channel_idx,
        "channel_weights": list(channel_weights),

        "elapsed_sec": elapsed,
        "timestamp": datetime.now().isoformat()
    }

    with open(os.path.join(save_path, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    return generator, discriminator